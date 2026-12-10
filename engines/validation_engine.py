"""Out-of-sample, walk-forward, and unseen-stock validation engine."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid
import numpy as np
import pandas as pd

from config.settings import DEFAULT_MIN_HISTORY_DAYS
from database.connection import quantlab_db_session
from database.repositories.model_repo import get_training_run, update_model_status
from engines.label_engine import purged_chronological_split
from engines.progress import ProgressCallback, emit_progress
from ml.factory import build_estimator
from ml.trainer import (
    SUPERVISED_OBJECTIVES,
    compute_objective_metrics,
    load_trained_artifact,
    predict_with_estimator,
    prepare_dataset,
)


def _persist_validation_result(
    run_id: str,
    validation_method: str,
    val_start_date: str,
    val_end_date: str,
    purge_days: int,
    universe_config: Dict[str, Any],
    fold_index: int,
    overlaps_training: bool,
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    objective: str,
    horizon_days: int,
    estimator: Any = None,
    feature_cols: Optional[Sequence[str]] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist validation run, segmented metrics, predictions, and actual outcomes."""
    validation_id = f"VAL-{uuid.uuid4().hex[:10].upper()}"
    y_true = df_eval["target"].to_numpy() if "target" in df_eval.columns and objective in SUPERVISED_OBJECTIVES else None
    X_eval = df_eval[list(feature_cols)] if feature_cols else None

    overall_metrics = compute_objective_metrics(
        objective, y_true, y_pred, y_prob, estimator=estimator, X=X_eval
    )

    metric_rows: List[tuple[str, str, str, str, Optional[float]]] = [
        (validation_id, "overall", "ALL", k, float(v) if v is not None else None)
        for k, v in overall_metrics.items()
    ]

    # Sector segmented metrics
    if "sector" in df_eval.columns and y_true is not None:
        for sec, grp_idx in df_eval.groupby("sector").groups.items():
            if not sec or len(grp_idx) < 10:
                continue
            pos = df_eval.index.get_indexer(grp_idx)
            sec_m = compute_objective_metrics(
                objective,
                y_true[pos],
                y_pred[pos],
                y_prob[pos] if y_prob is not None else None,
            )
            for k, v in sec_m.items():
                metric_rows.append((validation_id, "sector", str(sec), k, float(v)))

    # Period (Year) segmented metrics
    if "trade_date" in df_eval.columns and y_true is not None:
        years = pd.to_datetime(df_eval["trade_date"]).dt.year
        for yr, grp_idx in df_eval.groupby(years).groups.items():
            if len(grp_idx) < 10:
                continue
            pos = df_eval.index.get_indexer(grp_idx)
            yr_m = compute_objective_metrics(
                objective,
                y_true[pos],
                y_pred[pos],
                y_prob[pos] if y_prob is not None else None,
            )
            for k, v in yr_m.items():
                metric_rows.append((validation_id, "period", str(yr), k, float(v)))

    # Cross-sectional daily rank
    work_pred = pd.DataFrame({
        "symbol": df_eval["symbol"].astype(str).values,
        "trade_date": pd.to_datetime(df_eval["trade_date"]).dt.strftime("%Y-%m-%d").values,
        "predicted_value": np.asarray(y_pred, dtype=float),
        "predicted_prob": np.asarray(y_prob, dtype=float) if y_prob is not None else np.nan,
        "forward_return": df_eval["forward_return"].values if "forward_return" in df_eval.columns else np.nan,
        "target": df_eval["target"].values if "target" in df_eval.columns else np.nan,
    })
    score_col = "predicted_prob" if y_prob is not None else "predicted_value"
    work_pred["predicted_rank"] = (
        work_pred.groupby("trade_date")[score_col]
        .rank(ascending=False, method="first")
        .astype(int)
    )

    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ml_validation_runs (
                validation_id, run_id, validation_method, val_start_date, val_end_date,
                purge_days, universe_config_json, fold_index, overlaps_training, num_observations, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED')
            """,
            (
                validation_id,
                run_id,
                validation_method,
                val_start_date,
                val_end_date,
                int(purge_days),
                json.dumps(universe_config),
                int(fold_index),
                1 if overlaps_training else 0,
                int(len(df_eval)),
            ),
        )
        conn.executemany(
            """
            INSERT INTO ml_validation_metrics (validation_id, segment_type, segment_key, metric_name, metric_value)
            VALUES (?, ?, ?, ?, ?)
            """,
            metric_rows,
        )

        pred_tuples = [
            (
                run_id,
                validation_id,
                r.symbol,
                r.trade_date,
                float(r.predicted_value),
                None if pd.isna(r.predicted_prob) else float(r.predicted_prob),
                int(r.predicted_rank),
            )
            for r in work_pred.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO ml_predictions (
                run_id, validation_id, symbol, trade_date, predicted_value, predicted_prob, predicted_rank
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            pred_tuples,
        )

        if objective in SUPERVISED_OBJECTIVES:
            pred_rows = conn.execute(
                "SELECT id, symbol, trade_date FROM ml_predictions WHERE validation_id = ? ORDER BY id ASC",
                (validation_id,),
            ).fetchall()
            outcome_tuples = []
            for prow, r in zip(pred_rows, work_pred.itertuples(index=False)):
                actual_ret = None if pd.isna(r.forward_return) else float(r.forward_return)
                actual_lbl = int(r.target) if (objective == "classification" and not pd.isna(r.target)) else None
                outcome_tuples.append(
                    (prow["id"], r.symbol, r.trade_date, int(horizon_days), actual_ret, actual_lbl)
                )
            conn.executemany(
                """
                INSERT INTO ml_actual_outcomes (
                    prediction_id, symbol, trade_date, horizon_days, actual_return, actual_label
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                outcome_tuples,
            )

    return {
        "validation_id": validation_id,
        "run_id": run_id,
        "validation_method": validation_method,
        "val_start_date": val_start_date,
        "val_end_date": val_end_date,
        "fold_index": fold_index,
        "overlaps_training": overlaps_training,
        "num_observations": int(len(df_eval)),
        "overall_metrics": overall_metrics,
    }


def run_out_of_sample_validation(
    run_id: str,
    val_start_date: str,
    val_end_date: str,
    purge_days: Optional[int] = None,
    universe_mode: Optional[str] = None,
    sectors: Optional[Sequence[str]] = None,
    custom_symbols: Optional[Sequence[str]] = None,
    exclude_corporate_actions: bool = True,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Run strict chronological out-of-sample validation with purge gap."""
    emit_progress(progress_cb, 0.05, "Loading trained model artifact & configuration...")
    run = get_training_run(run_id, db_path=quantlab_db_path)
    if not run:
        raise ValueError(f"Training run not found: {run_id}")

    estimator, cfg = load_trained_artifact(run_id, db_path=quantlab_db_path)
    eff_purge = int(purge_days if purge_days is not None else run["horizon_days"])
    u_cfg = json.loads(run["universe_config_json"])
    eff_mode = universe_mode or u_cfg.get("mode", "full")
    eff_sectors = sectors if sectors is not None else u_cfg.get("sectors")
    eff_symbols = custom_symbols if custom_symbols is not None else u_cfg.get("custom_symbols")
    min_hist = int(u_cfg.get("min_history_days", DEFAULT_MIN_HISTORY_DAYS))

    overlaps = pd.Timestamp(val_start_date) <= pd.Timestamp(run["train_end_date"])

    emit_progress(progress_cb, 0.20, "Loading validation OHLCV & computing features...")
    dataset, _ = prepare_dataset(
        universe_mode=eff_mode,
        sectors=eff_sectors,
        custom_symbols=eff_symbols,
        min_history_days=min_hist,
        start_date=val_start_date,
        end_date=val_end_date,
        feature_groups=cfg.get("feature_groups"),
        selected_features=cfg.get("feature_columns"),
        include_weekly=cfg.get("include_weekly", True),
        objective=run["objective"],
        target_name=run["target_name"],
        horizon_days=run["horizon_days"],
        threshold=cfg.get("threshold"),
        exclude_corporate_actions=exclude_corporate_actions,
        market_db_path=market_db_path,
        quantlab_db_path=quantlab_db_path,
    )

    if overlaps:
        emit_progress(progress_cb, 0.55, f"Applying chronological purge gap ({eff_purge}d)...")
        _, dataset = purged_chronological_split(
            dataset,
            train_end_date=run["train_end_date"],
            val_start_date=val_start_date,
            purge_days=eff_purge,
        )
        if dataset.empty:
            raise ValueError("No non-overlapping observations remain after applying purge gap.")

    emit_progress(progress_cb, 0.70, f"Running model predictions on {len(dataset):,} observations...")
    feature_cols = cfg.get("feature_columns", [])
    y_pred, y_prob = predict_with_estimator(estimator, run["objective"], dataset[feature_cols])

    emit_progress(progress_cb, 0.85, "Computing segmented metrics & persisting predictions...")
    result = _persist_validation_result(
        run_id=run_id,
        validation_method="out_of_sample",
        val_start_date=pd.Timestamp(dataset["trade_date"].min()).strftime("%Y-%m-%d"),
        val_end_date=pd.Timestamp(dataset["trade_date"].max()).strftime("%Y-%m-%d"),
        purge_days=eff_purge,
        universe_config={"mode": eff_mode, "sectors": list(eff_sectors or []), "custom_symbols": list(eff_symbols or [])},
        fold_index=0,
        overlaps_training=overlaps,
        df_eval=dataset,
        y_pred=y_pred,
        y_prob=y_prob,
        objective=run["objective"],
        horizon_days=run["horizon_days"],
        estimator=estimator,
        feature_cols=feature_cols,
        db_path=quantlab_db_path,
    )

    if run["model_status"] in ("Trained", "Validation Pending") and not overlaps:
        update_model_status(
            model_id=run["model_id"],
            new_status="Validation Passed",
            run_id=run_id,
            notes=f"OOS validation {result['validation_id']} completed ({result['num_observations']} obs)",
            db_path=quantlab_db_path,
        )

    emit_progress(progress_cb, 1.0, "Out-of-sample validation complete!")
    return result


def run_walk_forward_validation(
    run_id: str,
    wf_start_date: str,
    wf_end_date: str,
    n_folds: int = 3,
    purge_days: Optional[int] = None,
    exclude_corporate_actions: bool = True,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> List[Dict[str, Any]]:
    """Run expanding-window walk-forward validation across multiple chronological folds."""
    emit_progress(progress_cb, 0.05, "Loading model config & preparing walk-forward dataset...")
    run = get_training_run(run_id, db_path=quantlab_db_path)
    if not run:
        raise ValueError(f"Training run not found: {run_id}")

    _, cfg = load_trained_artifact(run_id, db_path=quantlab_db_path)
    eff_purge = int(purge_days if purge_days is not None else run["horizon_days"])
    u_cfg = json.loads(run["universe_config_json"])
    hyperparams = json.loads(run["hyperparameters_json"])
    feature_cols = cfg.get("feature_columns", [])

    dataset, _ = prepare_dataset(
        universe_mode=u_cfg.get("mode", "full"),
        sectors=u_cfg.get("sectors"),
        industries=u_cfg.get("industries"),
        custom_symbols=u_cfg.get("custom_symbols"),
        min_history_days=int(u_cfg.get("min_history_days", DEFAULT_MIN_HISTORY_DAYS)),
        start_date=wf_start_date,
        end_date=wf_end_date,
        feature_groups=cfg.get("feature_groups"),
        selected_features=feature_cols,
        include_weekly=cfg.get("include_weekly", True),
        objective=run["objective"],
        target_name=run["target_name"],
        horizon_days=run["horizon_days"],
        threshold=cfg.get("threshold"),
        exclude_corporate_actions=exclude_corporate_actions,
        market_db_path=market_db_path,
        quantlab_db_path=quantlab_db_path,
    )

    dates = np.sort(dataset["trade_date"].unique())
    if len(dates) < (n_folds + 1) * (eff_purge + 10):
        raise ValueError("Insufficient trading dates for requested walk-forward folds and purge gap.")

    fold_bounds = np.linspace(0.45, 0.90, n_folds + 1)
    results: List[Dict[str, Any]] = []

    for fold_idx in range(n_folds):
        emit_progress(
            progress_cb,
            0.30 + 0.65 * (fold_idx / max(1, n_folds)),
            f"Walk-forward fold {fold_idx + 1}/{n_folds}: training & evaluating...",
        )
        tr_end_idx = int(len(dates) * fold_bounds[fold_idx])
        va_end_idx = int(len(dates) * fold_bounds[fold_idx + 1])
        tr_end_str = pd.Timestamp(dates[tr_end_idx]).strftime("%Y-%m-%d")

        tr_df, va_df = purged_chronological_split(
            dataset,
            train_end_date=tr_end_str,
            purge_days=eff_purge,
        )
        va_df = va_df[va_df["trade_date"] <= pd.Timestamp(dates[va_end_idx])].reset_index(drop=True)
        if len(tr_df) < 30 or len(va_df) < 10:
            continue

        est = build_estimator(
            run["objective"],
            run["algorithm"],
            hyperparams,
            random_seed=run["random_seed"],
        )
        if run["objective"] in SUPERVISED_OBJECTIVES:
            est.fit(tr_df[feature_cols], tr_df["target"])
        else:
            est.fit(tr_df[feature_cols])

        y_pred, y_prob = predict_with_estimator(est, run["objective"], va_df[feature_cols])
        res = _persist_validation_result(
            run_id=run_id,
            validation_method="walk_forward",
            val_start_date=pd.Timestamp(va_df["trade_date"].min()).strftime("%Y-%m-%d"),
            val_end_date=pd.Timestamp(va_df["trade_date"].max()).strftime("%Y-%m-%d"),
            purge_days=eff_purge,
            universe_config=u_cfg,
            fold_index=fold_idx + 1,
            overlaps_training=False,
            df_eval=va_df,
            y_pred=y_pred,
            y_prob=y_prob,
            objective=run["objective"],
            horizon_days=run["horizon_days"],
            estimator=est,
            feature_cols=feature_cols,
            db_path=quantlab_db_path,
        )
        results.append(res)

    if not results:
        raise ValueError("Walk-forward produced no valid folds with sufficient data.")
    emit_progress(progress_cb, 1.0, f"Walk-forward validation complete ({len(results)} folds)!")
    return results


def run_unseen_stock_validation(
    run_id: str,
    unseen_symbols: Sequence[str],
    val_start_date: str,
    val_end_date: str,
    exclude_corporate_actions: bool = True,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Validate a trained model on stocks held out from its training universe."""
    emit_progress(progress_cb, 0.10, "Loading trained model & unseen-stock OHLCV...")
    run = get_training_run(run_id, db_path=quantlab_db_path)
    if not run:
        raise ValueError(f"Training run not found: {run_id}")

    estimator, cfg = load_trained_artifact(run_id, db_path=quantlab_db_path)
    feature_cols = cfg.get("feature_columns", [])

    emit_progress(progress_cb, 0.35, f"Computing features & labels for {len(unseen_symbols)} unseen stocks...")
    dataset, _ = prepare_dataset(
        universe_mode="individual",
        custom_symbols=unseen_symbols,
        min_history_days=100,
        start_date=val_start_date,
        end_date=val_end_date,
        feature_groups=cfg.get("feature_groups"),
        selected_features=feature_cols,
        include_weekly=cfg.get("include_weekly", True),
        objective=run["objective"],
        target_name=run["target_name"],
        horizon_days=run["horizon_days"],
        threshold=cfg.get("threshold"),
        exclude_corporate_actions=exclude_corporate_actions,
        market_db_path=market_db_path,
        quantlab_db_path=quantlab_db_path,
    )

    emit_progress(progress_cb, 0.75, "Running predictions & computing unseen-stock metrics...")
    y_pred, y_prob = predict_with_estimator(estimator, run["objective"], dataset[feature_cols])
    overlaps = pd.Timestamp(val_start_date) <= pd.Timestamp(run["train_end_date"])

    emit_progress(progress_cb, 0.90, "Persisting unseen-stock validation results...")
    res = _persist_validation_result(
        run_id=run_id,
        validation_method="unseen_stock",
        val_start_date=pd.Timestamp(dataset["trade_date"].min()).strftime("%Y-%m-%d"),
        val_end_date=pd.Timestamp(dataset["trade_date"].max()).strftime("%Y-%m-%d"),
        purge_days=0,
        universe_config={"mode": "individual", "custom_symbols": list(unseen_symbols)},
        fold_index=0,
        overlaps_training=overlaps,
        df_eval=dataset,
        y_pred=y_pred,
        y_prob=y_prob,
        objective=run["objective"],
        horizon_days=run["horizon_days"],
        estimator=estimator,
        feature_cols=feature_cols,
        db_path=quantlab_db_path,
    )
    emit_progress(progress_cb, 1.0, "Unseen-stock validation complete!")
    return res


def list_validation_runs(
    run_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """List validation runs, optionally filtered by run_id."""
    with quantlab_db_session(db_path) as conn:
        if run_id:
            rows = conn.execute(
                """
                SELECT v.*, r.algorithm, r.objective, m.model_name
                FROM ml_validation_runs v
                JOIN ml_training_runs r ON v.run_id = r.run_id
                JOIN ml_model_definitions m ON r.model_id = m.model_id
                WHERE v.run_id = ?
                ORDER BY v.created_at DESC, v.fold_index ASC
                """,
                (run_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT v.*, r.algorithm, r.objective, m.model_name
                FROM ml_validation_runs v
                JOIN ml_training_runs r ON v.run_id = r.run_id
                JOIN ml_model_definitions m ON r.model_id = m.model_id
                ORDER BY v.created_at DESC, v.fold_index ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]


def get_validation_details(validation_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return validation run metadata, segmented metrics, and predictions sample."""
    with quantlab_db_session(db_path) as conn:
        run_row = conn.execute(
            "SELECT * FROM ml_validation_runs WHERE validation_id = ?",
            (validation_id,),
        ).fetchone()
        if not run_row:
            raise ValueError(f"Validation ID not found: {validation_id}")
        metrics = [
            dict(r)
            for r in conn.execute(
                "SELECT segment_type, segment_key, metric_name, metric_value FROM ml_validation_metrics WHERE validation_id = ?",
                (validation_id,),
            ).fetchall()
        ]
        preds = [
            dict(r)
            for r in conn.execute(
                """
                SELECT p.symbol, p.trade_date, p.predicted_value, p.predicted_prob, p.predicted_rank,
                       o.actual_return, o.actual_label
                FROM ml_predictions p
                LEFT JOIN ml_actual_outcomes o ON p.id = o.prediction_id
                WHERE p.validation_id = ?
                ORDER BY p.trade_date DESC, p.predicted_rank ASC
                LIMIT 500
                """,
                (validation_id,),
            ).fetchall()
        ]
    return {"run": dict(run_row), "metrics": metrics, "predictions": preds}


def get_validation_outcome_stats(
    validation_id: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute full-sample prediction vs actual outcome statistics for UI interpretation."""
    with quantlab_db_session(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT p.symbol, p.trade_date, p.predicted_value, p.predicted_prob, p.predicted_rank,
                   o.actual_return, o.actual_label, r.objective
            FROM ml_predictions p
            JOIN ml_validation_runs v ON p.validation_id = v.validation_id
            JOIN ml_training_runs r ON v.run_id = r.run_id
            LEFT JOIN ml_actual_outcomes o ON p.id = o.prediction_id
            WHERE p.validation_id = ?
            """,
            conn,
            params=(validation_id,),
        )

    if df.empty:
        return {"total_predictions": 0, "unique_symbols": 0, "unique_dates": 0}

    objective = str(df["objective"].iloc[0])
    stats: Dict[str, Any] = {
        "objective": objective,
        "total_predictions": int(len(df)),
        "unique_symbols": int(df["symbol"].nunique()),
        "unique_dates": int(df["trade_date"].nunique()),
    }

    if objective == "classification" and df["actual_label"].notna().any():
        valid = df.dropna(subset=["actual_label"]).copy()
        valid["pred_cls"] = valid["predicted_value"].astype(int)
        valid["act_cls"] = valid["actual_label"].astype(int)

        tp = int(((valid["pred_cls"] == 1) & (valid["act_cls"] == 1)).sum())
        fp = int(((valid["pred_cls"] == 1) & (valid["act_cls"] == 0)).sum())
        tn = int(((valid["pred_cls"] == 0) & (valid["act_cls"] == 0)).sum())
        fn = int(((valid["pred_cls"] == 0) & (valid["act_cls"] == 1)).sum())

        buy_grp = valid[valid["pred_cls"] == 1]
        avoid_grp = valid[valid["pred_cls"] == 0]
        buy_win = float(buy_grp["act_cls"].mean() * 100.0) if len(buy_grp) else 0.0
        avoid_win = float(avoid_grp["act_cls"].mean() * 100.0) if len(avoid_grp) else 0.0
        buy_ret = float(buy_grp["actual_return"].mean() * 100.0) if buy_grp["actual_return"].notna().any() else 0.0
        avoid_ret = float(avoid_grp["actual_return"].mean() * 100.0) if avoid_grp["actual_return"].notna().any() else 0.0

        stats["classification"] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "buy_count": int(len(buy_grp)),
            "avoid_count": int(len(avoid_grp)),
            "buy_win_rate_pct": buy_win,
            "avoid_win_rate_pct": avoid_win,
            "buy_avg_return_pct": buy_ret,
            "avoid_avg_return_pct": avoid_ret,
            "return_spread_pct": buy_ret - avoid_ret,
            "baseline_win_rate_pct": float(valid["act_cls"].mean() * 100.0),
        }

    elif objective in ("regression", "ranking") and df["actual_return"].notna().any():
        valid = df.dropna(subset=["actual_return"]).copy()
        if len(valid) >= 10:
            try:
                valid["quintile"] = pd.qcut(
                    valid["predicted_value"].rank(method="first"),
                    q=5,
                    labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"],
                )
            except ValueError:
                valid["quintile"] = "All"

            q_rows = []
            for q_lbl, grp in valid.groupby("quintile", observed=False):
                q_rows.append({
                    "quintile": str(q_lbl),
                    "count": int(len(grp)),
                    "avg_predicted": float(grp["predicted_value"].mean()),
                    "avg_actual_return_pct": float(grp["actual_return"].mean() * 100.0),
                    "win_rate_pct": float((grp["actual_return"] > 0).mean() * 100.0),
                })
            stats["quintiles"] = q_rows
            if len(q_rows) >= 2:
                stats["top_bottom_spread_pct"] = q_rows[-1]["avg_actual_return_pct"] - q_rows[0]["avg_actual_return_pct"]

    else:
        grp_rows = []
        for state_val, grp in df.groupby("predicted_value"):
            grp_rows.append({
                "state_or_cluster": int(state_val) if float(state_val).is_integer() else float(state_val),
                "count": int(len(grp)),
                "share_pct": float(len(grp) / len(df) * 100.0),
                "avg_confidence": float(grp["predicted_prob"].mean()) if grp["predicted_prob"].notna().any() else None,
            })
        stats["states"] = grp_rows

    return stats

