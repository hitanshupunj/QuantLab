"""End-to-end ML training pipeline, metric computation, Optuna tuning, and artifact persistence."""

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from config.settings import (
    DEFAULT_MIN_HISTORY_DAYS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_WARMUP_DAYS,
    MODEL_CONFIGS_DIR,
    MODEL_METADATA_DIR,
    TRAINED_MODELS_DIR,
)
from database.repositories.model_repo import (
    complete_training_run,
    create_feature_config,
    create_model_definition,
    create_training_run,
    fail_training_run,
    get_model_artifact,
    get_training_run,
    save_model_artifact,
    save_training_metrics,
    update_model_role,
    update_model_status,
)
from engines.data_loader import get_universe_symbols, load_daily_ohlcv
from engines.feature_engine import build_feature_matrix, get_available_feature_names
from engines.label_engine import TARGET_DEFINITIONS, generate_targets, purged_chronological_split
from engines.progress import ProgressCallback, emit_progress
from ml.factory import build_estimator, get_default_hyperparameters


SUPERVISED_OBJECTIVES = {"classification", "regression", "ranking"}


def prepare_dataset(
    universe_mode: str = "full",
    sectors: Optional[Sequence[str]] = None,
    industries: Optional[Sequence[str]] = None,
    custom_symbols: Optional[Sequence[str]] = None,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    start_date: str = "2018-01-01",
    end_date: str = "2024-12-31",
    feature_groups: Optional[Sequence[str]] = None,
    selected_features: Optional[Sequence[str]] = None,
    include_weekly: bool = True,
    objective: str = "classification",
    target_name: str = "positive_5d_return",
    horizon_days: Optional[int] = None,
    threshold: Optional[float] = None,
    exclude_corporate_actions: bool = True,
    warmup_days: int = DEFAULT_WARMUP_DAYS,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> tuple[pd.DataFrame, List[str]]:
    """Load universe OHLCV, build features, and generate target labels."""
    emit_progress(progress_cb, 0.05, "Resolving universe & loading daily OHLCV...")
    symbols = get_universe_symbols(
        mode=universe_mode,
        sectors=sectors,
        industries=industries,
        custom_symbols=custom_symbols,
        min_history_days=min_history_days,
        market_db_path=market_db_path,
    )
    if not symbols:
        raise ValueError("No symbols matched the requested universe configuration.")

    raw = load_daily_ohlcv(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        warmup_days=warmup_days,
        include_sector=True,
        market_db_path=market_db_path,
    )
    if raw.empty:
        raise ValueError("No OHLCV rows loaded for the requested date range and universe.")

    emit_progress(progress_cb, 0.20, f"Computing daily & weekly indicators for {len(symbols)} stocks...")
    feat_df, feature_cols = build_feature_matrix(
        raw,
        feature_groups=feature_groups,
        selected_features=selected_features,
        include_weekly=include_weekly,
        start_date=start_date,
        end_date=end_date,
        quantlab_db_path=quantlab_db_path,
    )
    if not feature_cols:
        raise ValueError("No valid feature columns selected.")

    emit_progress(progress_cb, 0.35, "Generating target labels & excluding corporate-action spikes...")
    if objective in SUPERVISED_OBJECTIVES:
        dataset = generate_targets(
            feat_df,
            target_name=target_name,
            horizon_days=horizon_days,
            threshold=threshold,
            exclude_corporate_actions=exclude_corporate_actions,
            quantlab_db_path=quantlab_db_path,
            market_db_path=market_db_path,
        )
    else:
        dataset = feat_df.dropna(subset=feature_cols, how="all").reset_index(drop=True)

    dataset = dataset[
        (dataset["trade_date"] >= pd.Timestamp(start_date))
        & (dataset["trade_date"] <= pd.Timestamp(end_date))
    ].sort_values(["trade_date", "symbol"]).reset_index(drop=True)

    if dataset.empty:
        raise ValueError("Dataset is empty after feature engineering and target generation.")

    return dataset, feature_cols


def predict_with_estimator(
    estimator: Any,
    objective: str,
    X: pd.DataFrame,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Run inference and return (predicted_value, predicted_prob)."""
    if objective == "classification":
        preds = estimator.predict(X)
        probs = None
        if hasattr(estimator, "predict_proba"):
            proba_mat = estimator.predict_proba(X)
            probs = proba_mat[:, 1] if proba_mat.shape[1] >= 2 else proba_mat[:, 0]
        return preds, probs

    if objective in ("regression", "ranking"):
        preds = estimator.predict(X)
        return preds, None

    if objective == "anomaly_detection":
        # IsolationForest returns -1 for anomaly, 1 for normal; decision_function gives anomaly score
        raw_preds = estimator.predict(X)
        scores = -estimator.decision_function(X) if hasattr(estimator, "decision_function") else -raw_preds.astype(float)
        return (raw_preds == -1).astype(int), scores

    if objective in ("clustering", "regime_detection"):
        labels = estimator.predict(X)
        probs = None
        if hasattr(estimator, "predict_proba"):
            try:
                probs = estimator.predict_proba(X).max(axis=1)
            except Exception:
                probs = None
        return labels, probs

    raise ValueError(f"Unsupported objective for prediction: {objective}")


def compute_objective_metrics(
    objective: str,
    y_true: Optional[np.ndarray],
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    estimator: Any = None,
    X: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute evaluation metrics appropriate for the ML objective."""
    metrics: Dict[str, float] = {}

    if objective == "classification" and y_true is not None:
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        metrics["accuracy"] = float(accuracy_score(yt, yp))
        metrics["precision"] = float(precision_score(yt, yp, zero_division=0))
        metrics["recall"] = float(recall_score(yt, yp, zero_division=0))
        metrics["f1"] = float(f1_score(yt, yp, zero_division=0))
        if y_prob is not None:
            probs = np.asarray(y_prob, dtype=float)
            conf = np.maximum(probs, 1.0 - probs)
            metrics["mean_confidence"] = float(np.mean(conf))
            hi_mask = conf >= 0.60
            if np.any(hi_mask):
                metrics["high_conf_accuracy"] = float(accuracy_score(yt[hi_mask], yp[hi_mask]))
            if len(np.unique(yt)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(yt, probs))
                metrics["log_loss"] = float(log_loss(yt, np.clip(probs, 1e-6, 1.0 - 1e-6)))
        return metrics

    if objective in ("regression", "ranking") and y_true is not None:
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        metrics["rmse"] = float(np.sqrt(mean_squared_error(yt, yp)))
        metrics["mae"] = float(mean_absolute_error(yt, yp))
        metrics["r2"] = float(r2_score(yt, yp)) if len(yt) > 1 else 0.0
        if len(yt) > 2 and np.std(yp) > 0 and np.std(yt) > 0:
            metrics["spearman_ic"] = float(spearmanr(yt, yp)[0])
            metrics["pearson_ic"] = float(pearsonr(yt, yp)[0])
        else:
            metrics["spearman_ic"] = 0.0
            metrics["pearson_ic"] = 0.0
        if objective == "regression":
            metrics["directional_accuracy"] = float(np.mean((yt > 0) == (yp > 0)))
        return metrics

    if objective == "anomaly_detection":
        metrics["anomaly_rate"] = float(np.mean(np.asarray(y_pred) == 1))
        if y_prob is not None:
            metrics["mean_anomaly_score"] = float(np.mean(y_prob))
        return metrics

    if objective in ("clustering", "regime_detection"):
        metrics["n_states"] = float(len(np.unique(y_pred)))
        if y_prob is not None:
            metrics["mean_confidence"] = float(np.mean(y_prob))
        if estimator is not None and X is not None:
            model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else estimator
            if hasattr(model, "inertia_"):
                metrics["inertia"] = float(model.inertia_)
        return metrics

    return metrics


def extract_feature_importances(estimator: Any, feature_cols: Sequence[str]) -> List[Dict[str, Any]]:
    """Extract normalized feature importances or linear coefficient magnitudes."""
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else estimator
    raw_imp = None
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_imp is None or len(raw_imp) != len(feature_cols):
        return []

    total = float(np.sum(raw_imp))
    items = []
    for name, val in zip(feature_cols, raw_imp):
        items.append({
            "feature": name,
            "importance": float(val),
            "importance_pct": float(val / total * 100.0) if total > 0 else 0.0,
        })
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def default_class_labels(target_name: str, threshold: float = 0.0) -> Dict[str, str]:
    """Generate human-readable class labels for binary classification targets."""
    pct = threshold * 100.0
    if target_name == "breakout_n_day":
        return {
            "0": f"No Breakout (< +{pct:.1f}%)",
            "1": f"Breakout (>= +{pct:.1f}%)",
        }
    return {
        "0": f"Flat / Bearish (<= {pct:+.1f}%)",
        "1": f"Bullish (> {pct:+.1f}%)",
    }


def profile_unsupervised_states(
    dataset: pd.DataFrame,
    state_preds: np.ndarray,
    objective: str,
) -> Dict[str, str]:
    """Auto-generate descriptive market regime/cluster labels from training data behavior."""
    if objective == "anomaly_detection":
        return {
            "0": "0: Normal Market Behavior",
            "1": "1: Anomalous / Extreme Event",
        }

    work = dataset.copy()
    work["_state"] = np.asarray(state_preds, dtype=int)
    states = sorted(work["_state"].unique())
    if not states:
        return {}

    profiles = []
    for st_id in states:
        grp = work[work["_state"] == st_id]
        ret5 = float(grp["ret_5d"].mean()) if "ret_5d" in grp.columns and grp["ret_5d"].notna().any() else 0.0
        vol20 = float(grp["hist_vol_20d"].mean()) if "hist_vol_20d" in grp.columns and grp["hist_vol_20d"].notna().any() else 0.0
        profiles.append({"state": int(st_id), "ret5": ret5, "vol20": vol20, "count": int(len(grp))})

    # Rank states by ret5 descending to assign Bull / Sideways / Bear archetypes
    by_ret = sorted(profiles, key=lambda x: x["ret5"], reverse=True)
    n = len(by_ret)
    labels: Dict[str, str] = {}
    for rank_idx, p in enumerate(by_ret):
        st_id = p["state"]
        if n == 1:
            archetype = "Market State"
        elif rank_idx == 0:
            archetype = "Bull / Uptrend" if p["ret5"] > 0 else "Strongest / Low-Stress"
        elif rank_idx == n - 1:
            archetype = "Bear / High-Vol Stress" if p["vol20"] >= np.mean([x["vol20"] for x in profiles]) else "Weak / Downtrend"
        else:
            archetype = "Sideways / Neutral"
        labels[str(st_id)] = f"{st_id}: {archetype} (5d: {p['ret5']:+.2f}%, vol: {p['vol20']:.1f}%)"
    return labels


def _run_purged_cv(
    dataset: pd.DataFrame,
    feature_cols: Sequence[str],
    objective: str,
    algorithm: str,
    hyperparameters: Dict[str, Any],
    random_seed: int,
    n_splits: int = 3,
    purge_days: int = 5,
    progress_cb: ProgressCallback = None,
) -> Dict[str, float]:
    """Expanding-window chronological CV with purge gap inside training data."""
    if objective not in SUPERVISED_OBJECTIVES:
        return {}

    dates = np.sort(dataset["trade_date"].unique())
    if len(dates) < (n_splits + 1) * (purge_days + 10):
        return {}

    fold_metrics: List[Dict[str, float]] = []
    split_points = np.linspace(0.45, 0.85, n_splits)

    for idx, frac in enumerate(split_points, start=1):
        emit_progress(progress_cb, 0.58 + 0.18 * (idx / max(1, len(split_points))), f"Running purged chronological CV fold {idx}/{len(split_points)}...")
        cutoff_idx = int(len(dates) * frac)
        cutoff_date = pd.Timestamp(dates[cutoff_idx]).strftime("%Y-%m-%d")
        next_idx = min(cutoff_idx + purge_days + 1, len(dates) - 1)
        end_idx = min(cutoff_idx + int(len(dates) * 0.15) + purge_days, len(dates) - 1)
        if next_idx >= end_idx:
            continue

        tr_df, va_df = purged_chronological_split(
            dataset,
            train_end_date=cutoff_date,
            val_start_date=pd.Timestamp(dates[next_idx]).strftime("%Y-%m-%d"),
            purge_days=purge_days,
        )
        va_df = va_df[va_df["trade_date"] <= pd.Timestamp(dates[end_idx])]
        if len(tr_df) < 30 or len(va_df) < 15:
            continue

        est = build_estimator(objective, algorithm, hyperparameters, random_seed=random_seed)
        est.fit(tr_df[feature_cols], tr_df["target"])
        yp, yprob = predict_with_estimator(est, objective, va_df[feature_cols])
        m = compute_objective_metrics(objective, va_df["target"].to_numpy(), yp, yprob)
        fold_metrics.append(m)

    if not fold_metrics:
        return {}

    keys = fold_metrics[0].keys()
    return {k: float(np.mean([fm[k] for fm in fold_metrics if k in fm])) for k in keys}


def _tune_with_optuna(
    dataset: pd.DataFrame,
    feature_cols: Sequence[str],
    objective: str,
    algorithm: str,
    base_params: Dict[str, Any],
    random_seed: int,
    n_trials: int = 8,
    purge_days: int = 5,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Quick chronological purged hyperparameter optimization via Optuna."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    dates = np.sort(dataset["trade_date"].unique())
    if len(dates) < 40 or objective not in SUPERVISED_OBJECTIVES:
        return base_params

    split_date = pd.Timestamp(dates[int(len(dates) * 0.75)]).strftime("%Y-%m-%d")
    tr_df, va_df = purged_chronological_split(dataset, train_end_date=split_date, purge_days=purge_days)
    if len(tr_df) < 30 or len(va_df) < 15:
        return base_params

    def _objective(trial: optuna.Trial) -> float:
        emit_progress(
            progress_cb,
            0.40 + 0.16 * ((trial.number + 1) / max(1, n_trials)),
            f"Optuna tuning: trial {trial.number + 1}/{n_trials}...",
        )
        params = dict(base_params)
        if algorithm in ("random_forest", "extra_trees"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 200, step=50)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 5, 25)
        elif algorithm in ("xgboost", "lightgbm", "gradient_boosting"):
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 200, step=50)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 7)
        elif algorithm == "catboost":
            params["iterations"] = trial.suggest_int("iterations", 50, 200, step=50)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
            params["depth"] = trial.suggest_int("depth", 4, 8)
        elif algorithm == "logistic_regression":
            params["C"] = trial.suggest_float("C", 0.05, 5.0, log=True)
        elif algorithm == "ridge":
            params["alpha"] = trial.suggest_float("alpha", 0.1, 20.0, log=True)

        est = build_estimator(objective, algorithm, params, random_seed=random_seed)
        est.fit(tr_df[feature_cols], tr_df["target"])
        yp, yprob = predict_with_estimator(est, objective, va_df[feature_cols])
        m = compute_objective_metrics(objective, va_df["target"].to_numpy(), yp, yprob)
        if objective == "classification":
            return m.get("roc_auc", m.get("f1", m.get("accuracy", 0.0)))
        return m.get("spearman_ic", -m.get("rmse", 0.0))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed))
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    return {**base_params, **study.best_params}


def train_model_pipeline(
    model_name: str,
    objective: str,
    algorithm: str,
    universe_mode: str = "full",
    sectors: Optional[Sequence[str]] = None,
    industries: Optional[Sequence[str]] = None,
    custom_symbols: Optional[Sequence[str]] = None,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    train_start_date: str = "2018-01-01",
    train_end_date: str = "2023-12-31",
    feature_groups: Optional[Sequence[str]] = None,
    selected_features: Optional[Sequence[str]] = None,
    include_weekly: bool = True,
    target_name: str = "positive_5d_return",
    horizon_days: Optional[int] = None,
    threshold: Optional[float] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    use_optuna: bool = False,
    optuna_trials: int = 8,
    run_cv: bool = True,
    exclude_corporate_actions: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    description: str = "",
    model_role: str = "Primary",
    class_labels: Optional[Dict[str, str]] = None,
    market_db_path: Optional[Path] = None,
    quantlab_db_path: Optional[Path] = None,
    trained_dir: Optional[Path] = None,
    metadata_dir: Optional[Path] = None,
    configs_dir: Optional[Path] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Execute full training workflow, save versioned artifact, and persist metadata."""
    t0 = time.perf_counter()
    emit_progress(progress_cb, 0.02, f"Initializing training run for {model_name} ({algorithm})...")

    target_cfg = TARGET_DEFINITIONS.get(target_name, {})
    eff_horizon = int(horizon_days if horizon_days is not None else target_cfg.get("horizon_days", 5))
    eff_threshold = float(threshold if threshold is not None else target_cfg.get("threshold", 0.0))

    eff_groups = list(feature_groups) if feature_groups else [
        "momentum", "trend", "volatility", "volume", "price_action", "relative_strength"
    ]
    eff_features = list(selected_features) if selected_features else get_available_feature_names(
        feature_groups=eff_groups,
        include_weekly=include_weekly,
    )

    eff_params = {**get_default_hyperparameters(objective, algorithm), **(hyperparameters or {})}
    universe_cfg = {
        "mode": universe_mode,
        "sectors": list(sectors or []),
        "industries": list(industries or []),
        "custom_symbols": list(custom_symbols or []),
        "min_history_days": int(min_history_days),
    }

    model_id = create_model_definition(
        model_name=model_name,
        objective=objective,
        description=description,
        model_role=model_role,
        db_path=quantlab_db_path,
    )
    update_model_role(model_id=model_id, new_role=model_role, db_path=quantlab_db_path)
    fcfg_id = create_feature_config(
        config_name=f"{model_name}_features",
        feature_groups=eff_groups,
        selected_features=eff_features,
        include_weekly=include_weekly,
        parameters={"exclude_corporate_actions": exclude_corporate_actions},
        db_path=quantlab_db_path,
    )
    run_id, version_num = create_training_run(
        model_id=model_id,
        algorithm=algorithm,
        objective=objective,
        feature_config_id=fcfg_id,
        target_name=target_name if objective in SUPERVISED_OBJECTIVES else objective,
        target_config={"horizon_days": eff_horizon, "threshold": eff_threshold},
        hyperparameters=eff_params,
        universe_config=universe_cfg,
        train_start_date=train_start_date,
        train_end_date=train_end_date,
        horizon_days=eff_horizon,
        random_seed=random_seed,
        db_path=quantlab_db_path,
    )

    try:
        dataset, used_features = prepare_dataset(
            universe_mode=universe_mode,
            sectors=sectors,
            industries=industries,
            custom_symbols=custom_symbols,
            min_history_days=min_history_days,
            start_date=train_start_date,
            end_date=train_end_date,
            feature_groups=eff_groups,
            selected_features=eff_features,
            include_weekly=include_weekly,
            objective=objective,
            target_name=target_name,
            horizon_days=eff_horizon,
            threshold=eff_threshold,
            exclude_corporate_actions=exclude_corporate_actions,
            market_db_path=market_db_path,
            quantlab_db_path=quantlab_db_path,
            progress_cb=progress_cb,
        )

        if use_optuna:
            emit_progress(progress_cb, 0.40, f"Starting Optuna tuning ({optuna_trials} trials)...")
            eff_params = _tune_with_optuna(
                dataset=dataset,
                feature_cols=used_features,
                objective=objective,
                algorithm=algorithm,
                base_params=eff_params,
                random_seed=random_seed,
                n_trials=optuna_trials,
                purge_days=eff_horizon,
                progress_cb=progress_cb,
            )

        cv_metrics = {}
        if run_cv and objective in SUPERVISED_OBJECTIVES:
            emit_progress(progress_cb, 0.58, "Running chronological purged cross-validation...")
            cv_metrics = _run_purged_cv(
                dataset=dataset,
                feature_cols=used_features,
                objective=objective,
                algorithm=algorithm,
                hyperparameters=eff_params,
                random_seed=random_seed,
                n_splits=3,
                purge_days=eff_horizon,
                progress_cb=progress_cb,
            )
            if cv_metrics:
                save_training_metrics(run_id, cv_metrics, split_name="in_sample_cv", db_path=quantlab_db_path)

        emit_progress(progress_cb, 0.80, f"Fitting final {algorithm} model on {len(dataset):,} observations...")
        estimator = build_estimator(objective, algorithm, eff_params, random_seed=random_seed)
        X_train = dataset[used_features]
        if objective in SUPERVISED_OBJECTIVES:
            y_train = dataset["target"]
            estimator.fit(X_train, y_train)
            emit_progress(progress_cb, 0.90, "Evaluating training metrics & feature importances...")
            y_pred, y_prob = predict_with_estimator(estimator, objective, X_train)
            train_metrics = compute_objective_metrics(
                objective, y_train.to_numpy(), y_pred, y_prob, estimator=estimator, X=X_train
            )
        else:
            estimator.fit(X_train)
            emit_progress(progress_cb, 0.90, "Evaluating unsupervised model metrics...")
            y_pred, y_prob = predict_with_estimator(estimator, objective, X_train)
            train_metrics = compute_objective_metrics(
                objective, None, y_pred, y_prob, estimator=estimator, X=X_train
            )

        save_training_metrics(run_id, train_metrics, split_name="train", db_path=quantlab_db_path)
        importances = extract_feature_importances(estimator, used_features)
        if objective == "classification":
            state_labels = class_labels or default_class_labels(target_name, eff_threshold)
        elif objective in ("regime_detection", "clustering", "anomaly_detection"):
            state_labels = profile_unsupervised_states(dataset, y_pred, objective)
            if class_labels:
                state_labels.update({str(k): str(v) for k, v in class_labels.items()})
        else:
            state_labels = {}

        emit_progress(progress_cb, 0.96, "Saving model artifact & metadata to Quant Lab DB...")

        t_dir = Path(trained_dir or TRAINED_MODELS_DIR)
        m_dir = Path(metadata_dir or MODEL_METADATA_DIR)
        c_dir = Path(configs_dir or MODEL_CONFIGS_DIR)
        for d in (t_dir, m_dir, c_dir):
            d.mkdir(parents=True, exist_ok=True)

        artifact_path = t_dir / f"{run_id}.joblib"
        metadata_path = m_dir / f"{run_id}.json"
        config_path = c_dir / f"{run_id}.json"

        joblib.dump(estimator, artifact_path)
        sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        file_size = artifact_path.stat().st_size

        config_payload = {
            "run_id": run_id,
            "model_id": model_id,
            "model_name": model_name,
            "version_number": version_num,
            "objective": objective,
            "algorithm": algorithm,
            "target_name": target_name,
            "horizon_days": eff_horizon,
            "threshold": eff_threshold,
            "feature_columns": used_features,
            "feature_groups": eff_groups,
            "include_weekly": include_weekly,
            "hyperparameters": eff_params,
            "universe_config": universe_cfg,
            "train_start_date": train_start_date,
            "train_end_date": train_end_date,
            "random_seed": random_seed,
            "state_labels": state_labels,
        }
        metadata_payload = {
            "run_id": run_id,
            "model_id": model_id,
            "version_number": version_num,
            "num_stocks": int(dataset["symbol"].nunique()),
            "num_observations": int(len(dataset)),
            "num_features": int(len(used_features)),
            "train_metrics": train_metrics,
            "cv_metrics": cv_metrics,
            "feature_importances": importances,
            "state_labels": state_labels,
            "sha256_hash": sha256,
        }
        config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
        metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

        save_model_artifact(
            run_id=run_id,
            artifact_path=str(artifact_path),
            metadata_path=str(metadata_path),
            config_path=str(config_path),
            file_size_bytes=file_size,
            sha256_hash=sha256,
            db_path=quantlab_db_path,
        )

        duration = round(time.perf_counter() - t0, 3)
        complete_training_run(
            run_id=run_id,
            num_stocks=int(dataset["symbol"].nunique()),
            num_observations=int(len(dataset)),
            num_features=int(len(used_features)),
            duration_seconds=duration,
            log_text=f"Completed v{version_num} ({algorithm}) in {duration}s",
            db_path=quantlab_db_path,
        )

        run_row = get_training_run(run_id, db_path=quantlab_db_path)
        if run_row and run_row["model_status"] == "Draft":
            update_model_status(
                model_id=model_id,
                new_status="Trained",
                run_id=run_id,
                notes=f"Trained version {version_num} using {algorithm}",
                db_path=quantlab_db_path,
            )

        return {
            "run_id": run_id,
            "model_id": model_id,
            "version_number": version_num,
            "num_stocks": int(dataset["symbol"].nunique()),
            "num_observations": int(len(dataset)),
            "num_features": int(len(used_features)),
            "feature_columns": used_features,
            "train_metrics": train_metrics,
            "cv_metrics": cv_metrics,
            "feature_importances": importances,
            "state_labels": state_labels,
            "artifact_path": str(artifact_path),
            "duration_seconds": duration,
        }
    except Exception as exc:
        duration = round(time.perf_counter() - t0, 3)
        fail_training_run(run_id=run_id, log_text=str(exc), duration_seconds=duration, db_path=quantlab_db_path)
        raise


def load_trained_artifact(
    run_id: str,
    db_path: Optional[Path] = None,
) -> tuple[Any, Dict[str, Any]]:
    """Load serialized estimator and config/metadata for a training run."""
    art = get_model_artifact(run_id, db_path=db_path)
    if not art:
        raise ValueError(f"No trained artifact found for run_id={run_id}")
    estimator = joblib.load(art["artifact_path"])
    config = json.loads(Path(art["config_path"]).read_text(encoding="utf-8")) if art.get("config_path") else {}
    return estimator, config


def get_run_state_labels(
    run_id: str,
    db_path: Optional[Path] = None,
) -> Dict[int, str]:
    """Return integer-keyed legible class or regime labels for a training run."""
    art = get_model_artifact(run_id, db_path=db_path)
    run = get_training_run(run_id, db_path=db_path)
    raw_labels: Dict[str, str] = {}
    if art and art.get("config_path") and Path(art["config_path"]).exists():
        cfg = json.loads(Path(art["config_path"]).read_text(encoding="utf-8"))
        raw_labels = cfg.get("state_labels") or {}
    if not raw_labels and run:
        if run["objective"] == "classification":
            t_cfg = json.loads(run.get("target_config_json") or "{}")
            raw_labels = default_class_labels(run["target_name"], float(t_cfg.get("threshold", 0.0)))
        elif run["objective"] == "anomaly_detection":
            raw_labels = {"0": "0: Normal Market Behavior", "1": "1: Anomalous / Extreme Event"}
        elif run["objective"] in ("regime_detection", "clustering"):
            hp = json.loads(run.get("hyperparameters_json") or "{}")
            n_st = int(hp.get("n_components", hp.get("n_clusters", 3)))
            raw_labels = {str(i): f"State {i}" for i in range(n_st)}
    return {int(k): str(v) for k, v in raw_labels.items()}


def update_run_state_labels(
    run_id: str,
    new_labels: Dict[int, str],
    db_path: Optional[Path] = None,
) -> None:
    """Persist custom class or regime state labels into a run's config and metadata JSON."""
    art = get_model_artifact(run_id, db_path=db_path)
    if not art:
        raise ValueError(f"No artifact found for run_id={run_id}")
    str_labels = {str(k): str(v) for k, v in new_labels.items()}
    for p_key in ("config_path", "metadata_path"):
        p_str = art.get(p_key)
        if p_str and Path(p_str).exists():
            payload = json.loads(Path(p_str).read_text(encoding="utf-8"))
            payload["state_labels"] = str_labels
            Path(p_str).write_text(json.dumps(payload, indent=2), encoding="utf-8")
