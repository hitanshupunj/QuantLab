"""Repository for ML model definitions, feature configs, training runs, artifacts, and status history."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from database.connection import quantlab_db_session


def create_model_definition(
    model_name: str,
    objective: str,
    description: str = "",
    model_role: str = "Primary",
    db_path: Optional[Path] = None,
) -> str:
    """Create a model definition or return existing model_id if name already exists."""
    with quantlab_db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT model_id FROM ml_model_definitions WHERE model_name = ?",
            (model_name,),
        ).fetchone()
        if existing:
            return existing["model_id"]

        model_id = f"MOD-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO ml_model_definitions (model_id, model_name, objective, model_role, description, current_status)
            VALUES (?, ?, ?, ?, ?, 'Draft')
            """,
            (model_id, model_name, objective, model_role, description),
        )
        conn.execute(
            """
            INSERT INTO ml_model_status_history (model_id, old_status, new_status, notes)
            VALUES (?, NULL, 'Draft', 'Initial model definition created')
            """,
            (model_id,),
        )
        return model_id


def create_feature_config(
    config_name: str,
    feature_groups: List[str],
    selected_features: List[str],
    include_weekly: bool = True,
    parameters: Optional[Dict[str, Any]] = None,
    feature_version: str = "1.0.0",
    db_path: Optional[Path] = None,
) -> str:
    """Persist a feature configuration and return its ID."""
    feature_config_id = f"FCFG-{uuid.uuid4().hex[:10].upper()}"
    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ml_feature_configs (
                feature_config_id, config_name, feature_groups_json,
                selected_features_json, include_weekly, parameters_json, feature_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feature_config_id,
                config_name,
                json.dumps(feature_groups),
                json.dumps(selected_features),
                1 if include_weekly else 0,
                json.dumps(parameters or {}),
                feature_version,
            ),
        )
    return feature_config_id


def create_training_run(
    model_id: str,
    algorithm: str,
    objective: str,
    feature_config_id: str,
    target_name: str,
    target_config: Dict[str, Any],
    hyperparameters: Dict[str, Any],
    universe_config: Dict[str, Any],
    train_start_date: str,
    train_end_date: str,
    horizon_days: int = 5,
    random_seed: int = 42,
    data_snapshot_version: str = "market_data_v1",
    feature_version: str = "1.0.0",
    code_version: str = "0.1.0",
    db_path: Optional[Path] = None,
) -> tuple[str, int]:
    """Create a new versioned training run without overwriting any prior run."""
    run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(version_number), 0) AS max_ver FROM ml_training_runs WHERE model_id = ?",
            (model_id,),
        ).fetchone()
        next_version = int(row["max_ver"]) + 1
        conn.execute(
            """
            INSERT INTO ml_training_runs (
                run_id, model_id, version_number, algorithm, objective,
                feature_config_id, target_name, target_config_json,
                hyperparameters_json, universe_config_json,
                train_start_date, train_end_date, horizon_days, random_seed,
                status, data_snapshot_version, feature_version, code_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?)
            """,
            (
                run_id,
                model_id,
                next_version,
                algorithm,
                objective,
                feature_config_id,
                target_name,
                json.dumps(target_config),
                json.dumps(hyperparameters),
                json.dumps(universe_config),
                train_start_date,
                train_end_date,
                horizon_days,
                random_seed,
                data_snapshot_version,
                feature_version,
                code_version,
            ),
        )
    return run_id, next_version


def update_model_status(
    model_id: str,
    new_status: str,
    run_id: Optional[str] = None,
    notes: str = "",
    db_path: Optional[Path] = None,
) -> None:
    """Transition model lifecycle status and record an immutable audit entry."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            "SELECT current_status FROM ml_model_definitions WHERE model_id = ?",
            (model_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Model ID not found: {model_id}")
        old_status = row["current_status"]
        conn.execute(
            """
            UPDATE ml_model_definitions
            SET current_status = ?, updated_at = datetime('now')
            WHERE model_id = ?
            """,
            (new_status, model_id),
        )
        conn.execute(
            """
            INSERT INTO ml_model_status_history (model_id, run_id, old_status, new_status, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (model_id, run_id, old_status, new_status, notes),
        )


def list_training_runs(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return all training runs joined with model names, newest first."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.*, m.model_name, m.model_role, m.current_status AS model_status
            FROM ml_training_runs r
            JOIN ml_model_definitions m ON r.model_id = m.model_id
            ORDER BY r.created_at DESC, r.version_number DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def list_model_definitions(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return all registered model definitions."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ml_model_definitions ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def complete_training_run(
    run_id: str,
    num_stocks: int,
    num_observations: int,
    num_features: int,
    duration_seconds: float,
    log_text: str = "",
    db_path: Optional[Path] = None,
) -> None:
    """Mark a training run as COMPLETED with dataset stats and duration."""
    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE ml_training_runs
            SET status = 'COMPLETED',
                num_stocks = ?,
                num_observations = ?,
                num_features = ?,
                duration_seconds = ?,
                log_text = ?
            WHERE run_id = ?
            """,
            (num_stocks, num_observations, num_features, duration_seconds, log_text, run_id),
        )


def fail_training_run(
    run_id: str,
    log_text: str,
    duration_seconds: float = 0.0,
    db_path: Optional[Path] = None,
) -> None:
    """Mark a training run as FAILED and store error log."""
    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE ml_training_runs
            SET status = 'FAILED',
                duration_seconds = ?,
                log_text = ?
            WHERE run_id = ?
            """,
            (duration_seconds, log_text, run_id),
        )


def save_training_metrics(
    run_id: str,
    metrics: Dict[str, float],
    split_name: str = "train",
    db_path: Optional[Path] = None,
) -> None:
    """Persist training or in-sample CV metrics for a run."""
    with quantlab_db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO ml_training_metrics (run_id, split_name, metric_name, metric_value)
            VALUES (?, ?, ?, ?)
            """,
            [(run_id, split_name, k, float(v) if v is not None else None) for k, v in metrics.items()],
        )


def get_training_metrics(
    run_id: str,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return all metrics for a training run."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT split_name, metric_name, metric_value, created_at
            FROM ml_training_metrics
            WHERE run_id = ?
            ORDER BY split_name, metric_name
            """,
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_model_artifact(
    run_id: str,
    artifact_path: str,
    metadata_path: str,
    config_path: str,
    file_size_bytes: int,
    sha256_hash: str,
    serializer: str = "joblib",
    db_path: Optional[Path] = None,
) -> str:
    """Persist trained model artifact metadata and return artifact_id."""
    artifact_id = f"ART-{uuid.uuid4().hex[:10].upper()}"
    with quantlab_db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ml_model_artifacts (
                artifact_id, run_id, artifact_path, metadata_path,
                config_path, serializer, file_size_bytes, sha256_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                run_id,
                artifact_path,
                metadata_path,
                config_path,
                serializer,
                file_size_bytes,
                sha256_hash,
            ),
        )
    return artifact_id


def get_model_artifact(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Fetch artifact record for a given run_id."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM ml_model_artifacts WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return dict(row) if row else None


def get_training_run(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single training run joined with model definition."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT r.*, m.model_name, m.model_role, m.current_status AS model_status
            FROM ml_training_runs r
            JOIN ml_model_definitions m ON r.model_id = m.model_id
            WHERE r.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return dict(row) if row else None


def get_feature_config(feature_config_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Fetch a feature configuration by ID."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM ml_feature_configs WHERE feature_config_id = ?",
            (feature_config_id,),
        ).fetchone()
        return dict(row) if row else None


def get_model_status_history(model_id: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return chronological lifecycle status audit trail for a model."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM ml_model_status_history
            WHERE model_id = ?
            ORDER BY changed_at DESC, id DESC
            """,
            (model_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_model_role(
    model_id: str,
    new_role: str,
    db_path: Optional[Path] = None,
) -> None:
    """Update a model's role tag (Primary, Confirmatory, Regime)."""
    with quantlab_db_session(db_path) as conn:
        row = conn.execute(
            "SELECT model_id FROM ml_model_definitions WHERE model_id = ?",
            (model_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Model ID not found: {model_id}")
        conn.execute(
            "UPDATE ml_model_definitions SET model_role = ?, updated_at = datetime('now') WHERE model_id = ?",
            (new_role, model_id),
        )


def delete_model_definition(
    model_id: str,
    db_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Delete a model, its training runs, validations, backtests, and disk artifacts."""
    artifact_files: List[Path] = []
    with quantlab_db_session(db_path) as conn:
        run_rows = conn.execute(
            "SELECT run_id FROM ml_training_runs WHERE model_id = ?",
            (model_id,),
        ).fetchall()
        run_ids = [r["run_id"] for r in run_rows]

        if run_ids:
            ph_runs = ",".join("?" for _ in run_ids)
            art_rows = conn.execute(
                f"SELECT artifact_path, metadata_path, config_path FROM ml_model_artifacts WHERE run_id IN ({ph_runs})",
                run_ids,
            ).fetchall()
            for ar in art_rows:
                for col in ("artifact_path", "metadata_path", "config_path"):
                    if ar[col]:
                        artifact_files.append(Path(ar[col]))

            bt_rows = conn.execute(
                f"SELECT backtest_id FROM ml_backtest_runs WHERE run_id IN ({ph_runs})",
                run_ids,
            ).fetchall()
            bt_id_set = {b["backtest_id"] for b in bt_rows}

            # Also find any backtests where this model was used as Secondary (Model B) or Regime (Model C)
            all_bt_strats = conn.execute(
                """
                SELECT b.backtest_id, s.costs_config_json
                FROM ml_backtest_runs b
                JOIN ml_strategy_definitions s ON b.strategy_id = s.strategy_id
                """
            ).fetchall()
            run_id_set = set(run_ids)
            for b_row in all_bt_strats:
                try:
                    combo = json.loads(b_row["costs_config_json"] or "{}").get("combo_config") or {}
                except Exception:
                    combo = {}
                if combo.get("ranking_run_id") in run_id_set or combo.get("regime_run_id") in run_id_set:
                    bt_id_set.add(b_row["backtest_id"])

            bt_ids = sorted(bt_id_set)
            if bt_ids:
                ph_bt = ",".join("?" for _ in bt_ids)
                for tbl in (
                    "ml_benchmark_performance",
                    "ml_backtest_metrics",
                    "ml_backtest_daily_portfolio",
                    "ml_backtest_positions",
                    "ml_backtest_trades",
                    "ml_backtest_orders",
                    "ml_backtest_signals",
                ):
                    conn.execute(f"DELETE FROM {tbl} WHERE backtest_id IN ({ph_bt})", bt_ids)
                conn.execute(f"DELETE FROM ml_backtest_runs WHERE backtest_id IN ({ph_bt})", bt_ids)

            pred_rows = conn.execute(
                f"SELECT id FROM ml_predictions WHERE run_id IN ({ph_runs})",
                run_ids,
            ).fetchall()
            pred_ids = [p["id"] for p in pred_rows]
            if pred_ids:
                ph_pred = ",".join("?" for _ in pred_ids)
                conn.execute(f"DELETE FROM ml_actual_outcomes WHERE prediction_id IN ({ph_pred})", pred_ids)
                conn.execute(f"DELETE FROM ml_predictions WHERE id IN ({ph_pred})", pred_ids)

            val_rows = conn.execute(
                f"SELECT validation_id FROM ml_validation_runs WHERE run_id IN ({ph_runs})",
                run_ids,
            ).fetchall()
            val_ids = [v["validation_id"] for v in val_rows]
            if val_ids:
                ph_val = ",".join("?" for _ in val_ids)
                conn.execute(f"DELETE FROM ml_validation_metrics WHERE validation_id IN ({ph_val})", val_ids)
                conn.execute(f"DELETE FROM ml_validation_runs WHERE validation_id IN ({ph_val})", val_ids)

            conn.execute(f"DELETE FROM ml_training_metrics WHERE run_id IN ({ph_runs})", run_ids)
            conn.execute(f"DELETE FROM ml_model_artifacts WHERE run_id IN ({ph_runs})", run_ids)
            conn.execute("DELETE FROM ml_model_status_history WHERE model_id = ?", (model_id,))
            conn.execute(f"DELETE FROM ml_training_runs WHERE run_id IN ({ph_runs})", run_ids)
        else:
            conn.execute("DELETE FROM ml_model_status_history WHERE model_id = ?", (model_id,))

        conn.execute("DELETE FROM ml_model_definitions WHERE model_id = ?", (model_id,))

    removed_files = 0
    for fpath in artifact_files:
        try:
            if fpath.exists():
                fpath.unlink()
                removed_files += 1
        except OSError:
            pass

    return {"runs_deleted": len(run_ids), "files_deleted": removed_files}


