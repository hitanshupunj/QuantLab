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
            INSERT INTO ml_model_definitions (model_id, model_name, objective, description, current_status)
            VALUES (?, ?, ?, ?, 'Draft')
            """,
            (model_id, model_name, objective, description),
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
            SELECT r.*, m.model_name, m.current_status AS model_status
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
