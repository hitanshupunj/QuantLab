"""Phase 2 foundation tests for database isolation, schema initialization, and repositories."""

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.connection import get_market_db
from database.repositories.market_repo import get_market_data_summary, list_sectors
from database.repositories.model_repo import (
    create_feature_config,
    create_model_definition,
    create_training_run,
    list_training_runs,
    update_model_status,
)
from database.schema import init_quantlab_db, list_quantlab_tables


EXPECTED_TABLES = {
    "ml_model_definitions",
    "ml_feature_configs",
    "ml_training_runs",
    "ml_training_metrics",
    "ml_model_artifacts",
    "ml_validation_runs",
    "ml_validation_metrics",
    "ml_predictions",
    "ml_actual_outcomes",
    "ml_strategy_definitions",
    "ml_backtest_runs",
    "ml_backtest_signals",
    "ml_backtest_orders",
    "ml_backtest_trades",
    "ml_backtest_positions",
    "ml_backtest_daily_portfolio",
    "ml_backtest_metrics",
    "ml_benchmark_performance",
    "ml_experiment_comparisons",
    "ml_model_status_history",
    "benchmark_daily_ohlcv",
    "data_quality_flags",
}


def test_market_db_is_strictly_read_only():
    conn = get_market_db()
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE should_fail (id INTEGER)")
    finally:
        conn.close()


def test_market_repo_reads_expected_data():
    summary = get_market_data_summary()
    assert summary["daily_symbols"] >= 1400
    assert summary["daily_rows"] >= 1_300_000
    sectors = list_sectors()
    assert any(s["sector"] == "NIFTY50" and s["stock_count"] == 50 for s in sectors)


def test_quantlab_schema_initializes_idempotently(tmp_path):
    db_path = tmp_path / "test_quantlab.db"
    init_quantlab_db(db_path)
    init_quantlab_db(db_path)  # Second call must be idempotent
    tables = set(list_quantlab_tables(db_path))
    assert EXPECTED_TABLES.issubset(tables)


def test_model_repo_versioned_runs_and_status_history(tmp_path):
    db_path = tmp_path / "test_repo.db"
    init_quantlab_db(db_path)

    model_id = create_model_definition(
        model_name="Momentum Predictor",
        objective="classification",
        description="5-day positive return classifier",
        db_path=db_path,
    )
    fcfg_id = create_feature_config(
        config_name="Daily+Weekly Base",
        feature_groups=["momentum", "trend", "volatility"],
        selected_features=["rsi14", "ema20", "atr_pct"],
        include_weekly=True,
        db_path=db_path,
    )

    run1, v1 = create_training_run(
        model_id=model_id,
        algorithm="xgboost",
        objective="classification",
        feature_config_id=fcfg_id,
        target_name="positive_5d_return",
        target_config={"horizon_days": 5, "threshold": 0.0},
        hyperparameters={"max_depth": 5},
        universe_config={"min_days": 500},
        train_start_date="2023-06-01",
        train_end_date="2025-05-31",
        db_path=db_path,
    )
    run2, v2 = create_training_run(
        model_id=model_id,
        algorithm="lightgbm",
        objective="classification",
        feature_config_id=fcfg_id,
        target_name="positive_5d_return",
        target_config={"horizon_days": 5, "threshold": 0.0},
        hyperparameters={"num_leaves": 31},
        universe_config={"min_days": 500},
        train_start_date="2023-06-01",
        train_end_date="2025-05-31",
        db_path=db_path,
    )

    assert v1 == 1
    assert v2 == 2
    assert run1 != run2

    runs = list_training_runs(db_path=db_path)
    assert len(runs) == 2

    update_model_status(model_id, "Trained", run_id=run2, notes="Completed v2", db_path=db_path)
    runs_after = list_training_runs(db_path=db_path)
    assert runs_after[0]["model_status"] == "Trained"

    from database.repositories.model_repo import delete_model_definition, list_model_definitions, update_model_role
    update_model_role(model_id, "Confirmatory", db_path=db_path)
    models = list_model_definitions(db_path=db_path)
    assert models[0]["model_role"] == "Confirmatory"

    del_res = delete_model_definition(model_id, db_path=db_path)
    assert del_res["runs_deleted"] == 2
    assert list_model_definitions(db_path=db_path) == []
    assert list_training_runs(db_path=db_path) == []

