"""SQLite schema definition and idempotent initializer for bullradar_quantlab.db."""

from pathlib import Path
import sqlite3
from typing import Optional

from database.connection import quantlab_db_session

QUANTLAB_SCHEMA_SQL = """
-- 1. Model definitions (identity & high-level configuration)
CREATE TABLE IF NOT EXISTS ml_model_definitions (
    model_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL UNIQUE,
    objective TEXT NOT NULL, -- classification, regression, ranking, anomaly_detection, clustering, regime_detection
    model_role TEXT NOT NULL DEFAULT 'Primary', -- Primary, Confirmatory, Regime
    description TEXT,
    current_status TEXT NOT NULL DEFAULT 'Draft',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Feature configurations (selected feature groups, indicators, multi-timeframe flags)
CREATE TABLE IF NOT EXISTS ml_feature_configs (
    feature_config_id TEXT PRIMARY KEY,
    config_name TEXT NOT NULL,
    feature_groups_json TEXT NOT NULL,
    selected_features_json TEXT NOT NULL,
    include_weekly INTEGER NOT NULL DEFAULT 1,
    parameters_json TEXT,
    feature_version TEXT NOT NULL DEFAULT '1.0.0',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 3. Individual training executions (never overwrite prior runs)
CREATE TABLE IF NOT EXISTS ml_training_runs (
    run_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    algorithm TEXT NOT NULL,
    objective TEXT NOT NULL,
    feature_config_id TEXT NOT NULL,
    target_name TEXT NOT NULL,
    target_config_json TEXT NOT NULL,
    hyperparameters_json TEXT NOT NULL,
    universe_config_json TEXT NOT NULL,
    train_start_date TEXT NOT NULL,
    train_end_date TEXT NOT NULL,
    horizon_days INTEGER NOT NULL DEFAULT 5,
    num_stocks INTEGER NOT NULL DEFAULT 0,
    num_observations INTEGER NOT NULL DEFAULT 0,
    num_features INTEGER NOT NULL DEFAULT 0,
    random_seed INTEGER NOT NULL DEFAULT 42,
    duration_seconds REAL,
    status TEXT NOT NULL DEFAULT 'PENDING', -- PENDING, RUNNING, COMPLETED, FAILED
    log_text TEXT,
    data_snapshot_version TEXT,
    feature_version TEXT,
    code_version TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (model_id) REFERENCES ml_model_definitions(model_id),
    FOREIGN KEY (feature_config_id) REFERENCES ml_feature_configs(feature_config_id),
    UNIQUE (model_id, version_number)
);
CREATE INDEX IF NOT EXISTS idx_training_runs_model ON ml_training_runs(model_id, version_number);

-- 4. Training metrics (per run & split)
CREATE TABLE IF NOT EXISTS ml_training_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    split_name TEXT NOT NULL DEFAULT 'train', -- train, in_sample_cv
    metric_name TEXT NOT NULL,
    metric_value REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_training_metrics_run ON ml_training_metrics(run_id);

-- 5. Trained model artifact file references
CREATE TABLE IF NOT EXISTS ml_model_artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    artifact_path TEXT NOT NULL,
    metadata_path TEXT,
    config_path TEXT,
    serializer TEXT NOT NULL DEFAULT 'joblib',
    file_size_bytes INTEGER,
    sha256_hash TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id)
);

-- 6. Validation executions
CREATE TABLE IF NOT EXISTS ml_validation_runs (
    validation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    validation_method TEXT NOT NULL, -- out_of_sample, walk_forward, unseen_stock
    val_start_date TEXT NOT NULL,
    val_end_date TEXT NOT NULL,
    purge_days INTEGER NOT NULL DEFAULT 5,
    universe_config_json TEXT,
    fold_index INTEGER NOT NULL DEFAULT 0,
    overlaps_training INTEGER NOT NULL DEFAULT 0,
    num_observations INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'COMPLETED',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_validation_runs_run ON ml_validation_runs(run_id);

-- 7. Validation metrics
CREATE TABLE IF NOT EXISTS ml_validation_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    validation_id TEXT NOT NULL,
    segment_type TEXT NOT NULL DEFAULT 'overall', -- overall, sector, regime, fold, period
    segment_key TEXT NOT NULL DEFAULT 'ALL',
    metric_name TEXT NOT NULL,
    metric_value REAL,
    FOREIGN KEY (validation_id) REFERENCES ml_validation_runs(validation_id)
);
CREATE INDEX IF NOT EXISTS idx_validation_metrics_val ON ml_validation_metrics(validation_id);

-- 8. Historical model predictions
CREATE TABLE IF NOT EXISTS ml_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    validation_id TEXT,
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    predicted_value REAL,
    predicted_prob REAL,
    predicted_rank INTEGER,
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id),
    FOREIGN KEY (validation_id) REFERENCES ml_validation_runs(validation_id)
);
CREATE INDEX IF NOT EXISTS idx_predictions_run_date ON ml_predictions(run_id, trade_date);
CREATE INDEX IF NOT EXISTS idx_predictions_val ON ml_predictions(validation_id);

-- 9. Actual future outcomes aligned to predictions
CREATE TABLE IF NOT EXISTS ml_actual_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    actual_return REAL,
    actual_label INTEGER,
    FOREIGN KEY (prediction_id) REFERENCES ml_predictions(id)
);
CREATE INDEX IF NOT EXISTS idx_actual_outcomes_pred ON ml_actual_outcomes(prediction_id);

-- 10. Trading strategy configurations
CREATE TABLE IF NOT EXISTS ml_strategy_definitions (
    strategy_id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL UNIQUE,
    selection_method TEXT NOT NULL DEFAULT 'top_n', -- top_n, min_prob, min_return
    top_n INTEGER NOT NULL DEFAULT 10,
    min_probability REAL DEFAULT 0.65,
    min_expected_return REAL,
    allocation_method TEXT NOT NULL DEFAULT 'equal_weight',
    max_allocation_pct REAL DEFAULT 0.15,
    holding_days INTEGER NOT NULL DEFAULT 5,
    entry_timing TEXT NOT NULL DEFAULT 'next_open',
    exit_timing TEXT NOT NULL DEFAULT 'close_after_n',
    stop_loss_pct REAL,
    take_profit_pct REAL,
    trailing_stop_pct REAL,
    non_overlapping INTEGER NOT NULL DEFAULT 1,
    costs_config_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 10b. Saved Master Strategies (searchable, replayable, editable, deletable)
CREATE TABLE IF NOT EXISTS ml_master_strategies (
    master_id TEXT PRIMARY KEY,
    master_name TEXT NOT NULL UNIQUE,
    notes TEXT,
    primary_run_id TEXT NOT NULL,
    ranking_run_id TEXT,
    regime_run_id TEXT,
    strategy_config_json TEXT NOT NULL,
    universe_config_json TEXT NOT NULL,
    combo_config_json TEXT,
    benchmark_symbol TEXT NOT NULL DEFAULT 'NIFTY50_EW',
    initial_capital REAL NOT NULL DEFAULT 1000000.0,
    source_backtest_id TEXT,
    last_cagr_pct REAL,
    last_alpha_pct REAL,
    last_sharpe_ratio REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 11. Backtesting executions
CREATE TABLE IF NOT EXISTS ml_backtest_runs (
    backtest_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    backtest_start_date TEXT NOT NULL,
    backtest_end_date TEXT NOT NULL,
    initial_capital REAL NOT NULL DEFAULT 1000000.0,
    benchmark_symbol TEXT NOT NULL DEFAULT 'NIFTY50_EW',
    universe_config_json TEXT,
    status TEXT NOT NULL DEFAULT 'COMPLETED',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id),
    FOREIGN KEY (strategy_id) REFERENCES ml_strategy_definitions(strategy_id)
);
CREATE INDEX IF NOT EXISTS idx_backtest_runs_run ON ml_backtest_runs(run_id);

-- 12. Historical backtest signals
CREATE TABLE IF NOT EXISTS ml_backtest_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    signal_score REAL,
    predicted_prob REAL,
    rank_order INTEGER,
    selected INTEGER NOT NULL DEFAULT 0,
    exclusion_reason TEXT,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id)
);
CREATE INDEX IF NOT EXISTS idx_bt_signals_bt_date ON ml_backtest_signals(backtest_id, signal_date);

-- 13. Simulated orders
CREATE TABLE IF NOT EXISTS ml_backtest_orders (
    order_id TEXT PRIMARY KEY,
    backtest_id TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    execution_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL, -- BUY, SELL
    quantity INTEGER NOT NULL,
    order_price REAL NOT NULL,
    executed_price REAL NOT NULL,
    transaction_cost REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'FILLED',
    reason TEXT,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id)
);
CREATE INDEX IF NOT EXISTS idx_bt_orders_bt ON ml_backtest_orders(backtest_id, execution_date);

-- 14. Completed simulated trades
CREATE TABLE IF NOT EXISTS ml_backtest_trades (
    trade_id TEXT PRIMARY KEY,
    backtest_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    sector TEXT,
    entry_date TEXT NOT NULL,
    exit_date TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    total_costs REAL NOT NULL,
    net_pnl REAL NOT NULL,
    return_pct REAL NOT NULL,
    holding_days INTEGER NOT NULL,
    exit_reason TEXT NOT NULL,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id)
);
CREATE INDEX IF NOT EXISTS idx_bt_trades_bt ON ml_backtest_trades(backtest_id);

-- 15. Historical positions snapshot
CREATE TABLE IF NOT EXISTS ml_backtest_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    entry_price REAL NOT NULL,
    market_price REAL NOT NULL,
    market_value REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id)
);
CREATE INDEX IF NOT EXISTS idx_bt_positions_bt_date ON ml_backtest_positions(backtest_id, trade_date);

-- 16. Daily portfolio valuations
CREATE TABLE IF NOT EXISTS ml_backtest_daily_portfolio (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    cash REAL NOT NULL,
    invested_value REAL NOT NULL,
    total_equity REAL NOT NULL,
    daily_return REAL NOT NULL DEFAULT 0.0,
    drawdown_pct REAL NOT NULL DEFAULT 0.0,
    open_positions_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id),
    UNIQUE (backtest_id, trade_date)
);

-- 17. Backtesting summary statistics
CREATE TABLE IF NOT EXISTS ml_backtest_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id)
);
CREATE INDEX IF NOT EXISTS idx_bt_metrics_bt ON ml_backtest_metrics(backtest_id);

-- 18. Benchmark results aligned to backtest period
CREATE TABLE IF NOT EXISTS ml_benchmark_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    backtest_id TEXT NOT NULL,
    benchmark_symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    benchmark_close REAL NOT NULL,
    benchmark_equity REAL NOT NULL,
    daily_return REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (backtest_id) REFERENCES ml_backtest_runs(backtest_id),
    UNIQUE (backtest_id, benchmark_symbol, trade_date)
);

-- 19. Experiment comparisons
CREATE TABLE IF NOT EXISTS ml_experiment_comparisons (
    comparison_id TEXT PRIMARY KEY,
    comparison_name TEXT NOT NULL,
    description TEXT,
    run_ids_json TEXT NOT NULL,
    backtest_ids_json TEXT,
    comparison_summary_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 20. Model lifecycle changes
CREATE TABLE IF NOT EXISTS ml_model_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    run_id TEXT,
    old_status TEXT,
    new_status TEXT NOT NULL,
    notes TEXT,
    changed_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (model_id) REFERENCES ml_model_definitions(model_id),
    FOREIGN KEY (run_id) REFERENCES ml_training_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_status_history_model ON ml_model_status_history(model_id);

-- 21. Equal-weighted NIFTY50 & custom benchmark daily series
CREATE TABLE IF NOT EXISTS benchmark_daily_ohlcv (
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL NOT NULL,
    daily_return REAL,
    constituents_used INTEGER,
    PRIMARY KEY (symbol, trade_date)
);

-- 22. Corporate-action & data-quality flags detected in market_data.db
CREATE TABLE IF NOT EXISTS data_quality_flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    flag_type TEXT NOT NULL, -- CORPORATE_ACTION_SPIKE, ZERO_VOLUME, SHORT_HISTORY
    daily_return REAL,
    prev_close REAL,
    close REAL,
    details TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (symbol, trade_date, flag_type)
);
CREATE INDEX IF NOT EXISTS idx_dq_flags_sym_date ON data_quality_flags(symbol, trade_date);
"""


def init_quantlab_db(db_path: Optional[Path] = None) -> None:
    """Create all Quant Lab tables and indexes idempotently."""
    with quantlab_db_session(db_path) as conn:
        conn.executescript(QUANTLAB_SCHEMA_SQL)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(ml_model_definitions)").fetchall()}
        if "model_role" not in cols:
            conn.execute("ALTER TABLE ml_model_definitions ADD COLUMN model_role TEXT NOT NULL DEFAULT 'Primary'")


def list_quantlab_tables(db_path: Optional[Path] = None) -> list[str]:
    """Return sorted list of user tables in bullradar_quantlab.db."""
    with quantlab_db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [r["name"] for r in rows]
