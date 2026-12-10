"""Integration tests for Phases 5-8: ML Training, Validation, and Backtesting."""

from pathlib import Path
import pytest

from database.connection import quantlab_db_session
from database.repositories.model_repo import get_model_status_history, get_training_metrics, get_training_run
from database.schema import init_quantlab_db
from engines.backtest_engine import create_strategy_definition, get_backtest_details, run_backtest
from engines.data_loader import build_and_store_nifty50_ew_benchmark, scan_and_store_data_quality_flags
from engines.validation_engine import (
    get_validation_details,
    run_out_of_sample_validation,
    run_unseen_stock_validation,
    run_walk_forward_validation,
)
from ml.factory import list_algorithms, list_objectives
from ml.trainer import load_trained_artifact, train_model_pipeline


@pytest.fixture()
def quantlab_env(tmp_path: Path):
    db_path = tmp_path / "test_quantlab.db"
    init_quantlab_db(db_path)
    scan_and_store_data_quality_flags(quantlab_db_path=db_path)
    build_and_store_nifty50_ew_benchmark(quantlab_db_path=db_path)
    return {
        "db_path": db_path,
        "trained_dir": tmp_path / "trained",
        "metadata_dir": tmp_path / "metadata",
        "configs_dir": tmp_path / "configs",
    }


def test_all_ml_objectives_train_and_persist(quantlab_env):
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    objective_cases = [
        ("classification", "lightgbm", "positive_5d_return"),
        ("regression", "ridge", "expected_5d_return"),
        ("ranking", "lightgbm", "forward_return_rank"),
        ("clustering", "kmeans", "clustering"),
        ("anomaly_detection", "isolation_forest", "anomaly_detection"),
        ("regime_detection", "gaussian_hmm", "regime_detection"),
    ]
    for idx, (obj, algo, target) in enumerate(objective_cases):
        res = train_model_pipeline(
            model_name=f"test_{obj}_{idx}",
            objective=obj,
            algorithm=algo,
            universe_mode="individual",
            custom_symbols=symbols,
            min_history_days=200,
            train_start_date="2023-01-01",
            train_end_date="2023-12-31",
            feature_groups=["momentum", "volatility"],
            include_weekly=False,
            target_name=target,
            run_cv=False,
            quantlab_db_path=quantlab_env["db_path"],
            trained_dir=quantlab_env["trained_dir"],
            metadata_dir=quantlab_env["metadata_dir"],
            configs_dir=quantlab_env["configs_dir"],
        )
        assert res["num_observations"] > 50
        assert Path(res["artifact_path"]).exists()
        est, cfg = load_trained_artifact(res["run_id"], db_path=quantlab_env["db_path"])
        assert est is not None
        assert cfg["objective"] == obj


def test_training_validation_and_backtest_end_to_end(quantlab_env):
    db_path = quantlab_env["db_path"]
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]

    # Phase 5: Train classification model with purged CV
    train_res = train_model_pipeline(
        model_name="e2e_xgb_clf",
        objective="classification",
        algorithm="xgboost",
        universe_mode="individual",
        custom_symbols=symbols,
        min_history_days=200,
        train_start_date="2022-01-01",
        train_end_date="2023-06-30",
        feature_groups=["momentum", "trend", "volatility"],
        include_weekly=True,
        target_name="positive_5d_return",
        hyperparameters={"n_estimators": 30, "max_depth": 3},
        run_cv=True,
        quantlab_db_path=db_path,
        trained_dir=quantlab_env["trained_dir"],
        metadata_dir=quantlab_env["metadata_dir"],
        configs_dir=quantlab_env["configs_dir"],
    )
    run_id = train_res["run_id"]
    run_row = get_training_run(run_id, db_path=db_path)
    assert run_row["status"] == "COMPLETED"
    assert run_row["model_status"] == "Trained"
    assert len(get_training_metrics(run_id, db_path=db_path)) > 0
    assert len(get_model_status_history(train_res["model_id"], db_path=db_path)) >= 2

    # Phase 7a: Out-of-sample validation
    oos = run_out_of_sample_validation(
        run_id=run_id,
        val_start_date="2023-07-15",
        val_end_date="2024-03-31",
        purge_days=5,
        quantlab_db_path=db_path,
    )
    assert oos["num_observations"] > 100
    assert "accuracy" in oos["overall_metrics"]
    oos_det = get_validation_details(oos["validation_id"], db_path=db_path)
    assert len(oos_det["predictions"]) > 0

    # Phase 7b: Walk-forward validation
    wf_list = run_walk_forward_validation(
        run_id=run_id,
        wf_start_date="2022-06-01",
        wf_end_date="2024-03-31",
        n_folds=2,
        purge_days=5,
        quantlab_db_path=db_path,
    )
    assert len(wf_list) == 2

    # Phase 7c: Unseen-stock validation
    unseen = run_unseen_stock_validation(
        run_id=run_id,
        unseen_symbols=["WIPRO", "LT"],
        val_start_date="2023-07-15",
        val_end_date="2024-03-31",
        quantlab_db_path=db_path,
    )
    assert unseen["num_observations"] > 50

    # Phase 8: Strategy Backtester
    strat_id = create_strategy_definition(
        strategy_name="e2e_top3_5d",
        selection_method="top_n",
        top_n=3,
        holding_days=5,
        max_allocation_pct=0.33,
        stop_loss_pct=0.05,
        take_profit_pct=0.10,
        non_overlapping=True,
        db_path=db_path,
    )
    bt = run_backtest(
        run_id=run_id,
        strategy_id=strat_id,
        backtest_start_date="2023-07-15",
        backtest_end_date="2024-03-31",
        initial_capital=1_000_000.0,
        quantlab_db_path=db_path,
    )
    assert bt["metrics"]["total_trades"] > 0
    bt_det = get_backtest_details(bt["backtest_id"], db_path=db_path)
    assert len(bt_det["portfolio"]) > 50
    assert len(bt_det["benchmark"]) > 50
    assert len(bt_det["trades"]) == int(bt["metrics"]["total_trades"])

    with quantlab_db_session(db_path) as conn:
        sig_cnt = conn.execute("SELECT COUNT(*) FROM ml_backtest_signals WHERE backtest_id = ?", (bt["backtest_id"],)).fetchone()[0]
        ord_cnt = conn.execute("SELECT COUNT(*) FROM ml_backtest_orders WHERE backtest_id = ?", (bt["backtest_id"],)).fetchone()[0]
        assert sig_cnt > 0
        assert ord_cnt > 0

    # Phase 8b: Indicator-based exits (daily RSI, weekly RSI, SMA50)
    for mode, extra in [
        ("rsi_daily_below", {"rsi_threshold": 55.0, "enforce_max_holding": True}),
        ("rsi_weekly_below", {"rsi_threshold": 55.0, "enforce_max_holding": True}),
        ("price_below_sma50", {"enforce_max_holding": True}),
    ]:
        s_ind = create_strategy_definition(
            strategy_name=f"e2e_{mode}",
            selection_method="top_n",
            top_n=3,
            holding_days=30,
            max_allocation_pct=0.33,
            non_overlapping=True,
            exit_rules={"mode": mode, **extra},
            db_path=db_path,
        )
        bt_ind = run_backtest(
            run_id=run_id,
            strategy_id=s_ind,
            backtest_start_date="2023-07-15",
            backtest_end_date="2024-03-31",
            initial_capital=1_000_000.0,
            quantlab_db_path=db_path,
        )
        assert bt_ind["metrics"]["total_trades"] > 0


def test_factory_registry_completeness():
    objs = list_objectives()
    assert set(objs) == {"classification", "regression", "ranking", "clustering", "anomaly_detection", "regime_detection"}
    for obj in objs:
        assert len(list_algorithms(obj)) >= 1


def test_multi_model_combo_backtest(quantlab_env):
    db_path = quantlab_env["db_path"]
    symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]

    common = dict(
        universe_mode="individual",
        custom_symbols=symbols,
        min_history_days=200,
        train_start_date="2023-01-01",
        train_end_date="2023-09-30",
        feature_groups=["momentum", "volatility"],
        include_weekly=False,
        run_cv=False,
        quantlab_db_path=db_path,
        trained_dir=quantlab_env["trained_dir"],
        metadata_dir=quantlab_env["metadata_dir"],
        configs_dir=quantlab_env["configs_dir"],
    )
    res_a = train_model_pipeline(model_name="combo_clf", objective="classification", algorithm="lightgbm", target_name="positive_5d_return", **common)
    res_b = train_model_pipeline(model_name="combo_rank", objective="ranking", algorithm="ridge", target_name="forward_return_rank", **common)
    res_c = train_model_pipeline(model_name="combo_reg", objective="regime_detection", algorithm="gaussian_hmm", target_name="regime_detection", **common)

    strat_id = create_strategy_definition(
        strategy_name="combo_a_b_c",
        selection_method="top_n",
        top_n=3,
        holding_days=5,
        max_allocation_pct=0.33,
        combo_config={
            "ranking_run_id": res_b["run_id"],
            "primary_weight": 0.6,
            "regime_run_id": res_c["run_id"],
            "regime_scope": "market_mode",
            "regime_action": "skip_entries",
            "allowed_regimes": [0, 1, 2],
        },
        db_path=db_path,
    )
    bt = run_backtest(
        run_id=res_a["run_id"],
        strategy_id=strat_id,
        backtest_start_date="2023-10-05",
        backtest_end_date="2024-03-31",
        initial_capital=1_000_000.0,
        quantlab_db_path=db_path,
    )
    assert bt["metrics"]["total_trades"] > 0

    from database.repositories.model_repo import delete_model_definition
    from engines.backtest_engine import list_backtest_runs
    lb = list_backtest_runs(db_path=db_path, order_by="cagr")
    assert len(lb) == 1
    assert lb[0]["cagr_pct"] is not None
    assert "Rank:combo_rank" in lb[0]["combination"]
    assert "Regime:combo_reg" in lb[0]["combination"]

    # Deleting Model C (Regime) must also cascade-delete the combo backtest
    delete_model_definition(res_c["model_id"], db_path=db_path)
    assert list_backtest_runs(db_path=db_path, order_by="cagr") == []

    # Verify legible state labels & editing + probability-based Model C + prob_gate Model B
    from ml.trainer import get_run_state_labels, update_run_state_labels
    clf_labels = get_run_state_labels(res_a["run_id"], db_path=db_path)
    assert 0 in clf_labels and 1 in clf_labels
    update_run_state_labels(res_a["run_id"], {0: "Bearish", 1: "Strong Bull"}, db_path=db_path)
    assert get_run_state_labels(res_a["run_id"], db_path=db_path)[1] == "Strong Bull"

    strat_prob_id = create_strategy_definition(
        strategy_name="combo_prob_gate_and_reg",
        selection_method="top_n",
        top_n=3,
        holding_days=5,
        max_allocation_pct=0.33,
        combo_config={
            "ranking_run_id": res_b["run_id"],
            "combo_mode": "prob_gate",
            "min_confirm_score": 0.10,
            "regime_run_id": res_a["run_id"],
            "regime_scope": "market_mode",
            "regime_action": "skip_entries",
            "regime_prob_range": [0.0, 1.0],
        },
        db_path=db_path,
    )
    bt_prob = run_backtest(
        run_id=res_b["run_id"],
        strategy_id=strat_prob_id,
        backtest_start_date="2023-10-05",
        backtest_end_date="2024-03-31",
        initial_capital=1_000_000.0,
        quantlab_db_path=db_path,
    )
    assert bt_prob["regime_score_summary"]["pct_allowed"] == 100.0
    assert bt_prob["metrics"]["total_trades"] > 0



