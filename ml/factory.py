"""Unified ML model factory for all supported quantitative objectives."""

from typing import Any, Callable, Dict, List
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _build_logistic_regression(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=float(params.get("C", 1.0)),
            max_iter=int(params.get("max_iter", 500)),
            random_state=seed,
        )),
    ])


def _build_ridge(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=float(params.get("alpha", 1.0)), random_state=seed)),
    ])


def _build_rf_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else 8,
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_et_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", ExtraTreesClassifier(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else 8,
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_gb_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", GradientBoostingClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 4)),
            random_state=seed,
        )),
    ])


def _build_xgb_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    from xgboost import XGBClassifier
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", XGBClassifier(
            n_estimators=int(params.get("n_estimators", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 5)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_lgbm_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    from lightgbm import LGBMClassifier
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", LGBMClassifier(
            n_estimators=int(params.get("n_estimators", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 6)),
            num_leaves=int(params.get("num_leaves", 31)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            verbose=-1,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_catboost_classifier(params: Dict[str, Any], seed: int) -> Pipeline:
    from catboost import CatBoostClassifier
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", CatBoostClassifier(
            iterations=int(params.get("iterations", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            depth=int(params.get("depth", 6)),
            verbose=0,
            random_seed=seed,
        )),
    ])


def _build_rf_regressor(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else 8,
            min_samples_leaf=int(params.get("min_samples_leaf", 10)),
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_gb_regressor(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 4)),
            random_state=seed,
        )),
    ])


def _build_xgb_regressor(params: Dict[str, Any], seed: int) -> Pipeline:
    from xgboost import XGBRegressor
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", XGBRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 5)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_lgbm_regressor(params: Dict[str, Any], seed: int) -> Pipeline:
    from lightgbm import LGBMRegressor
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 6)),
            num_leaves=int(params.get("num_leaves", 31)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            verbose=-1,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_catboost_regressor(params: Dict[str, Any], seed: int) -> Pipeline:
    from catboost import CatBoostRegressor
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", CatBoostRegressor(
            iterations=int(params.get("iterations", 150)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            depth=int(params.get("depth", 6)),
            verbose=0,
            random_seed=seed,
        )),
    ])


def _build_kmeans(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", KMeans(
            n_clusters=int(params.get("n_clusters", 4)),
            n_init=10,
            random_state=seed,
        )),
    ])


def _build_gmm(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", GaussianMixture(
            n_components=int(params.get("n_components", params.get("n_clusters", 3))),
            covariance_type=str(params.get("covariance_type", "diag")),
            random_state=seed,
        )),
    ])


def _build_isolation_forest(params: Dict[str, Any], seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=int(params.get("n_estimators", 150)),
            contamination=float(params.get("contamination", 0.05)),
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _build_gaussian_hmm(params: Dict[str, Any], seed: int) -> Pipeline:
    from hmmlearn.hmm import GaussianHMM
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", GaussianHMM(
            n_components=int(params.get("n_components", 3)),
            covariance_type="diag",
            n_iter=int(params.get("n_iter", 100)),
            random_state=seed,
        )),
    ])


ALGORITHM_REGISTRY: Dict[str, Dict[str, Dict[str, Any]]] = {
    "classification": {
        "logistic_regression": {"builder": _build_logistic_regression, "defaults": {"C": 1.0, "max_iter": 500}},
        "random_forest": {"builder": _build_rf_classifier, "defaults": {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10}},
        "extra_trees": {"builder": _build_et_classifier, "defaults": {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10}},
        "gradient_boosting": {"builder": _build_gb_classifier, "defaults": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4}},
        "xgboost": {"builder": _build_xgb_classifier, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8}},
        "lightgbm": {"builder": _build_lgbm_classifier, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 6, "num_leaves": 31}},
        "catboost": {"builder": _build_catboost_classifier, "defaults": {"iterations": 150, "learning_rate": 0.05, "depth": 6}},
    },
    "regression": {
        "ridge": {"builder": _build_ridge, "defaults": {"alpha": 1.0}},
        "random_forest": {"builder": _build_rf_regressor, "defaults": {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10}},
        "gradient_boosting": {"builder": _build_gb_regressor, "defaults": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4}},
        "xgboost": {"builder": _build_xgb_regressor, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8}},
        "lightgbm": {"builder": _build_lgbm_regressor, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 6, "num_leaves": 31}},
        "catboost": {"builder": _build_catboost_regressor, "defaults": {"iterations": 150, "learning_rate": 0.05, "depth": 6}},
    },
    "ranking": {
        "lightgbm": {"builder": _build_lgbm_regressor, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 6, "num_leaves": 31}},
        "xgboost": {"builder": _build_xgb_regressor, "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 5}},
        "ridge": {"builder": _build_ridge, "defaults": {"alpha": 1.0}},
        "random_forest": {"builder": _build_rf_regressor, "defaults": {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10}},
    },
    "clustering": {
        "kmeans": {"builder": _build_kmeans, "defaults": {"n_clusters": 4}},
        "gaussian_mixture": {"builder": _build_gmm, "defaults": {"n_components": 4, "covariance_type": "diag"}},
    },
    "anomaly_detection": {
        "isolation_forest": {"builder": _build_isolation_forest, "defaults": {"n_estimators": 150, "contamination": 0.05}},
    },
    "regime_detection": {
        "gaussian_hmm": {"builder": _build_gaussian_hmm, "defaults": {"n_components": 3, "n_iter": 100}},
        "gaussian_mixture": {"builder": _build_gmm, "defaults": {"n_components": 3, "covariance_type": "diag"}},
    },
}


def list_objectives() -> List[str]:
    """Return all supported ML objectives."""
    return list(ALGORITHM_REGISTRY.keys())


def list_algorithms(objective: str) -> List[str]:
    """Return supported algorithm names for an objective."""
    if objective not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unsupported objective: {objective}")
    return list(ALGORITHM_REGISTRY[objective].keys())


def get_default_hyperparameters(objective: str, algorithm: str) -> Dict[str, Any]:
    """Return default hyperparameters for (objective, algorithm)."""
    if objective not in ALGORITHM_REGISTRY or algorithm not in ALGORITHM_REGISTRY[objective]:
        raise ValueError(f"Unsupported combination: {objective} / {algorithm}")
    return dict(ALGORITHM_REGISTRY[objective][algorithm]["defaults"])


def build_estimator(
    objective: str,
    algorithm: str,
    hyperparameters: Dict[str, Any] | None = None,
    random_seed: int = 42,
) -> Pipeline:
    """Instantiate an sklearn Pipeline for the requested objective and algorithm."""
    if objective not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unsupported objective: {objective}")
    if algorithm not in ALGORITHM_REGISTRY[objective]:
        raise ValueError(f"Unsupported algorithm '{algorithm}' for objective '{objective}'")
    defaults = get_default_hyperparameters(objective, algorithm)
    merged = {**defaults, **(hyperparameters or {})}
    builder: Callable[[Dict[str, Any], int], Pipeline] = ALGORITHM_REGISTRY[objective][algorithm]["builder"]
    return builder(merged, random_seed)
