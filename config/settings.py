"""Central configuration settings for BullRadar Quant Model Lab."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"
MODEL_CONFIGS_DIR = MODELS_DIR / "configurations"
MODEL_METADATA_DIR = MODELS_DIR / "metadata"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

# Read-only copy of BullRadar market data
MARKET_DB_PATH = DATA_DIR / "market_data.db"

# Read-write Quant Lab database for ML, validation, backtesting, and registry
QUANTLAB_DB_PATH = DATA_DIR / "bullradar_quantlab.db"

# Defaults for initial experiment & data quality
DEFAULT_MIN_HISTORY_DAYS = 500
DEFAULT_WARMUP_DAYS = 250
DEFAULT_SPIKE_THRESHOLD_PCT = 0.40  # 40% single-day jump flags corporate-action window
DEFAULT_SPIKE_EXCLUSION_WINDOW = 5  # +/- 5 trading days around spike
DEFAULT_INITIAL_CAPITAL = 1_000_000.0  # INR 10,00,000
DEFAULT_BENCHMARK_SYMBOL = "NIFTY50_EW"
DEFAULT_RANDOM_SEED = 42

MODEL_LIFECYCLE_STATUSES = [
    "Draft",
    "Trained",
    "Validation Pending",
    "Validation Passed",
    "Backtested",
    "Paper Trading",
    "Active",
    "Rejected",
    "Archived",
]

MODEL_ROLES = [
    "Primary",
    "Confirmatory",
    "Regime",
]
