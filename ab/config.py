"""Єдине джерело базових параметрів нового пакета аналізу."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_DATA_PATH = DATA_DIR / "cookie_cats.csv"

EXPECTED_COLUMNS = (
    "userid",
    "version",
    "sum_gamerounds",
    "retention_1",
    "retention_7",
)
GROUP_A = "gate_30"
GROUP_B = "gate_40"
GROUP_ORDER = (GROUP_A, GROUP_B)

ALPHA = 0.05
CONFIDENCE_LEVEL = 1 - ALPHA
SEED = 42
N_BOOT = 10_000
N_PRIMARY_METRICS = 3
BOOTSTRAP_BATCH_SIZE = 25
ZSCORE_THRESHOLD = 3.0
