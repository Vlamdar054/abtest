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
SRM_EXPECTED_RATIO = (0.5, 0.5)
SRM_ALPHA = 0.001

# Симуляційні параметри є сценаріями для навчального аналізу, не бізнес-прогнозом.
N_SIMULATIONS_TYPE1 = 2_000
N_SIMULATIONS_POWER = 1_000
POWER_RELATIVE_EFFECTS = (0.01, 0.03, 0.05)
POWER_SAMPLE_SIZES = (250, 500, 1_000, 2_500, 5_000, 10_000)
N_SIMULATIONS_METHOD_COMPARISON = 300
N_BOOT_METHOD_COMPARISON = 200
METHOD_SAMPLE_SIZES = (100, 500, 1_000)
METHOD_EFFECT_ROUNDS = (0.0, 1.0)
