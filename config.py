"""Налаштування проєкту Cookie Cats A/B Test."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
RESULTS_DIR = BASE_DIR / "results"

DATA_PATH = DATA_DIR / "cookie_cats.csv"
DB_PATH = DATABASE_DIR / "cookie_cats.db"

GROUP_A = "gate_30"
GROUP_B = "gate_40"
GROUP_ORDER = (GROUP_A, GROUP_B)

ALPHA = 0.05
ZSCORE_THRESHOLD = 3.0          # |z| > поріг => викид (sensitivity-аналіз)
# Очікуване співвідношення груп для SRM (gate_30 : gate_40).
# Припущення 50/50 слід підтвердити за дизайном експерименту.
SRM_EXPECTED_RATIO = (0.5, 0.5)
SRM_ALPHA = 0.001               # типовий суворий поріг для SRM-діагностики
N_BOOT = 2_000
BOOTSTRAP_BATCH_SIZE = 25
SEED = 42

# Симуляції не запускаються під час базового запуску main.py.
N_SIMULATIONS = 10_000          # швидкі класичні симуляції (Welch / Z-test)
SIMULATION_SAMPLE_SIZE = 3_000
# Порівняння Welch vs Bootstrap: кожна ітерація містить повний Bootstrap-тест,
# тому ітерацій менше (MC SE для alpha=0.05 при 2000 ітерацій ≈ 0.005).
N_SIMULATIONS_BOOT = 2_000
N_BOOT_SIM = 500                # ресемплів Bootstrap-тесту всередині однієї симуляції
POWER_ROUND_EFFECTS = (1, 3, 5, 10)   # сценарні припущення, не бізнес-цілі
# Дослідження викиду (режим --outlier-sim)
OUTLIER_VALUE = 49_854
N_SIMULATIONS_OUTLIER = 2_000

EXPECTED_COLUMNS = (
    "userid",
    "version",
    "sum_gamerounds",
    "retention_1",
    "retention_7",
)

for directory in (DATA_DIR, DATABASE_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
