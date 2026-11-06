# STATUS (оновлено після етапу «Student + Z-Score + SRM»)

## Етап 2a (новий)
- `stat_metrics.student_ttest` (класичний, pooled, df=n_a+n_b−2) — тема №10; у `analysis.py` додано student_p_value/t/CI. Welch лишається основним як робастніший при нерівних дисперсіях.
- `data_preprocessing.make_zscore_sensitivity_sample`: |z|>ZSCORE_THRESHOLD (3.0), середнє/std на пулі A+B, зведення по групах; RAW не змінюється.
- `run_full_analysis`: 3 сценарії RAW / IQR_sensitivity / ZScore_sensitivity (9 рядків). Streamlit radio оновлено.
- `stat_metrics.srm_test` (χ² GOF, очікування у config: SRM_EXPECTED_RATIO, SRM_ALPHA=0.001) → results/srm_check.csv; лише діагностика.
- Тести: +6 (`tests/test_zscore_srm_student.py`); 25/25 через міні-шим (pytest відсутній, мережі немає) — запустіть `pytest -q` у PyCharm.
- main.py перевірено лише на СИНТЕТИЧНИХ даних; реального cookie_cats.csv немає.

## Далі (етап 2b)
Симуляції викиду 49 854 (сценарії A,B,C,[D],E) з парною MC-похибкою Welch−Bootstrap, окремий CSV і режим `--outlier-sim`; перевірити, що 49 854 є в реальних даних і в якій групі.

---
(нижче — стан після попереднього етапу)

## Готово
- `src/bootstrap.py`: `bootstrap_mean_test` — studentized null-centered Bootstrap-тест різниці середніх (двосторонній, p=(k+1)/(B+1), seed/rng, пакети, нульова дисперсія).
- `src/simulations.py`: `compare_welch_bootstrap` — Welch і Bootstrap на ТИХ САМИХ вибірках; A/A (FPR) і Power (+1,+3,+5,+10); зберігає MC SE, seed, alpha, n, n_boot. Класичні симуляції беруть значення з `config.py`.
- `src/analysis.py`: `bootstrap_p_value`, `p_adjusted_bootstrap`, `significant_bootstrap_after_bonferroni`, `ci_level` (звичайні 95 % ІД).
- `main.py`: виводить bootstrap_p_value; `--simulations` пише `welch_vs_bootstrap_simulation.csv`.
- `config.py`: N_SIMULATIONS=10_000, N_SIMULATIONS_BOOT=2_000, N_BOOT_SIM=500, POWER_ROUND_EFFECTS.
- Тести: `tests/test_bootstrap_test.py` (+1 у `test_analysis.py`).

## Перевірка
- 19/19 тестів пройшли через власний запускач (pytest у середовищі відсутній, мережі немає) — на вашій машині запустіть `pytest -q`.
- `main.py` і шлях `--simulations` виконані на СИНТЕТИЧНИХ даних (30 000 рядків, Pareto-хвіст) — не на реальному cookie_cats.csv.
- Benchmark: Bootstrap-тест n=3000, B=500 ≈ 35 мс; ітерація порівняння ≈ 30 мс. Очікувано: повне порівняння (5 сценаріїв × 2000) ≈ 5 хв; A/A 10 000 ≈ 10 с; Power 10 000 ≈ 1 хв.

## Обмеження
- Реального CSV немає: числа на реальних 90 189 гравцях ще не отримано.
- Повний запуск `--simulations` (10 000 / 2 000 ітерацій) не виконувався, лише короткі (100–400 ітерацій).
- Bootstrap-тест лише для sum_gamerounds; retention — Z-test + Bootstrap CI.
- Streamlit не оновлено (не показує bootstrap_p_value).
- Z-Score, SRM, сценарій примусового викиду, North Star/воронка, записка — наступні етапи.

## Наступний крок
Запустити `python main.py --simulations` на реальному `data/cookie_cats.csv`, перевірити FPR ≈ 0.05 для обох методів; далі Z-Score sensitivity + сценарій викиду.
