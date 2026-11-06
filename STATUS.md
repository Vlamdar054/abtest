# STATUS (після етапу 2b — код готовий, реальний CSV не запускався)

## Готово
- Дані: `load_csv`/`validate_dataset`, SQLite (`database/`), IQR і Z-Score (|z|>3, пул A+B) sensitivity; RAW — основний.
- Тести середніх: Student (pooled), Welch (основний), studentized null-centered Bootstrap-тест (p=(k+1)/(B+1)), Bootstrap CI; Levene (median) як діагностика рівності дисперсій. Retention: Z-test, χ², Bootstrap CI. Bonferroni на 3 метрики.
- `run_full_analysis`: сценарії RAW / IQR_sensitivity / ZScore_sensitivity (9 рядків; колонки student_*, bootstrap_p_value, levene_p_value).
- SRM: `srm_test` (config: SRM_EXPECTED_RATIO=50/50 — потребує підтвердження дизайном, SRM_ALPHA=0.001); лише діагностика → `results/srm_check.csv`, показується в Streamlit.
- Симуляції Welch vs Bootstrap (`--simulations`): A/A і Power на однакових вибірках, MC SE.
- Дослідження викиду 49 854 (`python main.py --outlier-sim [--iterations N]`, `src/outlier_simulations.py`): сценарії A, B, C, D, E (ефекти +1/+3/+5/+10 для структур B та C; викид не зсувається); перевірка наявності/групи викиду; парна MC-похибка (d=reject_welch−reject_boot); CSV `results/outlier_sim_{A,B,C,D,E}.csv`. Сценарій D позначено «NOT nominal FPR». Групи завжди n=3000 (з викидом: 2999 звичайних + 1).
- Streamlit: Student/Bootstrap/Levene p, SRM, окреме відображення вилучень для IQR і Z-Score.

## Перевірка
- 32/32 тести (через міні-шим; pytest у середовищі Claude відсутній — запускайте `pytest -q`).
- main.py та `--outlier-sim` виконано лише на СИНТЕТИЧНИХ даних. Benchmark: ≈28 мс/ітерацію; повний `--outlier-sim` (12 сценаріїв × 2000) ≈ 12 хв.

## Обмеження
- Немає результатів на реальному cookie_cats.csv: SRM, кількість вилучень Z-Score, наявність/група 49 854, FPR/Power — невідомі.
- Потужність симуляцій — для n=3000/групу, не для реальних ~45 000.
- Ефекти — сценарні припущення. Bootstrap-тест лише для sum_gamerounds.
- Не зроблено: North Star/воронка (п. 1.3), пояснювальна записка, README-інструкція користувача.

## Наступний крок
Запустити на реальному CSV: `python main.py`, потім `python main.py --outlier-sim`; передати results/*.csv для інтерпретації та розділів 2.3 / 3.2.
