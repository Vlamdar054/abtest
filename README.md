# Cookie Cats — A/B-аналіз

Порівнюються `gate_40 − gate_30` за кількістю раундів і двома метриками retention.

## Підготовка

1. Встановіть Python 3.12.
2. Встановіть залежності: `python -m pip install numpy pandas scipy matplotlib streamlit pytest`.
3. Завантажте початковий CSV Cookie Cats із Kaggle та покладіть його без змін у `data/cookie_cats.csv`.

## Запуск

- Основний розрахунок і короткий звіт: `python core.py`.
- Після нього введіть `Запусти симуляції`, щоб виконати симуляції.
- Інтерфейс відповідей: `streamlit run app.py`.
- Перевірки: `pytest -q`.

Файли результатів: `results/analysis.json`; графіки: `graphs/`.
Інтерфейс лише відображає збережені відповіді й не перераховує статистику.
