"""Невеликий інтерактивний інтерфейс для демонстрації курсового проєкту."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config import ALPHA, N_BOOT, SEED, SRM_ALPHA, SRM_EXPECTED_RATIO
from src.analysis import run_full_analysis
from src.data_preprocessing import describe_by_group, validate_dataset
from src.stat_metrics import srm_test

st.set_page_config(page_title="Cookie Cats A/B Test", page_icon="🍪", layout="wide")
st.title("Cookie Cats — аналіз A/B-тесту")
st.caption("Порівняння gate_30 (A) та gate_40 (B) за ігровою активністю й утриманням.")

uploaded_file = st.file_uploader("Завантажте cookie_cats.csv", type=["csv"])
if uploaded_file is None:
    st.info("Завантажте CSV із п'ятьма колонками: userid, version, sum_gamerounds, retention_1, retention_7.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
    df, report = validate_dataset(raw_df)
except Exception as exc:
    st.error(f"Не вдалося перевірити файл: {exc}")
    st.stop()

st.success(f"Дані пройшли перевірку: {report.rows:,} рядків, {report.unique_users:,} унікальних гравців.")
st.subheader("Розподіл гравців")
col1, col2 = st.columns(2)
for col, version in zip((col1, col2), ("gate_30", "gate_40")):
    col.metric(version, f"{report.versions.get(version, 0):,}")

srm = srm_test(report.versions["gate_30"], report.versions["gate_40"], SRM_EXPECTED_RATIO, SRM_ALPHA)
srm_text = (f"SRM χ²-тест (очікуване співвідношення {SRM_EXPECTED_RATIO}): χ²={srm['chi2_statistic']:.3f}, "
            f"p={srm['p_value']:.4g}; очікувано {srm['expected_a']:.0f} / {srm['expected_b']:.0f}. "
            "Це діагностика: вона залежить від підтвердженого дизайном співвідношення груп.")
(st.warning if srm["srm_detected"] else st.info)(("⚠ Виявлено SRM. " if srm["srm_detected"] else "SRM не виявлено. ") + srm_text)

st.subheader("Описова статистика")
st.dataframe(describe_by_group(df), use_container_width=True)

with st.spinner("Обчислюємо статистичні критерії та Bootstrap довірчі інтервали..."):
    results, iqr_summary = run_full_analysis(df, n_boot=N_BOOT, alpha=ALPHA, seed=SEED)

st.subheader("Результати A/B-аналізу")
st.caption("Основний висновок робиться за RAW-даними. IQR і Z-Score — лише перевірка чутливості.")
scenario = st.radio("Виберіть сценарій", ["RAW", "IQR_sensitivity", "ZScore_sensitivity"], horizontal=True)
view = results.loc[results["scenario"] == scenario].copy()
display = view[[
    "metric", "value_a", "value_b", "difference_b_minus_a", "effect_size",
    "primary_test", "p_value", "student_p_value", "bootstrap_p_value", "levene_p_value",
    "p_adjusted", "bootstrap_ci_low", "bootstrap_ci_high",
    "significant_after_bonferroni",
]]
st.dataframe(display, use_container_width=True)

st.subheader("Як читати таблицю")
st.markdown(
    "- **difference B − A**: додатне значення означає вищий показник у gate_40.\n"
    "- **p_adjusted**: p-value після корекції Бонферроні для трьох основних метрик.\n"
    "- **Bootstrap CI**: інтервал невизначеності для різниці між групами.\n"
    "- **significant_after_bonferroni**: чи пройшов результат скоригований поріг значущості."
)
st.metric("Поріг після Bonferroni", f"{ALPHA / 3:.4f}")
if scenario == "IQR_sensitivity":
    st.write(
        f"У sensitivity-вибірці IQR виключено {iqr_summary['removed_rows']:,} гравців "
        f"({iqr_summary['removed_percent']:.2f}%). Це не означає, що ці гравці є помилковими даними."
    )
elif scenario == "ZScore_sensitivity":
    st.write(
        f"У sensitivity-вибірці Z-Score (|z| > {iqr_summary['z_zscore_threshold']:g}) виключено "
        f"{iqr_summary['z_removed_rows']:,} гравців ({iqr_summary['z_removed_percent']:.2f}%): "
        f"gate_30 — {iqr_summary['z_removed_gate_30']:,}, gate_40 — {iqr_summary['z_removed_gate_40']:,}. "
        "Це не означає, що ці гравці є помилковими даними."
    )
else:
    st.write("RAW: жодних записів не виключено.")
if scenario != "RAW":
    st.warning(
        "Фільтрація за sum_gamerounds змінює склад когорти. Тому зміни retention у sensitivity-сценаріях "
        "не можна трактувати як оцінку retention для початкової повної сукупності."
    )
raw_rounds = results[(results["scenario"] == "RAW") & (results["metric"] == "sum_gamerounds")].iloc[0]
if raw_rounds["equal_variance_rejected"]:
    st.caption(f"Тест Левена (RAW): p={raw_rounds['levene_p_value']:.4g} — дисперсії різні, "
               "тому надійнішим є Welch, а не Student.")
else:
    st.caption(f"Тест Левена (RAW): p={raw_rounds['levene_p_value']:.4g} — різниці дисперсій не виявлено.")
