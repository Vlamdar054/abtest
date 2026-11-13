"""Переглядач відтворюваних результатів CLI-аналізу Cookie Cats."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
import streamlit as st

from ab.config import DEFAULT_DATA_PATH, RESULTS_DIR

st.set_page_config(page_title="Cookie Cats — A/B аналіз", page_icon="🍪", layout="wide")


def _read_json(name: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Не вдалося прочитати {path.name}: {exc}")
        return None


def _format_difference(row: dict[str, Any]) -> str:
    difference = float(row["difference_b_minus_a"])
    if row["unit"] == "proportion":
        return f"{difference * 100:+.2f} п. п."
    return f"{difference:+.2f} раунду"


def _effect_label(row: dict[str, Any]) -> str:
    effect_sizes = row.get("effect_sizes", {})
    value = effect_sizes.get("cohen_d", effect_sizes.get("cohen_h"))
    name = "Cohen's d" if "cohen_d" in effect_sizes else "Cohen's h"
    if value is None:
        return "не визначено (нульова дисперсія)"
    magnitude = abs(float(value))
    if magnitude < 0.2:
        label = "дуже малий"
    elif magnitude < 0.5:
        label = "малий"
    elif magnitude < 0.8:
        label = "середній"
    else:
        label = "великий"
    return f"{label} ({name} = {float(value):.3f})"


def _metric_table(metrics: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for row in metrics:
        multiplier = 100 if row["unit"] == "proportion" else 1
        unit = "п. п." if multiplier == 100 else "раундів"
        rows.append({
            "Метрика": row["metric"],
            "Метод": row["primary_method"],
            "gate_30": row["value_a"],
            "gate_40": row["value_b"],
            "Різниця B − A": _format_difference(row),
            "p-value": row["p_value"],
            "p після Bonferroni": row["p_adjusted_bonferroni"],
            "95% Bootstrap CI": (
                f"[{row['bootstrap_ci_95']['ci_low'] * multiplier:.3f}; "
                f"{row['bootstrap_ci_95']['ci_high'] * multiplier:.3f}] {unit}"
            ),
            "Ефект": _effect_label(row),
            "Значущість": "так" if row["significant_after_bonferroni"] else "ні",
        })
    return pd.DataFrame(rows)


def _show_plot(name: str, caption: str) -> None:
    path = RESULTS_DIR / name
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Графік {name} ще не створений. Запустіть аналіз із VS Code Terminal.")


data_check = _read_json("data_check.json")
metrics_record = _read_json("metrics.json")
analysis = _read_json("analysis.json")
sensitivity = _read_json("sensitivity.json")

st.title("Cookie Cats — результати A/B-тесту")
st.caption("Контрольна група gate_30 · тестова група gate_40 · напрямок різниці: gate_40 − gate_30")
st.sidebar.header("Розділи")
page = st.sidebar.radio(
    "Перегляд",
    ("Огляд", "Статистичний аналіз", "Чутливість p99.9", "Симуляції", "Якість даних"),
    label_visibility="collapsed",
)
st.sidebar.markdown("**Повний повторний запуск**")
st.sidebar.code("python main.py --simulations", language="powershell")
st.sidebar.caption("Інтерфейс читає збережені результати й не перераховує тести при навігації.")

if analysis is None or metrics_record is None or data_check is None:
    st.error("Немає повного набору результатів. У VS Code Terminal виконайте команду з бічної панелі.")
    st.stop()

input_sha = analysis.get("input", {}).get("sha256")
if DEFAULT_DATA_PATH.is_file() and input_sha:
    current_sha = hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest()
    if current_sha != input_sha:
        st.warning("CSV змінився після останнього аналізу. Перезапустіть CLI перед використанням цих результатів.")

data = data_check["data"]
st.caption(
    f"Останній розрахунок: {analysis.get('generated_at_utc', 'невідомо')} · "
    f"CSV SHA-256: {str(input_sha)[:16]}…"
)

if page == "Огляд":
    st.subheader("Набір даних")
    col1, col2, col3 = st.columns(3)
    col1.metric("Гравців", f"{data['row_count']:,}")
    col2.metric("gate_30", f"{data['group_counts'].get('gate_30', 0):,}")
    col3.metric("gate_40", f"{data['group_counts'].get('gate_40', 0):,}")

    srm = analysis["diagnostics"]["sample_ratio_mismatch"]
    observed_ratio = srm["n_b"] / srm["n_a"] if srm["n_a"] else float("inf")
    srm_text = (
        f"За припущення очікуваного співвідношення {srm['expected_ratio'][0]:.0%}/"
        f"{srm['expected_ratio'][1]:.0%}, χ² = {srm['chi2_statistic']:.3f}, "
        f"p = {srm['p_value']:.4g} за порога α = {srm['alpha']:.3g}. "
        f"Фактичне gate_40/gate_30 = {observed_ratio:.4f}. CSV не містить специфікації "
        "рандомізації, тому припущення 50/50 потрібно підтвердити документацією експерименту."
    )
    (st.warning if srm["srm_detected"] else st.info)(
        ("Виявлено невідповідність SRM. " if srm["srm_detected"] else "SRM не виявлено за заданим порогом. ")
        + srm_text
    )

    st.subheader("Ключові результати RAW")
    st.dataframe(_metric_table(analysis["metrics"]), use_container_width=True, hide_index=True)
    st.caption(
        "Статистична значущість не дорівнює практичній користі. Практичний висновок потребує "
        "заздалегідь визначеного мінімально корисного ефекту (MDE)."
    )
    chart1, chart2 = st.columns(2)
    with chart1:
        _show_plot("ab_rounds_histogram.png", "Кількість раундів; показано до P99, дані не відфільтровані")
    with chart2:
        _show_plot("ab_retention_by_group.png", "Retention за експериментальними групами")
    _show_plot("ab_bootstrap_confidence_intervals.png", "Bootstrap CI різниць між групами")

elif page == "Статистичний аналіз":
    st.subheader("Тести, оцінки та інтервали")
    st.write(
        f"Основна сім'я містить {analysis['parameters']['bonferroni_family_size']} метрики. "
        f"Поріг після Bonferroni: α = {analysis['parameters']['bonferroni_alpha']:.5f}. "
        "RAW є основним аналізом; для раундів основний тест — Welch, для бінарного retention — pooled Z-тест."
    )
    st.dataframe(_metric_table(analysis["metrics"]), use_container_width=True, hide_index=True)
    for row in analysis["metrics"]:
        status = (
            "різниця статистично значуща після Bonferroni"
            if row["significant_after_bonferroni"]
            else "статистично значущої різниці після Bonferroni не виявлено"
        )
        st.markdown(
            f"**{row['metric']}**: gate_40 − gate_30 = {_format_difference(row)}; {status}; "
            f"розмір ефекту — {_effect_label(row)}."
        )
        if row["metric"] == "sum_gamerounds":
            student = row["student_t_test_secondary"]
            boot = row["bootstrap_test"]
            st.caption(
                f"Додатково: Student p = {student['p_value']:.5g}; "
                f"null-centered Bootstrap p = {boot['p_value']:.5g}; "
                f"Hedges' g = {row['effect_sizes']['hedges_g']:.4f}."
            )
    _show_plot("ab_bootstrap_confidence_intervals.png", "Bootstrap 95% CI; retention подано у відсоткових пунктах")

elif page == "Чутливість p99.9":
    if sensitivity is None:
        st.warning("Sensitivity-результат відсутній. Запустіть повний CLI-аналіз.")
    else:
        threshold = sensitivity["threshold"]
        st.subheader("Окремий sensitivity-сценарій")
        st.write(
            f"Pooled p99.9 = {threshold['cutoff']:.3f} раунду. Понад межу потрапив "
            f"{threshold['rows_excluded']:,} гравець із {threshold['rows_before']:,} "
            f"({threshold['excluded_percent']:.4f}%). RAW-набір не змінювався."
        )
        st.write(f"Вилучені рядки за групами: {threshold['excluded_by_group']}.")
        comparison_rows = []
        raw_by_metric = {row["metric"]: row for row in sensitivity["raw_metrics"]}
        clean_by_metric = {row["metric"]: row for row in sensitivity["sensitivity_metrics"]}
        for metric_name, raw_row in raw_by_metric.items():
            clean_row = clean_by_metric[metric_name]
            comparison_rows.append({
                "Метрика": metric_name,
                "RAW Δ B − A": _format_difference(raw_row),
                "p_adj RAW": raw_row["p_adjusted_bonferroni"],
                "p99.9 Δ B − A": _format_difference(clean_row),
                "p_adj p99.9": clean_row["p_adjusted_bonferroni"],
            })
        st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)
        st.warning(sensitivity["retention_caveat"])
        _show_plot("ab_sensitivity_p999.png", "Порівняння RAW і вибірки нижче p99.9")

elif page == "Симуляції":
    type1 = _read_json("type1_error.json")
    power = _read_json("power.json")
    comparison = _read_json("method_comparison.json")
    sim_config = _read_json("simulation_config.json")
    if not all((type1, power, comparison, sim_config)):
        st.info("Симуляції ще не збережені. Запустіть python -m ab.run --simulations.")
    else:
        st.subheader("Перевірка помилки I роду")
        st.caption(type1["method"] + f" · {type1['iterations']:,} перестановок · seed {type1['seed']}")
        st.dataframe(pd.DataFrame(type1["metrics"]), use_container_width=True, hide_index=True)
        st.write(
            f"FWER без поправки: {type1['familywise_error_rate_raw']:.4f} "
            f"(MC SE {type1['mc_se_fwer_raw']:.4f}); з Bonferroni: "
            f"{type1['familywise_error_rate_bonferroni']:.4f} "
            f"(MC SE {type1['mc_se_fwer_bonferroni']:.4f})."
        )
        st.subheader("Потужність для різних розмірів вибірки")
        st.dataframe(pd.DataFrame(power["rows"]), use_container_width=True, hide_index=True)
        _show_plot("ab_power_curve.png", "Криві потужності для сценарних відносних ефектів 1%, 3% і 5%")
        st.subheader("Welch і Bootstrap за формою розподілу")
        st.dataframe(pd.DataFrame(comparison["rows"]), use_container_width=True, hide_index=True)
        _show_plot("ab_welch_bootstrap_comparison.png", "Частки відхилення на тих самих симульованих вибірках")
        st.caption(f"Час симуляцій: {sim_config['runtime_seconds']:.2f} с. Сценарії не є бізнес-прогнозом.")

elif page == "Якість даних":
    st.subheader("Перевірки структури та якості")
    st.write(f"Файл: {data_check['input_file']['path']}")
    st.write(f"SHA-256: {data_check['input_file']['sha256']}")
    st.dataframe(
        pd.DataFrame([{"Перевірка": key, "Пройшла": value} for key, value in data["checks"].items()]),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Описові показники за групами")
    st.dataframe(pd.DataFrame(data["descriptive_by_group"]).T, use_container_width=True)
    st.subheader("Спільні значення retention D1 і D7")
    st.caption(
        "Це дві окремі бінарні ознаки. Їх не можна трактувати як послідовні кроки воронки "
        "без журналу подій і визначення когорт."
    )
    joint_counts = data.get("retention_joint_counts", {})
    if joint_counts:
        st.dataframe(
            pd.DataFrame(
                [{"Комбінація D1/D7": key, "Кількість гравців": count}
                 for key, count in joint_counts.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )
    st.subheader("Хвіст розподілу раундів")
    st.json(data["outlier_diagnostics"])
    st.caption(data["cleaning_policy"])

st.divider()
st.download_button(
    "Завантажити RAW результати (JSON)",
    data=json.dumps(analysis, ensure_ascii=False, indent=2),
    file_name="cookie_cats_analysis.json",
    mime="application/json",
)
