"""Статистичні критерії та розміри ефекту для A/B-порівняння."""
from __future__ import annotations

import numpy as np
from scipy import stats


def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Двосторонній Welch t-test для незалежних вибірок; різниця B − A."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Welch t-test потребує дві вибірки розміру не менше 2.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("У вибірках є NaN або нескінченні значення.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")

    n_a, n_b = len(x), len(y)
    mean_a, mean_b = float(x.mean()), float(y.mean())
    var_a, var_b = float(x.var(ddof=1)), float(y.var(ddof=1))
    difference = mean_b - mean_a

    se_squared = var_a / n_a + var_b / n_b
    if se_squared == 0:
        t_stat = 0.0 if difference == 0 else np.inf * np.sign(difference)
        p_value = 1.0 if difference == 0 else 0.0
        degrees_freedom = float("inf")
        ci_low = ci_high = difference
    else:
        standard_error = float(np.sqrt(se_squared))
        denominator = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
        degrees_freedom = float(se_squared ** 2 / denominator)
        t_stat = float(difference / standard_error)
        p_value = float(2 * stats.t.sf(abs(t_stat), df=degrees_freedom))
        critical_value = float(stats.t.ppf(1 - alpha / 2, df=degrees_freedom))
        ci_low = difference - critical_value * standard_error
        ci_high = difference + critical_value * standard_error

    pooled_variance = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    pooled_sd = float(np.sqrt(pooled_variance))
    cohen_d = difference / pooled_sd if pooled_sd > 0 else 0.0

    # Hedges' correction for small-sample bias; included as an additional effect size.
    correction = 1 - 3 / (4 * (n_a + n_b) - 9) if (n_a + n_b) > 2 else 1.0
    hedges_g = cohen_d * correction

    return {
        "n_a": int(n_a), "n_b": int(n_b),
        "mean_a": mean_a, "mean_b": mean_b,
        "std_a": float(np.sqrt(var_a)), "std_b": float(np.sqrt(var_b)),
        "difference": float(difference),
        "t_statistic": float(t_stat),
        "degrees_freedom": float(degrees_freedom),
        "p_value": float(p_value),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "cohen_d": float(cohen_d), "hedges_g": float(hedges_g),
    }


def two_proportion_ztest(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Двосторонній pooled Z-test для двох незалежних часток; різниця B − A."""
    x_raw = np.asarray(a)
    y_raw = np.asarray(b)
    if x_raw.ndim != 1 or y_raw.ndim != 1 or len(x_raw) == 0 or len(y_raw) == 0:
        raise ValueError("Z-test потребує дві непорожні вибірки.")
    if not np.isin(x_raw, [0, 1]).all() or not np.isin(y_raw, [0, 1]).all():
        raise ValueError("Для Z-test часток очікуються лише значення 0 та 1.")
    x = x_raw.astype(int)
    y = y_raw.astype(int)

    n_a, n_b = len(x), len(y)
    success_a, success_b = int(x.sum()), int(y.sum())
    p_a, p_b = success_a / n_a, success_b / n_b
    pooled_p = (success_a + success_b) / (n_a + n_b)
    se_null = np.sqrt(pooled_p * (1 - pooled_p) * (1 / n_a + 1 / n_b))
    difference = p_b - p_a

    if se_null == 0:
        z_stat = 0.0 if difference == 0 else float("inf")
        p_value = 1.0 if difference == 0 else 0.0
    else:
        z_stat = float(difference / se_null)
        p_value = float(2 * stats.norm.sf(abs(z_stat)))

    # Cohen's h — стандартизований розмір різниці двох пропорцій.
    bounded_a = min(max(p_a, 0.0), 1.0)
    bounded_b = min(max(p_b, 0.0), 1.0)
    cohen_h = float(2 * np.arcsin(np.sqrt(bounded_b)) - 2 * np.arcsin(np.sqrt(bounded_a)))

    return {
        "n_a": int(n_a), "n_b": int(n_b),
        "success_a": success_a, "success_b": success_b,
        "rate_a": float(p_a), "rate_b": float(p_b),
        "difference": float(difference),
        "z_statistic": float(z_stat),
        "p_value": float(p_value),
        "cohen_h": cohen_h,
    }


def chi_square_2x2(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Додаткова перевірка retention через χ² для таблиці 2×2 без Yates."""
    x = np.asarray(a, dtype=int)
    y = np.asarray(b, dtype=int)
    table = np.array([
        [int((x == 1).sum()), int((x == 0).sum())],
        [int((y == 1).sum()), int((y == 0).sum())],
    ])
    if (table.sum(axis=0) == 0).any():
        # Якщо в обох групах немає жодного успіху або невдачі,
        # таблиця вироджена і χ² не має інформативного розподілу.
        return {"chi2_statistic": 0.0, "degrees_freedom": 1.0, "p_value": 1.0}
    chi2, p_value, degrees_freedom, _ = stats.chi2_contingency(table, correction=False)
    return {
        "chi2_statistic": float(chi2),
        "degrees_freedom": float(degrees_freedom),
        "p_value": float(p_value),
    }


def bonferroni_adjust(p_values: list[float], alpha: float = 0.05) -> dict[str, list[float] | float]:
    """Коригує p-values методом Bonferroni для заданої сім'ї тестів."""
    if not p_values:
        raise ValueError("Список p-values не може бути порожнім.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    values = np.asarray(p_values, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Кожне p-value має бути числом у діапазоні [0, 1].")
    number_of_tests = len(values)
    adjusted = np.minimum(values * number_of_tests, 1.0)
    return {
        "adjusted_p_values": adjusted.tolist(),
        "alpha_adjusted": float(alpha / number_of_tests),
        "number_of_tests": number_of_tests,
    }


def student_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Класичний двосторонній t-критерій Стьюдента (рівні дисперсії); різниця B − A.

    Використовує об'єднану (pooled) дисперсію, df = n_a + n_b − 2.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Student t-test потребує дві вибірки розміру не менше 2.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("У вибірках є NaN або нескінченні значення.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")

    n_a, n_b = len(x), len(y)
    difference = float(y.mean() - x.mean())
    pooled_var = ((n_a - 1) * x.var(ddof=1) + (n_b - 1) * y.var(ddof=1)) / (n_a + n_b - 2)
    degrees_freedom = float(n_a + n_b - 2)
    standard_error = float(np.sqrt(pooled_var * (1 / n_a + 1 / n_b)))
    if standard_error == 0:
        t_stat = 0.0 if difference == 0 else float(np.inf * np.sign(difference))
        p_value = 1.0 if difference == 0 else 0.0
        ci_low = ci_high = difference
    else:
        t_stat = difference / standard_error
        p_value = float(2 * stats.t.sf(abs(t_stat), df=degrees_freedom))
        crit = float(stats.t.ppf(1 - alpha / 2, df=degrees_freedom))
        ci_low, ci_high = difference - crit * standard_error, difference + crit * standard_error
    return {
        "n_a": int(n_a), "n_b": int(n_b), "difference": difference,
        "t_statistic": float(t_stat), "degrees_freedom": degrees_freedom,
        "p_value": float(p_value), "ci_low": float(ci_low), "ci_high": float(ci_high),
        "pooled_sd": float(np.sqrt(pooled_var)),
    }


def srm_test(
    n_a: int, n_b: int, expected_ratio: tuple[float, float] = (0.5, 0.5), alpha: float = 0.001
) -> dict[str, float | bool]:
    """Sample Ratio Mismatch: χ² goodness-of-fit для розміру груп.

    Діагностика, а не фільтр: висновок залежить від підтвердженого
    очікуваного співвідношення експерименту.
    """
    if n_a < 0 or n_b < 0 or n_a + n_b == 0:
        raise ValueError("Розміри груп мають бути невід'ємними, сума > 0.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    ratio = np.asarray(expected_ratio, dtype=float)
    if ratio.shape != (2,) or not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("expected_ratio має містити два додатні числа.")
    ratio = ratio / ratio.sum()
    total = n_a + n_b
    expected = ratio * total
    chi2, p_value = stats.chisquare([n_a, n_b], f_exp=expected)
    return {
        "n_a": int(n_a), "n_b": int(n_b),
        "expected_a": float(expected[0]), "expected_b": float(expected[1]),
        "chi2_statistic": float(chi2), "degrees_freedom": 1,
        "p_value": float(p_value), "alpha": alpha, "srm_detected": bool(p_value < alpha),
    }


def levene_test(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict[str, float | bool]:
    """Тест Левена (центрування за медіаною, Brown–Forsythe) на рівність дисперсій.

    Діагностика припущення Student t-test: мала p-value → дисперсії відрізняються,
    і слід довіряти Welch, а не Student.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Тест Левена потребує вибірки розміру не менше 2.")
    if not 0 < alpha < 1:
        raise ValueError("alpha має бути між 0 та 1.")
    if np.ptp(np.concatenate([x, y])) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "unequal_variances": False}
    res = stats.levene(x, y, center="median")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "unequal_variances": bool(res.pvalue < alpha)}
