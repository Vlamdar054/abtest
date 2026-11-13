"""Перевірювані параметричні критерії для двох незалежних груп."""
from __future__ import annotations

import numpy as np
from scipy import stats

from ab.config import ALPHA, SRM_ALPHA, SRM_EXPECTED_RATIO


def _sample(values: np.ndarray, name: str, *, minimum: int = 2) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < minimum:
        raise ValueError(f"{name}: потрібен одновимірний масив щонайменше з {minimum} значень.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: NaN та нескінченні значення не допускаються.")
    return array


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha має бути скінченним числом між 0 та 1.")
    return alpha


def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = ALPHA) -> dict[str, float | int | None]:
    """Двосторонній Welch t-тест і t-інтервал для різниці середніх B − A."""
    x = _sample(a, "a")
    y = _sample(b, "b")
    alpha = _validate_alpha(alpha)
    n_a, n_b = len(x), len(y)
    mean_a, mean_b = float(x.mean()), float(y.mean())
    var_a, var_b = float(x.var(ddof=1)), float(y.var(ddof=1))
    difference = mean_b - mean_a
    se2 = var_a / n_a + var_b / n_b

    if se2 == 0:
        statistic = 0.0 if difference == 0 else float(np.copysign(np.inf, difference))
        p_value = 1.0 if difference == 0 else 0.0
        degrees_freedom = None
        ci_low = ci_high = difference
    else:
        standard_error = float(np.sqrt(se2))
        denominator = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
        degrees_freedom = float(se2**2 / denominator) if denominator else None
        statistic = difference / standard_error
        p_value = float(2 * stats.t.sf(abs(statistic), df=degrees_freedom))
        critical = float(stats.t.ppf(1 - alpha / 2, df=degrees_freedom))
        ci_low = difference - critical * standard_error
        ci_high = difference + critical * standard_error

    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    pooled_sd = float(np.sqrt(pooled_var))
    cohen_d = difference / pooled_sd if pooled_sd > 0 else None
    df_pooled = n_a + n_b - 2
    correction = 1 - 3 / (4 * df_pooled - 1) if df_pooled > 1 else 1.0
    hedges_g = cohen_d * correction if cohen_d is not None else None

    return {
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "std_a": float(np.sqrt(var_a)),
        "std_b": float(np.sqrt(var_b)),
        "difference_b_minus_a": difference,
        "standard_error": float(np.sqrt(se2)),
        "t_statistic": float(statistic) if np.isfinite(statistic) else None,
        "degrees_freedom": degrees_freedom,
        "p_value": p_value,
        "ci_level": 1 - alpha,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pooled_sd": pooled_sd,
        "cohen_d": None if cohen_d is None else float(cohen_d),
        "hedges_g": None if hedges_g is None else float(hedges_g),
    }


def student_ttest(a: np.ndarray, b: np.ndarray, alpha: float = ALPHA) -> dict[str, float | int | None]:
    """Класичний pooled Student t-тест; перед застосуванням потрібне обґрунтування рівності дисперсій."""
    x = _sample(a, "a")
    y = _sample(b, "b")
    alpha = _validate_alpha(alpha)
    n_a, n_b = len(x), len(y)
    difference = float(y.mean() - x.mean())
    df = n_a + n_b - 2
    pooled_var = ((n_a - 1) * x.var(ddof=1) + (n_b - 1) * y.var(ddof=1)) / df
    se = float(np.sqrt(pooled_var * (1 / n_a + 1 / n_b)))
    if se == 0:
        statistic = 0.0 if difference == 0 else float(np.copysign(np.inf, difference))
        p_value = 1.0 if difference == 0 else 0.0
        ci_low = ci_high = difference
    else:
        statistic = difference / se
        p_value = float(2 * stats.t.sf(abs(statistic), df=df))
        critical = float(stats.t.ppf(1 - alpha / 2, df=df))
        ci_low, ci_high = difference - critical * se, difference + critical * se
    return {
        "n_a": n_a,
        "n_b": n_b,
        "difference_b_minus_a": difference,
        "standard_error": se,
        "t_statistic": float(statistic) if np.isfinite(statistic) else None,
        "degrees_freedom": df,
        "p_value": p_value,
        "ci_level": 1 - alpha,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pooled_sd": float(np.sqrt(pooled_var)),
    }


def two_proportion_ztest(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float = ALPHA,
    adjusted_alpha: float | None = None,
) -> dict[str, float | int | None]:
    """Pooled Z-тест часток із непooled Wald CI для різниці B − A."""
    x_raw, y_raw = np.asarray(a), np.asarray(b)
    if x_raw.ndim != 1 or y_raw.ndim != 1 or len(x_raw) == 0 or len(y_raw) == 0:
        raise ValueError("Z-тест потребує два непорожні одновимірні масиви.")
    if not np.isfinite(x_raw.astype(float)).all() or not np.isfinite(y_raw.astype(float)).all():
        raise ValueError("Z-тест не приймає NaN або нескінченні значення.")
    if not np.isin(x_raw, (0, 1)).all() or not np.isin(y_raw, (0, 1)).all():
        raise ValueError("Для тесту часток очікуються лише значення 0 та 1.")
    alpha = _validate_alpha(alpha)
    adjusted_alpha = _validate_alpha(adjusted_alpha) if adjusted_alpha is not None else None

    x, y = x_raw.astype(np.int8), y_raw.astype(np.int8)
    n_a, n_b = len(x), len(y)
    success_a, success_b = int(x.sum()), int(y.sum())
    p_a, p_b = success_a / n_a, success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    difference = p_b - p_a
    se_null = float(np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b)))
    if se_null == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = difference / se_null
        p_value = float(2 * stats.norm.sf(abs(statistic)))

    se_unpooled = float(np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b))

    def interval(level_alpha: float) -> tuple[float, float]:
        critical = float(stats.norm.ppf(1 - level_alpha / 2))
        return difference - critical * se_unpooled, difference + critical * se_unpooled

    ci_low, ci_high = interval(alpha)
    if adjusted_alpha is None:
        adjusted_low = adjusted_high = None
    else:
        adjusted_low, adjusted_high = interval(adjusted_alpha)
    # Cohen's h works at the boundary rates 0 and 1.
    cohen_h = float(2 * np.arcsin(np.sqrt(p_b)) - 2 * np.arcsin(np.sqrt(p_a)))
    return {
        "n_a": n_a,
        "n_b": n_b,
        "successes_a": success_a,
        "successes_b": success_b,
        "rate_a": float(p_a),
        "rate_b": float(p_b),
        "pooled_rate_under_null": float(pooled),
        "difference_b_minus_a": float(difference),
        "standard_error_null": se_null,
        "standard_error_unpooled": se_unpooled,
        "z_statistic": float(statistic),
        "p_value": p_value,
        "ci_level": 1 - alpha,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "adjusted_ci_level": None if adjusted_alpha is None else 1 - adjusted_alpha,
        "adjusted_ci_low": None if adjusted_low is None else float(adjusted_low),
        "adjusted_ci_high": None if adjusted_high is None else float(adjusted_high),
        "cohen_h": cohen_h,
    }


def bonferroni_adjust(
    p_values: list[float],
    alpha: float = ALPHA,
    *,
    family_size: int | None = None,
) -> dict[str, float | int | list[float]]:
    """Корекція Bonferroni для наперед визначеної сім'ї перевірок."""
    alpha = _validate_alpha(alpha)
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Потрібен непорожній список скінченних p-value.")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("p-value мають бути в межах [0, 1].")
    count = int(len(values) if family_size is None else family_size)
    if count < len(values) or count < 1:
        raise ValueError("family_size не може бути меншим за кількість поданих p-value.")
    return {
        "number_of_tests": count,
        "alpha": alpha,
        "alpha_adjusted": alpha / count,
        "p_adjusted": np.minimum(values * count, 1).tolist(),
    }


def srm_test(
    n_a: int,
    n_b: int,
    *,
    expected_ratio: tuple[float, float] = SRM_EXPECTED_RATIO,
    alpha: float = SRM_ALPHA,
) -> dict[str, float | int | bool | list[float]]:
    """Pearson χ² goodness-of-fit як діагностика sample-ratio mismatch."""
    if not isinstance(n_a, (int, np.integer)) or not isinstance(n_b, (int, np.integer)):
        raise ValueError("Розміри груп мають бути цілими числами.")
    if n_a < 0 or n_b < 0 or n_a + n_b == 0:
        raise ValueError("Розміри груп мають бути невід'ємними, а їх сума > 0.")
    alpha = _validate_alpha(alpha)
    ratio = np.asarray(expected_ratio, dtype=float)
    if ratio.shape != (2,) or not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError("expected_ratio має містити два додатні скінченні числа.")
    ratio = ratio / ratio.sum()
    observed = np.array([n_a, n_b], dtype=float)
    expected = ratio * observed.sum()
    statistic, p_value = stats.chisquare(observed, f_exp=expected)
    return {
        "n_a": int(n_a),
        "n_b": int(n_b),
        "expected_ratio": ratio.tolist(),
        "expected_a": float(expected[0]),
        "expected_b": float(expected[1]),
        "chi2_statistic": float(statistic),
        "degrees_freedom": 1,
        "p_value": float(p_value),
        "alpha": alpha,
        "srm_detected": bool(p_value < alpha),
        "interpretation": "Діагностика чинна лише за підтвердженого очікуваного співвідношення рандомізації.",
    }
