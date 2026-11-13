"""Bootstrap-оцінювання ефектів та null-centered тест гіпотези."""
from __future__ import annotations

import numpy as np

from ab.config import ALPHA, BOOTSTRAP_BATCH_SIZE, CONFIDENCE_LEVEL, N_BOOT, SEED


def _samples(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Bootstrap потребує дві одновимірні вибірки розміру не менше 2.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Bootstrap не приймає NaN або нескінченні значення.")
    return x, y


def _validate(n_boot: int, confidence: float, batch_size: int) -> None:
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 100:
        raise ValueError("n_boot має бути цілим числом не менше 100.")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence має бути між 0 та 1.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size має бути додатним цілим числом.")


def _rng_pair(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    children = np.random.SeedSequence(int(seed)).spawn(2)
    return tuple(np.random.default_rng(child) for child in children)  # type: ignore[return-value]


def _weighted_median(counts: np.ndarray, support: np.ndarray, n: int) -> np.ndarray:
    cumulative = np.cumsum(counts, axis=1)
    lower_rank, upper_rank = (n - 1) // 2, n // 2
    lower_index = np.argmax(cumulative > lower_rank, axis=1)
    upper_index = np.argmax(cumulative > upper_rank, axis=1)
    return (support[lower_index] + support[upper_index]) / 2


def bootstrap_location_differences(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    confidence: float = CONFIDENCE_LEVEL,
    adjusted_confidence: float | None = None,
    seed: int = SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
) -> dict[str, dict[str, float] | int]:
    """Перцентильні Bootstrap CI для різниці середніх і медіан B − A.

    Кожна група має окремий генератор. Кількості значень у кожному ресемплі
    генеруються мультиноміально, що еквівалентно вибору із поверненням.
    """
    x, y = _samples(a, b)
    _validate(n_boot, confidence, batch_size)
    if adjusted_confidence is not None and not confidence < adjusted_confidence < 1:
        raise ValueError("adjusted_confidence має бути між confidence та 1.")

    support_a, freq_a = np.unique(x, return_counts=True)
    support_b, freq_b = np.unique(y, return_counts=True)
    probs_a, probs_b = freq_a / len(x), freq_b / len(y)
    rng_a, rng_b = _rng_pair(seed)
    # Обмежуємо тимчасові матриці, особливо коли майже всі значення унікальні.
    max_unique = max(len(support_a), len(support_b))
    actual_batch = min(int(batch_size), max(1, 4_000_000 // max_unique))
    mean_differences = np.empty(n_boot, dtype=float)
    median_differences = np.empty(n_boot, dtype=float)

    filled = 0
    while filled < n_boot:
        current = min(actual_batch, n_boot - filled)
        counts_a = rng_a.multinomial(len(x), probs_a, size=current)
        counts_b = rng_b.multinomial(len(y), probs_b, size=current)
        # Row-wise reductions keep floating-point accumulation independent of
        # the outer batch dimension (unlike a BLAS matrix product).
        mean_a = np.sum(counts_a * support_a, axis=1) / len(x)
        mean_b = np.sum(counts_b * support_b, axis=1) / len(y)
        median_a = _weighted_median(counts_a, support_a, len(x))
        median_b = _weighted_median(counts_b, support_b, len(y))
        mean_differences[filled:filled + current] = mean_b - mean_a
        median_differences[filled:filled + current] = median_b - median_a
        filled += current

    def summarize(samples: np.ndarray, estimate: float) -> dict[str, float]:
        tail = (1 - confidence) / 2
        low, high = np.quantile(samples, (tail, 1 - tail))
        result = {
            "estimate": float(estimate),
            "ci_level": float(confidence),
            "ci_low": float(low),
            "ci_high": float(high),
            "bootstrap_se": float(samples.std(ddof=1)),
        }
        if adjusted_confidence is not None:
            adjusted_tail = (1 - adjusted_confidence) / 2
            adj_low, adj_high = np.quantile(samples, (adjusted_tail, 1 - adjusted_tail))
            result.update({
                "adjusted_ci_level": float(adjusted_confidence),
                "adjusted_ci_low": float(adj_low),
                "adjusted_ci_high": float(adj_high),
            })
        return result

    return {
        "mean_difference": summarize(mean_differences, float(y.mean() - x.mean())),
        "median_difference": summarize(median_differences, float(np.median(y) - np.median(x))),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def bootstrap_proportion_difference(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    confidence: float = CONFIDENCE_LEVEL,
    adjusted_confidence: float | None = None,
    seed: int = SEED,
) -> dict[str, float | int]:
    """Перцентильний Bootstrap CI різниці двох бінарних часток B − A."""
    x, y = _samples(a, b)
    if not np.isin(x, (0, 1)).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("Для Bootstrap часток очікуються тільки 0 та 1.")
    _validate(n_boot, confidence, 1)
    if adjusted_confidence is not None and not confidence < adjusted_confidence < 1:
        raise ValueError("adjusted_confidence має бути між confidence та 1.")
    rng_a, rng_b = _rng_pair(seed)
    samples_a = rng_a.binomial(len(x), float(x.mean()), size=n_boot) / len(x)
    samples_b = rng_b.binomial(len(y), float(y.mean()), size=n_boot) / len(y)
    differences = samples_b - samples_a
    tail = (1 - confidence) / 2
    low, high = np.quantile(differences, (tail, 1 - tail))
    result: dict[str, float | int] = {
        "estimate": float(y.mean() - x.mean()),
        "ci_level": float(confidence),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_se": float(differences.std(ddof=1)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    if adjusted_confidence is not None:
        adj_tail = (1 - adjusted_confidence) / 2
        adj_low, adj_high = np.quantile(differences, (adj_tail, 1 - adj_tail))
        result.update({
            "adjusted_ci_level": float(adjusted_confidence),
            "adjusted_ci_low": float(adj_low),
            "adjusted_ci_high": float(adj_high),
        })
    return result


def bootstrap_mean_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    """Null-centered студентизований Bootstrap тест рівності середніх."""
    x, y = _samples(a, b)
    _validate(n_boot, CONFIDENCE_LEVEL, batch_size)
    if rng is None:
        rng_a, rng_b = _rng_pair(seed)
    else:
        child_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=2, dtype=np.uint64)
        child_seq = np.random.SeedSequence(child_seeds)
        rng_a, rng_b = (np.random.default_rng(child) for child in child_seq.spawn(2))

    n_a, n_b = len(x), len(y)
    mean_a, mean_b = float(x.mean()), float(y.mean())
    var_a, var_b = float(x.var(ddof=1)), float(y.var(ddof=1))
    difference = mean_b - mean_a
    se_observed = float(np.sqrt(var_a / n_a + var_b / n_b))
    if se_observed == 0:
        return {
            "t_observed": 0.0 if difference == 0 else None,
            "difference_b_minus_a": difference,
            "p_value": 1.0 if difference == 0 else 1.0 / (n_boot + 1),
            "extreme_count": n_boot if difference == 0 else 0,
            "n_boot": int(n_boot),
            "seed": int(seed),
        }

    observed_t = difference / se_observed
    pooled_mean = float((x.sum() + y.sum()) / (n_a + n_b))
    x_null, y_null = x - mean_a + pooled_mean, y - mean_b + pooled_mean
    support_a, freq_a = np.unique(x_null, return_counts=True)
    support_b, freq_b = np.unique(y_null, return_counts=True)
    probs_a, probs_b = freq_a / n_a, freq_b / n_b
    max_unique = max(len(support_a), len(support_b))
    actual_batch = min(int(batch_size), max(1, 4_000_000 // max_unique))
    extreme = 0
    done = 0
    while done < n_boot:
        current = min(actual_batch, n_boot - done)
        counts_a = rng_a.multinomial(n_a, probs_a, size=current)
        counts_b = rng_b.multinomial(n_b, probs_b, size=current)
        means_a = np.sum(counts_a * support_a, axis=1) / n_a
        means_b = np.sum(counts_b * support_b, axis=1) / n_b
        second_a = np.sum(counts_a * (support_a * support_a), axis=1) / n_a
        second_b = np.sum(counts_b * (support_b * support_b), axis=1) / n_b
        sample_var_a = np.maximum(second_a - means_a**2, 0) * n_a / (n_a - 1)
        sample_var_b = np.maximum(second_b - means_b**2, 0) * n_b / (n_b - 1)
        standard_error = np.sqrt(sample_var_a / n_a + sample_var_b / n_b)
        differences = means_b - means_a
        with np.errstate(divide="ignore", invalid="ignore"):
            t_star = np.where(standard_error > 0, differences / standard_error,
                              np.where(differences == 0, 0.0, np.inf))
        extreme += int(np.count_nonzero(np.abs(t_star) >= abs(observed_t)))
        done += current

    return {
        "t_observed": float(observed_t),
        "difference_b_minus_a": float(difference),
        "p_value": float((extreme + 1) / (n_boot + 1)),
        "extreme_count": int(extreme),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
