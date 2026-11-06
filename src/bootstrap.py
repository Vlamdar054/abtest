"""Bootstrap-оцінювання різниці метрик між групами A та B."""
from __future__ import annotations

import numpy as np


def _validate_arrays(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Для Bootstrap потрібні два одновимірні масиви розміру не менше 2.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Bootstrap не приймає NaN або нескінченні значення.")
    return x, y


def bootstrap_mean_difference(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
    batch_size: int = 25,
) -> dict[str, float]:
    """Непараметричний Bootstrap для різниці середніх B − A.

    Ресемплінг виконується окремо всередині кожної групи, із поверненням.
    Генерація пакетами обмежує використання оперативної пам'яті.
    """
    x, y = _validate_arrays(a, b)
    if n_boot < 100:
        raise ValueError("Для стабільнішої оцінки задайте n_boot не менше 100.")
    if not 0 < confidence < 1:
        raise ValueError("confidence має бути між 0 та 1.")

    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot, dtype=float)
    filled = 0

    while filled < n_boot:
        current_batch = min(batch_size, n_boot - filled)
        sample_a = rng.choice(x, size=(current_batch, len(x)), replace=True)
        sample_b = rng.choice(y, size=(current_batch, len(y)), replace=True)
        differences[filled:filled + current_batch] = sample_b.mean(axis=1) - sample_a.mean(axis=1)
        filled += current_batch

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(differences, [tail, 1.0 - tail])
    return {
        "estimate": float(y.mean() - x.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_se": float(differences.std(ddof=1)),
        "n_boot": int(n_boot),
    }


def bootstrap_proportion_difference(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap для різниці часток B − A.

    Для бінарних даних ресемплінг 0/1-спостережень еквівалентний
    генеруванню числа успіхів із Binomial(n, p_hat), що значно швидше.
    """
    x, y = _validate_arrays(a, b)
    if not np.isin(x, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Для Bootstrap часток очікуються лише значення 0 та 1.")
    if n_boot < 100:
        raise ValueError("Для стабільнішої оцінки задайте n_boot не менше 100.")
    if not 0 < confidence < 1:
        raise ValueError("confidence має бути між 0 та 1.")

    rng = np.random.default_rng(seed)
    p_a = float(x.mean())
    p_b = float(y.mean())
    boot_a = rng.binomial(len(x), p_a, size=n_boot) / len(x)
    boot_b = rng.binomial(len(y), p_b, size=n_boot) / len(y)
    differences = boot_b - boot_a

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(differences, [tail, 1.0 - tail])
    return {
        "estimate": p_b - p_a,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_se": float(differences.std(ddof=1)),
        "n_boot": int(n_boot),
    }


def bootstrap_mean_test(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2_000,
    seed: int | None = 42,
    batch_size: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Studentized null-centered Bootstrap-тест H0: mean(B) = mean(A), двосторонній.

    Алгоритм (Efron & Tibshirani, «An Introduction to the Bootstrap», alg. 16.2):
    1. Статистика t_obs = (mean_B − mean_A) / SE_Welch.
    2. Дані кожної групи зсуваються до спільного середнього: x' = x − mean_x + mean_pooled.
       Так у зсунутих даних H0 виконується, а форма розподілу кожної групи зберігається.
    3. Групи ресемплюються ОКРЕМО (із поверненням, початкові розміри n_A, n_B);
       для кожного ресемпла рахується така сама студентизована t*.
    4. p = (k + 1) / (B + 1), де k — число ресемплів з |t*| >= |t_obs|.

    Це не перестановковий тест: перестановки змішують мітки груп,
    тут же групи ресемплюються незалежно.
    """
    x, y = _validate_arrays(a, b)
    if n_boot < 100:
        raise ValueError("Для стабільнішої оцінки задайте n_boot не менше 100.")
    if rng is None:
        rng = np.random.default_rng(seed)
    n_a, n_b = len(x), len(y)
    mean_a, mean_b = float(x.mean()), float(y.mean())
    var_a, var_b = float(x.var(ddof=1)), float(y.var(ddof=1))
    difference = mean_b - mean_a
    se_obs = float(np.sqrt(var_a / n_a + var_b / n_b))

    if se_obs == 0.0:
        # Обидві групи сталі: ресемплінг нічого не додає.
        p_value = 1.0 if difference == 0 else 1.0 / (n_boot + 1)
        return {
            "t_observed": 0.0 if difference == 0 else float(np.inf * np.sign(difference)),
            "difference": difference, "p_value": float(p_value),
            "extreme_count": 0 if difference else n_boot, "n_boot": int(n_boot),
        }

    t_obs = difference / se_obs
    pooled_mean = float(np.concatenate([x, y]).mean())
    xs = x - mean_a + pooled_mean          # H0-зсунуті дані
    ys = y - mean_b + pooled_mean
    if batch_size is None:                 # ~4 млн елементів на пакет
        batch_size = max(1, 4_000_000 // max(n_a, n_b))

    extreme = 0
    done = 0
    abs_t_obs = abs(t_obs)
    while done < n_boot:
        m = min(batch_size, n_boot - done)
        sa = xs[rng.integers(0, n_a, size=(m, n_a), dtype=np.int32)]
        sb = ys[rng.integers(0, n_b, size=(m, n_b), dtype=np.int32)]
        mean_sa, mean_sb = sa.mean(axis=1), sb.mean(axis=1)
        d = mean_sb - mean_sa
        # вибіркова дисперсія через моменти (швидше за .var; дані вже зсунуті до ~спільного середнього)
        v_a = np.maximum(np.einsum("ij,ij->i", sa, sa) / n_a - mean_sa**2, 0.0) * n_a / (n_a - 1)
        v_b = np.maximum(np.einsum("ij,ij->i", sb, sb) / n_b - mean_sb**2, 0.0) * n_b / (n_b - 1)
        se = np.sqrt(v_a / n_a + v_b / n_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_star = np.where(se > 0, d / se, np.where(d == 0, 0.0, np.inf))
        extreme += int(np.count_nonzero(np.abs(t_star) >= abs_t_obs))
        done += m

    return {
        "t_observed": float(t_obs),
        "difference": float(difference),
        "p_value": float((extreme + 1) / (n_boot + 1)),
        "extreme_count": int(extreme),
        "n_boot": int(n_boot),
    }
