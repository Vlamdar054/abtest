"""Cookie Cats A/B: перевірки, основні результати, симуляції.

Запуск:  python core.py
Далі в терміналі введіть «Запусти симуляції» (Enter — вихід).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

DATA = Path("data/cookie_cats.csv")
RESULTS = Path("results")
GRAPHS = Path("graphs")
REPORT = RESULTS / "analysis.json"

ALPHA = 0.05
N_PRIMARY = 3          # Бонферроні для трьох основних метрик
N_BOOT = 10_000
N_BOOT_SIM = 500
BATCH = 25
SEED = 42
SRM_ALPHA = 0.001
SIM_N = 3000
ITER_AA = 10_000
ITER_WVB = 300
ITER_OUT = 300
EFFECTS = [1, 3, 5, 10]
REQUIRED = ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]
CTRL, TREAT = "gate_30", "gate_40"   # різниця = TREAT − CTRL


# ---------- форматування ----------

def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pfmt(p):
    return "< 0,001" if p < 0.001 else fmt(p, 4 if p < 0.01 else 3)


def pct(x):
    return fmt(100 * x, 1) + " %"


def int_fmt(n):
    return f"{n:,}".replace(",", " ")


def mc_se(p, n):
    return float(np.sqrt(p * (1 - p) / n))


# ---------- перевірки даних ----------

def load_and_check(path=DATA):
    """Завантажує дані та перевіряє їхню придатність до аналізу."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"✖ У файлі немає колонок: {', '.join(missing)}")
    df = df[REQUIRED].copy()
    df["version"] = df["version"].astype("string").str.strip()

    for column in ("userid", "sum_gamerounds", "retention_1", "retention_7"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    checks = [("✔", f"Рядків: {int_fmt(len(df))}")]
    dup = int(df.userid.duplicated().sum())
    checks.append(("✔" if dup == 0 else "✖",
                   f"Унікальних userid: {int_fmt(df.userid.nunique())}"
                   + ("" if dup == 0 else f", дублів: {dup}")))

    counts = df.version.value_counts()
    n_c, n_t = int(counts.get(CTRL, 0)), int(counts.get(TREAT, 0))
    groups_ok = len(counts) == 2 and n_c > 0 and n_t > 0
    checks.append(("✔" if groups_ok else "✖",
                   f"Групи: {CTRL} — {int_fmt(n_c)}, {TREAT} — {int_fmt(n_t)}"))

    nulls = int(df.isna().sum().sum())
    checks.append(("✔" if nulls == 0 else "✖", f"Пропусків: {nulls}"))

    numeric = df[["userid", "sum_gamerounds", "retention_1", "retention_7"]].to_numpy(dtype=float)
    finite_ok = bool(np.isfinite(numeric).all())
    checks.append(("✔" if finite_ok else "✖",
                   "Числові поля містять скінченні значення" if finite_ok
                   else "Числові поля містять нескінченні значення"))

    id_ok = df.userid.dropna().mod(1).eq(0).all()
    checks.append(("✔" if id_ok else "✖",
                   "userid має цілочисловий формат" if id_ok
                   else "userid містить дробові значення"))

    neg = int((df.sum_gamerounds < 0).sum())
    checks.append(("✔" if neg == 0 else "✖", f"Від'ємних раундів: {neg}"))

    binary_ok = all(df[c].dropna().isin((0, 1)).all() for c in ("retention_1", "retention_7"))
    checks.append(("✔" if binary_ok else "✖", "Retention має значення 0 або 1" if binary_ok
                   else "Retention містить значення поза межами 0 і 1"))

    round_ok = df.sum_gamerounds.dropna().mod(1).eq(0).all()
    checks.append(("✔" if round_ok else "✖", "Кількість раундів ціла" if round_ok
                   else "Кількість раундів містить дробові значення"))

    expected_groups = {CTRL, TREAT}
    observed_groups = set(df.version.dropna().astype(str).str.strip())
    group_values_ok = observed_groups == expected_groups and df.version.notna().all()
    checks.append(("✔" if group_values_ok else "✖", "Назви груп коректні" if group_values_ok
                   else "Набір має містити лише gate_30 та gate_40"))

    if (nulls or not finite_ok or not id_ok or neg or not binary_ok or not round_ok
            or not groups_ok or not group_values_ok or dup):
        raise SystemExit("✖ Перевірка даних не пройдена; статистичний аналіз зупинено.")

    srm_p = float(stats.chisquare([n_c, n_t], f_exp=[(n_c + n_t) / 2] * 2).pvalue)
    st = "✖" if srm_p < SRM_ALPHA else ("⚠" if srm_p < 0.05 else "✔")
    checks.append((st, f"SRM: p = {pfmt(srm_p)} (очікувано 50/50, припущення)"))
    return df, checks


# ---------- статистика ----------

def _groups(df):
    return df[df.version == CTRL], df[df.version == TREAT]


def welch(x, y, alpha=ALPHA):
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(vx / nx + vy / ny)
    df_w = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    diff = my - mx
    p = 2 * stats.t.sf(abs(diff / se), df_w)
    sp = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    d = diff / sp
    g = d * (1 - 3 / (4 * (nx + ny) - 9))

    def ci(a):
        t = stats.t.ppf(1 - a / 2, df_w)
        return (float(diff - t * se), float(diff + t * se))

    return {"diff": float(diff), "p": float(p), "hedges_g": float(g),
            "mean_c": float(mx), "mean_t": float(my),
            "ci_welch": ci(alpha), "ci_welch_adj": ci(alpha / N_PRIMARY)}


def student_ttest(x, y):
    """Класичний pooled Student t-тест як порівняльний метод."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    result = stats.ttest_ind(y, x, equal_var=True)
    return {"statistic": float(result.statistic), "p": float(result.pvalue),
            "df": int(len(x) + len(y) - 2)}


def prop_p(x, y):
    n1, n2 = len(x), len(y)
    p1, p2 = x.mean(), y.mean()
    pp = (x.sum() + y.sum()) / (n1 + n2)
    z = (p2 - p1) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return float(2 * stats.norm.sf(abs(z)))


def prop(x, y):
    p1, p2 = x.mean(), y.mean()
    table = np.array([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])
    return {"diff": float(p2 - p1), "p": prop_p(x, y),
            "chi2_p": float(stats.chi2_contingency(table, correction=False)[1]),
            "cohen_h": float(2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))),
            "mean_c": float(p1), "mean_t": float(p2)}


def _gens(seed):
    """Окремий генератор для кожної групи: результат не залежить від BATCH."""
    a, b = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(a), np.random.default_rng(b)


def boot_mean_diffs(x, y, n_boot=N_BOOT, seed=SEED):
    ga, gb = _gens(seed)
    out = np.empty(n_boot)
    f = 0
    while f < n_boot:
        m = min(BATCH, n_boot - f)
        ia = ga.integers(0, len(x), (m, len(x)))
        ib = gb.integers(0, len(y), (m, len(y)))
        out[f:f + m] = y[ib].mean(axis=1) - x[ia].mean(axis=1)
        f += m
    return out


def boot_prop_diffs(x, y, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    a = rng.binomial(len(x), x.mean(), size=n_boot) / len(x)
    b = rng.binomial(len(y), y.mean(), size=n_boot) / len(y)
    return b - a


def boot_test_p(x, y, n_boot=N_BOOT_SIM, seed=SEED):
    """Studentized null-centered bootstrap-тест (не перестановковий)."""
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    t_obs = (my - mx) / np.sqrt(x.var(ddof=1) / nx + y.var(ddof=1) / ny)
    pooled = (nx * mx + ny * my) / (nx + ny)
    xs, ys = x - mx + pooled, y - my + pooled
    ga, gb = _gens(seed)
    t_star = np.empty(n_boot)
    f = 0
    while f < n_boot:
        m = min(BATCH, n_boot - f)
        xa = xs[ga.integers(0, nx, (m, nx))]
        yb = ys[gb.integers(0, ny, (m, ny))]
        t_star[f:f + m] = (yb.mean(1) - xa.mean(1)) / np.sqrt(
            xa.var(1, ddof=1) / nx + yb.var(1, ddof=1) / ny)
        f += m
    return float((np.sum(np.abs(t_star) >= abs(t_obs)) + 1) / (n_boot + 1))


def ci_from(draws, alpha):
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def analyze(df):
    """Обчислює різниці між групами та статистичну значущість."""
    c, t = _groups(df)
    xr, yr = c.sum_gamerounds.to_numpy(float), t.sum_gamerounds.to_numpy(float)
    w = welch(xr, yr)
    d = boot_mean_diffs(xr, yr)
    res = {"sum_gamerounds": {**w,
                              "student": student_ttest(xr, yr),
                              "ci_boot": ci_from(d, ALPHA),
                              "ci_boot_adj": ci_from(d, ALPHA / N_PRIMARY)}}
    for m in ("retention_1", "retention_7"):
        xb, yb = c[m].to_numpy(bool), t[m].to_numpy(bool)
        d = boot_prop_diffs(xb, yb)
        res[m] = {**prop(xb, yb),
                  "ci_boot": ci_from(d, ALPHA),
                  "ci_boot_adj": ci_from(d, ALPHA / N_PRIMARY)}
    for m in res:
        res[m]["p_adj"] = float(min(res[m]["p"] * N_PRIMARY, 1.0))
        res[m]["significant"] = bool(res[m]["p_adj"] < ALPHA)
    return res


def pvalues(df):
    c, t = _groups(df)
    xr, yr = c.sum_gamerounds.to_numpy(float), t.sum_gamerounds.to_numpy(float)
    p = {"sum_gamerounds": welch(xr, yr)["p"]}
    for m in ("retention_1", "retention_7"):
        p[m] = prop_p(c[m].to_numpy(bool), t[m].to_numpy(bool))
    return p


def sensitivity(df, res):
    """Перевіряє, чи змінюються висновки після вилучення викидів."""
    s = df.sum_gamerounds
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    masks = {
        "IQR": s.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr),
        "Z-Score": ((s - s.mean()) / s.std(ddof=1)).abs() <= 3,
    }
    out, same = {}, True
    for name, keep in masks.items():
        p = pvalues(df[keep])
        adj = {m: float(min(v * N_PRIMARY, 1.0)) for m, v in p.items()}
        flags = {m: bool(v < ALPHA) for m, v in adj.items()}
        out[name] = {"rows": int(keep.sum()), "p_adj": adj, "significant": flags}
        same &= all(flags[m] == res[m]["significant"] for m in flags)
    out["same_conclusions"] = bool(same)
    return out


# ---------- відповіді і вивід ----------

def answers(res):
    r, r1, r7 = res["sum_gamerounds"], res["retention_1"], res["retention_7"]
    lines = [
        f"1. Чи відрізняється кількість раундів? {'Так' if r['significant'] else 'Ні'} "
        f"(p після Бонферроні = {pfmt(r['p_adj'])}).",
        f"2. Чи змінилося утримання на 1 день? {'Так' if r1['significant'] else 'Ні'} "
        f"(p після Бонферроні = {pfmt(r1['p_adj'])}).",
    ]
    if r7["significant"]:
        word = "нижче" if r7["diff"] < 0 else "вище"
        lines.append(f"3. Чи змінилося утримання на 7 день? Так: {TREAT} {word} на "
                     f"{fmt(abs(r7['diff']) * 100, 2)} п.п., p після Бонферроні = {pfmt(r7['p_adj'])}.")
    else:
        lines.append(f"3. Чи змінилося утримання на 7 день? Ні "
                     f"(p після Бонферроні = {pfmt(r7['p_adj'])}).")
    return lines


def save_graphs(res):
    """Створює графіки основних результатів у папці graphs/."""
    GRAPHS.mkdir(parents=True, exist_ok=True)
    names = ["sum_gamerounds", "retention_1", "retention_7"]
    titles = ["Раунди (середнє)", "Утримання, день 1 (п.п.)", "Утримання, день 7 (п.п.)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, m, title in zip(axes, names, titles):
        k = 1 if m == "sum_gamerounds" else 100
        for x, key, lab in ((0, "ci_boot", "95 %"), (0.15, "ci_boot_adj", "98,33 %")):
            lo, hi = res[m][key]
            ax.plot([x, x], [lo * k, hi * k], lw=3, label=lab)
        ax.scatter([0.075], [res[m]["diff"] * k], color="black", zorder=3)
        ax.axhline(0, color="gray", lw=1)
        ax.set_title(title)
        ax.set_xticks([])
        ax.legend(fontsize=8)
    fig.suptitle(f"Різниця {TREAT} − {CTRL}, bootstrap-інтервали")
    fig.tight_layout()
    fig.savefig(GRAPHS / "difference_ci.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(2)
    ctrl = [res[m]["mean_c"] * 100 for m in ("retention_1", "retention_7")]
    treat = [res[m]["mean_t"] * 100 for m in ("retention_1", "retention_7")]
    ax.bar(x - 0.2, ctrl, 0.4, label=CTRL)
    ax.bar(x + 0.2, treat, 0.4, label=TREAT)
    ax.set_xticks(x)
    ax.set_xticklabels(["День 1", "День 7"])
    ax.set_ylabel("Утримання, %")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS / "retention_rates.png", dpi=120)
    plt.close(fig)


def print_report(checks, lines, sens):
    print("ПЕРЕВІРКИ ДАНИХ")
    for st, text in checks:
        print(f"  {st} {text}")
    print("\nВІДПОВІДІ НА ПИТАННЯ")
    for line in lines:
        print("  " + line)
    verdict = "не змінюються" if sens["same_conclusions"] else "ЗМІНЮЮТЬСЯ"
    print(f"\nЧутливість (IQR, Z-Score): висновки {verdict}")
    print(f"Результати збережено: {REPORT} та {GRAPHS}/")


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"не серіалізується: {type(o)}")


def write_report(doc):
    """Зберігає результати аналізу у JSON-файл."""
    RESULTS.mkdir(exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=_jsonable),
                         encoding="utf-8")
    temporary.replace(REPORT)


# ---------- симуляції (запускаються командою) ----------

def simulate(df):
    """Моделює похибки, потужність тестів і вплив викидів."""
    rng = np.random.default_rng(SEED)
    rounds = df.sum_gamerounds.to_numpy(float)
    r1 = df.retention_1.to_numpy(bool)
    r7 = df.retention_7.to_numpy(bool)
    N = len(df)

    # A/A: помилка I роду для трьох метрик
    rej = {"sum_gamerounds": 0, "retention_1": 0, "retention_7": 0}
    rej_adj = {key: 0 for key in rej}
    fwer_raw = fwer_adj = 0
    for _ in range(ITER_AA):
        ia, ib = rng.integers(0, N, SIM_N), rng.integers(0, N, SIM_N)
        pvals = {
            "sum_gamerounds": float(stats.ttest_ind(rounds[ib], rounds[ia], equal_var=False).pvalue),
            "retention_1": prop_p(r1[ia], r1[ib]),
            "retention_7": prop_p(r7[ia], r7[ib]),
        }
        for key, value in pvals.items():
            rej[key] += value < ALPHA
            rej_adj[key] += value < ALPHA / N_PRIMARY
        fwer_raw += any(value < ALPHA for value in pvals.values())
        fwer_adj += any(value < ALPHA / N_PRIMARY for value in pvals.values())
    aa = {k: float(v / ITER_AA) for k, v in rej.items()}
    aa_adj = {k: float(v / ITER_AA) for k, v in rej_adj.items()}

    # Потужність Welch
    power = {}
    for e in EFFECTS:
        hits = 0
        for _ in range(ITER_AA):
            ia, ib = rng.integers(0, N, SIM_N), rng.integers(0, N, SIM_N)
            hits += stats.ttest_ind(rounds[ib] + e, rounds[ia], equal_var=False).pvalue < ALPHA
        power[str(e)] = float(hits / ITER_AA)

    # Welch проти Bootstrap-тесту
    wvb = {}
    for label, e in [("A/A", 0)] + [(f"+{e}", e) for e in EFFECTS]:
        hw = hb = 0
        for i in range(ITER_WVB):
            ia, ib = rng.integers(0, N, SIM_N), rng.integers(0, N, SIM_N)
            a, b = rounds[ia], rounds[ib] + e
            hw += stats.ttest_ind(b, a, equal_var=False).pvalue < ALPHA
            hb += boot_test_p(a, b, seed=SEED + i) < ALPHA
            pw, pb = float(hw / ITER_WVB), float(hb / ITER_WVB)
            wvb[label] = {"welch": pw, "mc_se_welch": mc_se(pw, ITER_WVB),
                          "bootstrap": pb, "mc_se_bootstrap": mc_se(pb, ITER_WVB)}

    # Викиди: природний хвіст, без викидів, симетричний, в одній групі
    rc, rt = _groups(df)[0].sum_gamerounds.to_numpy(float), _groups(df)[1].sum_gamerounds.to_numpy(float)
    big = max(rc.max(), rt.max())
    clean = np.concatenate([rc, rt])
    clean = clean[clean < big]
    scen = {
        "природний хвіст": lambda: (rng.choice(rc, SIM_N), rng.choice(rt, SIM_N)),
        "без викидів": lambda: (rng.choice(clean, SIM_N), rng.choice(clean, SIM_N)),
        "симетричний викид": lambda: (np.append(rng.choice(clean, SIM_N - 1), big),
                                      np.append(rng.choice(clean, SIM_N - 1), big)),
        "викид в одній групі": lambda: (np.append(rng.choice(clean, SIM_N - 1), big),
                                        rng.choice(clean, SIM_N)),
    }
    outliers = {}
    for name, draw in scen.items():
        hw = hb = 0
        for i in range(ITER_OUT):
            a, b = draw()
            hw += stats.ttest_ind(b, a, equal_var=False).pvalue < ALPHA
            hb += boot_test_p(a, b, seed=SEED + 1000 + i) < ALPHA
        pw, pb = float(hw / ITER_OUT), float(hb / ITER_OUT)
        outliers[name] = {"welch": pw, "mc_se_welch": mc_se(pw, ITER_OUT),
                          "bootstrap": pb, "mc_se_bootstrap": mc_se(pb, ITER_OUT)}

    return {
        "seed": SEED,
        "iterations": {"aa_and_power": ITER_AA, "welch_vs_bootstrap": ITER_WVB,
                       "outliers": ITER_OUT, "bootstrap_resamples": N_BOOT_SIM},
        "aa_false_positive_rate": aa,
        "mc_se_aa": {k: mc_se(v, ITER_AA) for k, v in aa.items()},
        "aa_bonferroni_false_positive_rate": aa_adj,
        "mc_se_aa_bonferroni": {k: mc_se(v, ITER_AA) for k, v in aa_adj.items()},
        "familywise_error_rate_raw": float(fwer_raw / ITER_AA),
        "mc_se_fwer_raw": mc_se(fwer_raw / ITER_AA, ITER_AA),
        "familywise_error_rate_bonferroni": float(fwer_adj / ITER_AA),
        "mc_se_fwer_bonferroni": mc_se(fwer_adj / ITER_AA, ITER_AA),
        "power_welch": power,
        "mc_se_power_welch": {k: mc_se(v, ITER_AA) for k, v in power.items()},
        "welch_vs_bootstrap": wvb,
        "outliers": outliers,
    }


def sim_summary(sim):
    it, aa, pw = sim["iterations"], sim["aa_false_positive_rate"], sim["power_welch"]
    wv, ov = sim["welch_vs_bootstrap"], sim["outliers"]
    return [
        f"СИМУЛЯЦІЇ (seed {sim['seed']})",
        f"  A/A, хибні спрацювання: раунди {pct(aa['sum_gamerounds'])}, "
        f"утримання д1 {pct(aa['retention_1'])}, утримання д7 {pct(aa['retention_7'])} "
        f"(ітерацій {it['aa_and_power']})",
        "  Потужність Welch: " + ", ".join(f"+{e} {pct(pw[str(e)])}" for e in EFFECTS),
        "  Welch / Bootstrap: " + "; ".join(f"{k} {pct(v['welch'])} / {pct(v['bootstrap'])}"
                                             for k, v in wv.items())
        + f" (ітерацій {it['welch_vs_bootstrap']})",
        "  Викиди, Welch / Bootstrap: " + "; ".join(f"{k} {pct(v['welch'])} / {pct(v['bootstrap'])}"
                                                    for k, v in ov.items())
        + f" (ітерацій {it['outliers']})",
        f"  Похибка Монте-Карло (SE) для A/A: раунди {pct(sim['mc_se_aa']['sum_gamerounds'])}, "
        f"утримання д7 {pct(sim['mc_se_aa']['retention_7'])}",
    ]


def interactive(df):
    print('\nЩоб запустити симуляції, введіть: Запусти симуляції   (Enter — вихід)')
    while True:
        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not cmd:
            break
        if cmd != "запусти симуляції":
            print('  Введіть «Запусти симуляції» або Enter для виходу.')
            continue
        print("  Запускаю симуляції, це може тривати кілька хвилин...")
        sim = simulate(df)
        summary = sim_summary(sim)
        doc = json.loads(REPORT.read_text(encoding="utf-8"))
        doc["simulations"] = sim
        doc["simulation_summary"] = summary
        write_report(doc)
        print("\n".join(summary))
        print(f"  Деталі: {REPORT}")


def main():
    """Запускає перевірки, аналіз, графіки та інтерактивні симуляції."""
    df, checks = load_and_check()
    res = analyze(df)
    sens = sensitivity(df, res)
    lines = answers(res)
    save_graphs(res)
    write_report({"checks": checks, "answers": lines, "primary": res, "sensitivity": sens})
    print_report(checks, lines, sens)
    interactive(df)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
