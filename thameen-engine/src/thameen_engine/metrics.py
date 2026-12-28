"""IAAO ratio-study statistics."""
import numpy as np

LIMITS = {"median_ratio": (0.90, 1.10), "cod": (0, 15), "prd": (0.98, 1.03)}
MIN_SAMPLE = 5

# IAAO Standard on Ratio Studies, approved September 2026. COD upper limits: Table 11.1 (general) and Table 11.2 (emerging markets).
# Section 11.2.4 describes an emerging market as one with no trustworthy or accessible data on past sales, which is the case here.
# The tables are for sale prices; these ratios are against advertised and offered prices, so passing them is an indication only.
IAAO_2026 = {"residential": (15, 35), "land": (20, 45), **{u: (25, 40) for u in ("commercial", "office", "industrial")}}
VEI_LIMIT = 10     # Section 11.2.6: the preferred measure of vertical equity, within +/-10%
TRIM_LIMIT = 0.10  # Appendix C.5: at most 5 to 10 percent of a large sample may be trimmed


def vei(e, r):
    """Vertical Equity Indicator (Appendix E): (point, low, high) in percent, or None under 20 prices. Negative: dear property comes out low."""
    e, r = np.asarray(e, float), np.asarray(r, float)
    if len(e) < 20:
        return None
    q = e / r
    med = np.median(q)
    q = q[np.argsort(0.5 * r + 0.5 * e / med, kind="stable")]
    groups = np.array_split(q, 2 if len(q) <= 50 else 4 if len(q) <= 500 else 10)
    first, last = groups[0], groups[-1]
    se = lambda g: 1.2533 * np.std(np.log(g), ddof=1) / np.sqrt(len(g)) * np.median(g)
    point, half = 100 * (np.median(last) - np.median(first)) / med, 100 * 1.645 * np.hypot(se(first), se(last)) / med
    return float(point), float(point - half), float(point + half)


def trimmed_cod(q):
    """(COD, share left out) without the ratios beyond 1.5 IQR, taking out no more than TRIM_LIMIT, the farthest first (Appendix C)."""
    a, b = np.quantile(q, [0.25, 0.75])
    beyond = np.maximum(a - 1.5 * (b - a) - q, q - b - 1.5 * (b - a))
    out = np.argsort(-beyond, kind="stable")[:min(int((beyond > 0).sum()), int(TRIM_LIMIT * len(q)))]
    k = np.delete(q, out)
    return float(100 * np.mean(np.abs(k - np.median(k))) / np.median(k)), len(out) / len(q)


def ratio_study(estimated, reference):
    e, r = np.asarray(estimated, float), np.asarray(reference, float)
    if len(e) < MIN_SAMPLE:
        return {"n": len(e), "measurable": False}
    q = e / r
    med = float(np.median(q))
    out = {"n": len(e), "measurable": True, "median_ratio": med, "cod": float(100 * np.mean(np.abs(q - med)) / med),
           "prd": float(q.mean() / (e.sum() / r.sum())), "within_10pct": float(np.mean(np.abs(q - 1) <= 0.10 + 1e-9)),
           "median_abs_error": float(np.median(np.abs(q - 1)))}
    out["cod_trimmed"], out["trimmed_share"] = trimmed_cod(q)
    v = vei(e, r)
    out["vei"], out["vei_ok"] = v and v[0], None if v is None else bool(v[1] <= VEI_LIMIT and v[2] >= -VEI_LIMIT)
    out["passes"] = {k: bool(a <= out[k] <= b) for k, (a, b) in LIMITS.items()}
    return out


def psi(reference, current, bins=10):
    """Population stability index. Above 0.25 is usually read as a real shift."""
    a, b = (np.asarray(v, float) for v in (reference, current))
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < bins or not len(b):
        return float("nan")
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    p, q = (np.clip(np.histogram(v, edges)[0] / len(v), 1e-4, None) for v in (a, b))
    return float(np.sum((q - p) * np.log(q / p)))
