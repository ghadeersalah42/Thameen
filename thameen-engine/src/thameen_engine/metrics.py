"""IAAO ratio-study statistics."""
import numpy as np

LIMITS = {"median_ratio": (0.90, 1.10), "cod": (0, 15), "prd": (0.98, 1.03)}
MIN_SAMPLE = 5


def ratio_study(estimated, reference):
    e, r = np.asarray(estimated, float), np.asarray(reference, float)
    if len(e) < MIN_SAMPLE:
        return {"n": len(e), "measurable": False}
    q = e / r
    med = float(np.median(q))
    out = {"n": len(e), "measurable": True, "median_ratio": med, "cod": float(100 * np.mean(np.abs(q - med)) / med),
           "prd": float(q.mean() / (e.sum() / r.sum())), "within_10pct": float(np.mean(np.abs(q - 1) <= 0.10 + 1e-9)),
           "median_abs_error": float(np.median(np.abs(q - 1)))}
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
