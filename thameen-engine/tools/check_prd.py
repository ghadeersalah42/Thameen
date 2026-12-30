"""Is the high PRD a fault of the models, or of prices that differ for equal properties? Training rows only, whole price groups held out.

For each model: (1) the median real price over the estimate, for the cheapest and the dearest fifth BY ESTIMATE; near 1 means no lean.
(2) The PRD that an estimate without any lean would get on prices as scattered as ours: each price is redrawn as the estimate times
the residual of a row with a similar estimate. (3) What stretching the estimates by 1.2 would do to PRD and COD.
Writes docs/prd_check.json, read by evaluate.py. Takes about two minutes: python -W ignore tools/check_prd.py
"""
import datetime as dt
import json

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from thameen_engine.config import ROOT
from thameen_engine.data import load_training
from thameen_engine.metrics import ratio_study
from thameen_engine.model import Markets, PriceContext, UseModel, price_group
from thameen_engine.train import load_current, subset

MIN_ROWS = 300  # fewer than this and a fifth of the rows says little


def predict(name, d, algorithm, tr, te, markets):
    a, b = (d.iloc[i].reset_index(drop=True) for i in (tr, te))
    return name, te, UseModel(algorithm).fit(a, calibrate=False, ranges=False, markets=markets).predict_mid(b, PriceContext(a, markets))


def check(log_est, log_price, draws=100):
    rng, e = np.random.default_rng(0), log_price - log_est
    order = np.argsort(log_est, kind="stable")
    fifths, tenths, prds = np.array_split(order, 5), np.array_split(order, 10), []
    for _ in range(draws):
        t = np.empty(len(e))
        for k in tenths:
            t[k] = log_est[k] + rng.choice(e[k] - np.median(e[k]), len(k))
        prds.append(ratio_study(np.exp(log_est), np.exp(t))["prd"])
    mid = np.median(log_est)
    now, wide = (ratio_study(np.exp(mid + b * (log_est - mid)), np.exp(log_price)) for b in (1, 1.2))
    return {"n": len(e), "prd": now["prd"], "cod": now["cod"], "prd_no_lean": float(np.mean(prds)),
            "prd_no_lean_range": [float(np.quantile(prds, q)) for q in (0.05, 0.95)],
            "price_over_estimate": {"cheapest": float(np.exp(np.median(e[fifths[0]]))), "dearest": float(np.exp(np.median(e[fifths[-1]])))},
            "stretched": {"prd": wide["prd"], "cod": wide["cod"]}}


if __name__ == "__main__":
    version, models, meta = load_current()
    df, data, jobs = load_training(), {}, []
    markets = Markets(df)
    for name, i in meta["models"].items():
        d = subset(df, *name.rsplit("_", 1))[0].reset_index(drop=True)
        if i["basis"] == "real" and len(d) >= MIN_ROWS:
            data[name] = d
            jobs += [(name, d, i["algorithm"], tr, te, markets if any(c.startswith("near_") for c in models[name].columns) else None) for tr, te in GroupKFold(5).split(d, groups=price_group(d))]
    est = {n: np.zeros(len(d)) for n, d in data.items()}
    for name, te, p in joblib.Parallel(4)(joblib.delayed(predict)(*j) for j in sorted(jobs, key=lambda j: -len(j[1]))):
        est[name][te] = p
    out = {"version": version, "date": dt.date.today().isoformat(),
           "by_use": {n: check(np.log(est[n]), np.log(d.price_per_m2.to_numpy())) for n, d in data.items()}}
    (ROOT / "docs/prd_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
