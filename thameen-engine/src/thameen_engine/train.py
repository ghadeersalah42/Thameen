"""Fit every model, choose the algorithm by cross-validation, and save one numbered version."""
import datetime as dt
import hashlib
import json
import logging

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from .config import DATABASE_URL, DEAL_TYPES, LOGS, MIN_REAL_ROWS, MODELS, USE_NEARBY, USE_TYPES
from .data import load_training
from .metrics import ratio_study
from .model import Markets, PriceContext, UseModel, place_key, price_group

log = logging.getLogger("thameen.engine")
ALGORITHMS = ("lightgbm", "xgboost")


def folds(df, how):
    if how == "time":  # train on the older 70%, check on the newer 30%
        cut = df.listing_date.sort_values().iloc[int(len(df) * 0.7)]
        old = (df.listing_date < cut).to_numpy()
        enough = min(old.sum(), (~old).sum()) >= MIN_REAL_ROWS and old.mean() >= 0.5  # adverts read on one day have no older part, and a few old ones from another source are not one
        return [(np.flatnonzero(old), np.flatnonzero(~old))] if enough else []
    groups = {"new_area": df.city, "known_area": price_group(df), "new_notice": df.source_url,
              "new_compound": place_key(df, "compound").fillna(df.city)}[how]
    k = min(5, groups.nunique())
    return list(GroupKFold(k).split(df, groups=groups)) if k > 1 else []


def _predict_fold(df, tr, te, markets=None):
    a, b = df.iloc[tr], df.iloc[te]
    ctx = PriceContext(a, markets)
    return {"baseline": np.exp(ctx.baseline(b.reset_index(drop=True))),
            **{alg: UseModel(alg).fit(a, calibrate=False, ranges=False, markets=markets).predict_mid(b, ctx) for alg in ALGORITHMS}}


def cross_validate(df, how, jobs=1, markets=None):
    """Ratio study of the baseline and both algorithms on rows each model has not seen."""
    preds, parts = {k: np.full(len(df), np.nan) for k in ("baseline", *ALGORITHMS)}, folds(df, how)
    for (_, te), p in zip(parts, joblib.Parallel(n_jobs=jobs)(joblib.delayed(_predict_fold)(df, tr, te, markets) for tr, te in parts)):
        for k, v in p.items():
            preds[k][te] = v
    ok = ~np.isnan(preds["baseline"])
    return {k: ratio_study(p[ok], df.price_per_m2[ok]) for k, p in preds.items()}


def subset(df, use, deal):
    """(rows, basis). Real and synthetic prices are never mixed in one model."""
    d = df[(df.use_type == use) & (df.deal_type == deal)]
    real = d[~d.is_synthetic]
    return (real, "real") if len(real) >= MIN_REAL_ROWS else (d[d.is_synthetic], "synthetic")


def data_hash(df):
    return hashlib.sha1("|".join(sorted(df.id)).encode()).hexdigest()[:8]


def fit_one(name, d, basis, jobs=1, markets=None):
    markets = markets if basis == "real" and name in USE_NEARBY else None
    info = {"basis": basis, "rows": len(d), "first_date": str(d.listing_date.min().date()), "last_date": str(d.listing_date.max().date())}
    if basis == "real":
        adverts = (d.price_basis == "asking").mean() > 0.5  # each advert has its own link, so "new notice" says nothing there
        ways = ("known_area", "new_compound", "time") if adverts else ("known_area", "new_notice", "new_area", "time")
        info["price_basis"] = "asking" if adverts else "gov_offer"
        info["payment_unknown"] = float((d.payment_type == "unknown").mean())
        info["cv"] = {how: cross_validate(d, how, jobs, markets) for how in ways}
        measured = [v for v in info["cv"].values() if v["baseline"]["measurable"]]
        info["algorithm"] = min(ALGORITHMS, key=lambda a: np.mean([v[a]["cod"] for v in measured]))
        info["beats_baseline"] = all(v[info["algorithm"]]["cod"] < v["baseline"]["cod"] for v in measured)
    else:  # synthetic rows only show that the system runs; their accuracy means nothing, so none is computed
        info["algorithm"] = "lightgbm"
    model = UseModel(info["algorithm"]).fit(d, jobs=jobs, markets=markets)
    info["features"] = model.columns
    return name, model, info


def tasks_of(df):
    out = []
    for use in USE_TYPES:
        for deal in DEAL_TYPES:
            d, basis = subset(df, use, deal)
            if len(d) >= 50:
                out.append((f"{use}_{deal}", d.reset_index(drop=True), basis))
    return out


def fit_all(tasks, markets, jobs=4):
    """{name: (model, info)}. Large ones go one at a time with their folds in parallel; the small ones side by side."""
    done = joblib.Parallel(n_jobs=jobs)(joblib.delayed(fit_one)(*t, markets=markets) for t in tasks if len(t[1]) <= 5000)
    return {name: (model, info) for name, model, info in done + [fit_one(*t, jobs=jobs, markets=markets) for t in tasks if len(t[1]) > 5000]}


def save(models, meta, rows, df, out=MODELS, **about):
    """Write a numbered version. It is not in use until use() names it. rows: the ids each real model was fitted on."""
    now = dt.datetime.now()
    version = f"{now:%Y%m%d-%H%M%S}-{data_hash(df)}"
    folder = out / version
    folder.mkdir(parents=True)
    joblib.dump(models, folder / "models.joblib", compress=3)
    (folder / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps({"version": version, "trained_at": now.isoformat(timespec="seconds"), **about,
                                                      "models": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return version


def use(version, out=MODELS):
    """Make a saved version the one in use. Replaces the file in one step, so a reader never sees half a name."""
    tmp = out / "current.tmp"
    tmp.write_text(version, encoding="utf-8")
    tmp.replace(out / "current.txt")


def train(url=DATABASE_URL, out=MODELS, jobs=4):
    df = load_training(url)
    tasks = tasks_of(df)
    done = fit_all(tasks, Markets(df), jobs)
    for name, (_, info) in done.items():
        log.info("%s: %s, %d %s rows", name, info["algorithm"], info["rows"], info["basis"])
    meta = {n: i for n, (_, i) in done.items()}
    version = save({n: m for n, (m, _) in done.items()}, meta, {n: sorted(d.id) for n, d, basis in tasks if basis == "real"}, df, out)
    use(version, out)  # last, so a failed run never becomes current
    return version, meta


def load_current(out=MODELS):
    version = (out / "current.txt").read_text(encoding="utf-8").strip()
    return version, joblib.load(out / version / "models.joblib"), json.loads((out / version / "metadata.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(LOGS / "engine.log", encoding="utf-8")])
    v, m = train()
    log.info("version %s", v)
    for name, i in m.items():
        for how, r in i.get("cv", {}).items():
            for k, s in r.items():
                if s["measurable"]:
                    log.info("%s %s %s: n=%d median %.2f COD %.1f PRD %.2f within10 %.0f%% error %.0f%%", name, how, k, s["n"],
                             s["median_ratio"], s["cod"], s["prd"], 100 * s["within_10pct"], 100 * s["median_abs_error"])
