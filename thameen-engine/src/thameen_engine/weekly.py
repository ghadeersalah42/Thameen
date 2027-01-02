"""Weekly retraining. A new model replaces the one in use only where it is not weaker.

For each use and deal type whose prices changed: fit a new model, then compare it with the old one on the same held-out training
rows. In every fold the old model is fitted on the rows it knew (without the held-out ones) and the new one on all rows, both
with today's area levels, as in use. The test set is never read here: it is only for the accuracy report.

To stop changes before a demo, create an empty file models/FREEZE. retrain.bat still replaces every model without a comparison,
for when a source must be removed or the code changed.
"""
import datetime as dt
import json
import logging
import subprocess
import sys

import joblib
import numpy as np

from .config import DATABASE_URL, LOGS, MODELS, ROOT
from .data import load_training
from .metrics import ratio_study
from .model import Markets, PriceContext, UseModel
from .train import USE_NEARBY, data_hash, fit_all, folds, load_current, save, tasks_of, use

log = logging.getLogger("thameen.engine")
MIN_CHANGE = 0.01  # share of rows added or removed below which a model is left alone
MAX_LOST = 0.10    # more of the known rows gone than this: something is wrong with the data, change nothing
MAX_GONE = 0.05    # more of one model's own rows gone than this: the old model cannot be rebuilt for a fair comparison, so a person decides
WORSE = 1.0        # COD points a new model may lose in one kind of check, when it is at least equal on average


def _old_fold(d, tr, te, known, algorithm, markets):
    a = d.iloc[tr]
    return UseModel(algorithm).fit(a[a.id.isin(known)], calibrate=False, ranges=False, markets=markets).predict_mid(d.iloc[te], PriceContext(a, markets))


def old_cod(d, known, algorithm, ways, markets=None, jobs=1):
    """COD of the old model in each kind of check, on the folds fit_one() gives the new one."""
    out = {}
    for how in ways:
        parts, p = folds(d, how), np.full(len(d), np.nan)
        for (_, te), v in zip(parts, joblib.Parallel(n_jobs=jobs)(joblib.delayed(_old_fold)(d, tr, te, known, algorithm, markets) for tr, te in parts)):
            p[te] = v
        ok = ~np.isnan(p)
        r = ratio_study(p[ok], d.price_per_m2[ok])
        if r["measurable"]:
            out[how] = r["cod"]
    return out


def better(old, new):
    """Not weaker on average, and not clearly weaker in any one kind of check."""
    both = [h for h in old if h in new]
    return bool(both) and sum(new[h] for h in both) <= sum(old[h] for h in both) and all(new[h] <= old[h] + WORSE for h in both)


def run(url=DATABASE_URL, out=MODELS, jobs=4):
    """{"result": unchanged | frozen | stopped | kept | replaced, ...}. Everything but "replaced" leaves the version in use as it was."""
    df, state = load_training(url), out / "weekly.json"
    history = json.loads(state.read_text(encoding="utf-8")) if state.exists() else []
    version, models, meta = load_current(out)
    rec = {"at": dt.datetime.now().isoformat(timespec="seconds"), "data": data_hash(df), "from": version}

    def done(result, **more):
        rec.update(result=result, **more)
        state.write_text(json.dumps([*history, rec][-60:], ensure_ascii=False, indent=1), encoding="utf-8")
        return rec

    if (out / "FREEZE").exists():
        return done("frozen")
    if any(h["data"] == rec["data"] and h["from"] == version and h["result"] in ("kept", "unchanged") for h in history) or version.endswith(rec["data"]):
        return done("unchanged")  # these prices were already compared with this version
    rows = json.loads((out / version / "rows.json").read_text(encoding="utf-8"))
    tasks = [t for t in tasks_of(df) if t[2] == "real"]  # synthetic models only show that the system runs: nothing to improve
    now = {n: set(d.id) for n, d, _ in tasks}
    lost = sum(len(set(r) - now.get(n, set())) for n, r in rows.items()) / sum(map(len, rows.values()))
    if lost > MAX_LOST:
        return done("stopped", lost=round(lost, 3))
    changed = [t for t in tasks if len(now[t[0]] ^ set(rows.get(t[0], ()))) >= MIN_CHANGE * len(t[1])]
    by_hand = [t[0] for t in changed if len(set(rows.get(t[0], ())) - now[t[0]]) > MAX_GONE * len(rows.get(t[0], ()))]
    changed = [t for t in changed if t[0] not in by_hand]
    if by_hand:
        rec["by_hand"] = by_hand
        log.warning("weekly: %s lost too many of their rows to compare fairly; kept, decide by hand", ", ".join(by_hand))
    if not changed:
        return done("unchanged")
    markets, took = Markets(df), {}
    fitted = fit_all(changed, markets, jobs)
    rec["models"] = {}
    for name, d, _ in changed:
        model, info = fitted[name]
        new = {h: r[info["algorithm"]]["cod"] for h, r in info["cv"].items() if r["baseline"]["measurable"]}
        old = old_cod(d, set(rows[name]), meta["models"][name]["algorithm"], info["cv"], markets if name in USE_NEARBY else None, jobs) if name in rows else {}
        ok = better(old, new) if name in rows else info["beats_baseline"]  # the first real model of its kind has no old one to beat
        rec["models"][name] = {"added": len(now[name] - set(rows.get(name, ()))), "removed": len(set(rows.get(name, ())) - now[name]),
                               "old_cod": {h: round(v, 1) for h, v in old.items()}, "new_cod": {h: round(v, 1) for h, v in new.items()}, "replaced": bool(ok)}
        log.info("weekly %s: %s", name, rec["models"][name])
        if ok:
            took[name] = (model, info, sorted(d.id))
    if not took:
        return done("kept")
    models.update({n: t[0] for n, t in took.items()})
    meta["models"].update({n: t[1] for n, t in took.items()})
    rows.update({n: t[2] for n, t in took.items()})
    new = save(models, meta["models"], rows, df, out, note=f"weekly: {', '.join(took)} replaced; every other model is the same object as in {version}")
    use(new, out)
    return done("replaced", to=new)


def refresh_reports():
    """Accuracy report of the new version. Runs apart, so a failure here is seen in the log and changes no model."""
    for cmd in (["tools/check_prd.py"], ["-m", "thameen_engine.evaluate"]):
        subprocess.run([sys.executable, "-W", "ignore", *cmd], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(LOGS / "weekly.log", encoding="utf-8")])
    try:
        r = run()
        log.info("weekly: %s %s", r["result"], r.get("to", r["from"]))
        if r["result"] == "replaced":
            refresh_reports()
            log.info("weekly: accuracy report rewritten; the figures in the report and slides come from the older version %s", r["from"])
    except Exception:
        log.exception("weekly retraining failed; the version in use is the one in models/current.txt")
        sys.exit(1)
    sys.exit(1 if r["result"] == "stopped" else 0)
