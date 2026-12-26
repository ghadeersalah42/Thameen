"""Daily pipeline: read every input, clean, and rebuild the tables in one transaction."""
import argparse
import datetime as dt
import logging

import pandas as pd
from sqlalchemy import select

from . import clean as cl
from . import db, openaq, synthetic
from .config import DATABASE_URL, OSM_PBF, PROCESSED, ROOT, TEST
from .places import REF, Places

log = logging.getLogger("thameen")
INBOX = ROOT / "data" / "inbox"


def read_inputs(places, today, n_synthetic, inbox=INBOX):
    frames = [cl.standardize_columns(pd.read_csv(REF / "gov_offers.csv", encoding="utf-8-sig"))]
    for f in sorted(inbox.glob("*")):
        if f.name.startswith(("_", "~")) or f.suffix.lower() not in (".csv", ".xlsx"):
            continue
        df = pd.read_csv(f, dtype=str, encoding="utf-8-sig") if f.suffix.lower() == ".csv" else pd.read_excel(f, dtype=str)
        df = cl.standardize_columns(df)
        df["is_synthetic"] = False  # a file dropped in the inbox is never synthetic
        frames.append(df)
        log.info("inbox %s: %d rows", f.name, len(df))
    if n_synthetic:
        frames.append(cl.standardize_columns(synthetic.generate(places, n_synthetic)))
    return pd.concat(frames, ignore_index=True)


def _records(df, table):
    df = df.reindex(columns=[c.name for c in table.columns if c.name in df.columns])
    for c in table.columns:
        if c.name in df and c.type.python_type in (dt.date, dt.datetime):
            s = pd.to_datetime(df[c.name])
            df[c.name] = s.dt.date if c.type.python_type is dt.date else pd.Series(list(s.dt.to_pydatetime()), df.index, dtype=object)
    df = df.astype(object)
    out = df.where(df.notna(), None).to_dict("records")
    ints = [c.name for c in table.columns if c.type.python_type is int and c.name in df]
    for r in out:
        for k in ints:
            r[k] = None if r[k] is None else int(r[k])
    return out


def _ref(name, **kw):
    return pd.read_csv(REF / name, encoding="utf-8-sig", **kw)


def run(url=DATABASE_URL, n_synthetic=6000, today=None, inbox=INBOX, out=PROCESSED, test_dir=TEST):
    started = dt.datetime.now()
    today = pd.Timestamp(today or dt.date.today())
    out.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    places, rates = Places(), _ref("interest_rates.csv", parse_dates=["valid_from"])
    raw = read_inputs(places, today, n_synthetic, inbox)
    df, bad = cl.clean(raw, places, rates, cl.load_sources(), today)
    dup = cl.find_duplicates(df)
    df = cl.mark_test_set(cl.add_quality_flags(df[~df.id.isin(dup)].copy()))

    engine = db.init_db(url)
    t = db.listings
    with engine.begin() as c:  # all or nothing: readers never see a half-built table
        seen = dict(c.execute(select(t.c.id, t.c.first_seen_at)).all())
        df["first_seen_at"] = [seen.get(i, started) for i in df.id]
        for table, frame in ((t, df), (db.gov_property_files, synthetic.government_files(df)),
                             (db.price_ranges, _ref("price_ranges.csv")), (db.gov_rents, _ref("gov_rents.csv")),
                             (db.interest_rates, rates), (db.housing_indicators, _ref("housing_indicators.csv")),
                             (db.governorates, _ref("governorates.csv"))):
            c.execute(table.delete())
            rows = _records(frame, table)
            if rows:
                c.execute(table.insert(), rows)
        ids = set(df.id)
        stats = {"rows_in": len(raw), "rows_rejected": len(bad), "rows_duplicate": len(dup),
                 "rows_flagged": int((df.quality_flag != "").sum()), "rows_new": len(ids - set(seen)),
                 "rows_removed": len(set(seen) - ids), "rows_total": len(df)}
        c.execute(db.pipeline_runs.insert().values(started_at=started, finished_at=dt.datetime.now(), **stats))
    engine.dispose()
    df[~df.is_test].to_csv(out / "listings_train.csv", index=False, encoding="utf-8-sig")
    df[df.is_test].to_csv(test_dir / "known_values.csv", index=False, encoding="utf-8-sig")
    bad.to_csv(out / "rejected.csv", index=False, encoding="utf-8-sig")
    log.info("done %s", stats)
    return stats


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", type=int, default=6000, help="number of synthetic rows, 0 for real data only")
    a.add_argument("--osm", action="store_true", help="re-extract the OpenStreetMap file")
    args = a.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(ROOT / "logs" / "pipeline.log", encoding="utf-8")])
    if args.osm or not (PROCESSED / "osm_places.parquet").exists():
        from .osm import extract
        extract(OSM_PBF)
    try:
        aq = openaq.fetch()
        log.info("openaq: %s", "skipped, no OPENAQ_API_KEY" if aq is None else f"{len(aq)} readings")
    except Exception:
        log.exception("openaq failed; continuing without it")
    run(n_synthetic=args.synthetic)


if __name__ == "__main__":
    main()
