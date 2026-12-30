"""One hedonic model per use type and deal type: price level, range and explanation.

Target: log(price per m2). Price-derived features (area level, last 30 days, activity level) never
use the row itself or anything in the same tenth of the data, so no row sees its own answer. Leaving out
only the row is not enough: "everyone else's average" then moves against the row's own price, and trees
learn to read the answer backwards from it.
"""
import functools
import zlib

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree
from xgboost import XGBRegressor

from .config import MIN_STATED, TARGET_COVERAGE
from .data import EARTH_KM, add_features

SHRINK = 2.0  # an area level built from n prices gets weight n / (n + SHRINK)
WINDOW = pd.Timedelta(days=30)
PARTS = 10  # training rows get area levels computed without their own tenth


def price_group(df):
    """Rows that must stay together: plots of one city at one price, or adverts of one kind of unit in one compound."""
    g = df.city + "|" + df.price_per_m2.round().astype(int).astype(str)
    if "price_basis" in df and "compound" in df:
        cols = ["city", "district", "compound", "subtype", "rooms", "area_m2"]
        parts = df[cols].astype(object).fillna("").astype(str)
        unit = pd.Series(["|".join(r) for r in parts.itertuples(index=False)], df.index, dtype=object)
        g = g.where(df.price_basis != "asking", unit)
    return g


def place_key(d, column):
    """City plus district or compound; None where it is unknown."""
    v = d[column] if column in d else pd.Series(None, d.index, dtype=object)
    return (d.city + "|" + v.astype(object).astype(str).str.casefold().str.strip()).where(v.notna(), None)


def _day(dates):
    return (pd.DatetimeIndex(dates) - pd.Timestamp("2000-01-01")).days.to_numpy()


class _Sums:
    """Sum and count of a value per key within a range of days."""
    BIG = 100_000

    def __init__(self, keys, days, values):
        codes, self.index = pd.factorize(pd.Series(keys, dtype=object))
        ok = codes >= 0
        at = codes[ok].astype(np.int64) * self.BIG + days[ok]
        order = np.argsort(at, kind="stable")
        self.at, self.total = at[order], np.r_[0.0, np.cumsum(np.asarray(values)[ok][order])]

    def __call__(self, keys, first, last):
        base = self.index.get_indexer(pd.Series(keys, dtype=object)).astype(np.int64)
        lo, hi = np.searchsorted(self.at, base * self.BIG + first, "left"), np.searchsorted(self.at, base * self.BIG + last, "right")
        n = np.where(base >= 0, hi - lo, 0)
        return np.where(n > 0, self.total[hi] - self.total[lo], 0.0), n


class Markets:
    """Price level of the other markets around a point: what homes cost around a shop, or offices around a plot.

    A market never sees its own rows here, so no price can reach its own estimate. Each point counts once per market, with a little
    more weight for more adverts, so one big compound does not fill the neighbourhood.
    """
    NAMES = ("residential_sale", "residential_rent", "office_sale", "office_rent", "commercial_sale", "commercial_rent")
    NEAREST, SCALE_KM, REACH_KM = 30, 1.0, 15.0

    def __init__(self, df):
        self.trees = {}
        real = df[~df.is_synthetic & df.lat.notna() & df.lon.notna()]
        for name in self.NAMES:
            use, deal = name.split("_")
            d = real[(real.use_type == use) & (real.deal_type == deal)]
            if len(d) < self.NEAREST:
                continue
            y = np.log(d.price_per_m2)
            level = y - y.groupby(d.subtype.fillna("")).transform("median")
            p = level.groupby([d.lat.round(4), d.lon.round(4)]).agg(["median", "size"]).reset_index()
            self.trees[name] = BallTree(np.radians(p.iloc[:, :2].to_numpy()), metric="haversine"), p["median"].to_numpy(), np.sqrt(np.minimum(p["size"].to_numpy(), 20))

    def features(self, d, own):
        out, known = {}, (d.lat.notna() & d.lon.notna()).to_numpy()
        at = np.radians(d.loc[known, ["lat", "lon"]].to_numpy(dtype=float))
        for name in self.NAMES:
            if name == own:
                continue
            level, near = np.full(len(d), np.nan), np.full(len(d), np.nan)
            if name in self.trees and len(at):
                tree, value, votes = self.trees[name]
                far, i = tree.query(at, k=min(self.NEAREST, len(value)))
                far = far * EARTH_KM
                w = np.exp(-far / self.SCALE_KM) * votes[i]
                level[known] = np.where(far[:, 0] <= self.REACH_KM, np.average(value[i], axis=1, weights=w + 1e-12), np.nan)
                near[known] = np.log1p(w.sum(axis=1))
            out[f"near_{name}"], out[f"near_n_{name}"] = level, near
        return pd.DataFrame(out, index=d.index)


class PriceContext:
    """Area and activity price levels from the rows currently in the database."""

    def __init__(self, df, markets=None):
        self.df, self.markets = df.reset_index(drop=True), markets
        self.name = f"{df.use_type.iloc[0]}_{df.deal_type.iloc[0]}" if markets else None
        y = np.log(self.df.price_per_m2)
        self.global_level = float(y.median())
        self.key = self.df.subtype.fillna("")
        g = y.groupby(self.key)
        self.activity = g.median()[g.size() >= 3]
        self.resid = (y - self.key.map(self.activity).fillna(self.global_level)).to_numpy()
        self.day = _day(self.df.listing_date)
        self.part = price_group(self.df).map(lambda k: str(zlib.crc32(k.encode()) % PARTS))  # whole price groups share a part
        # district and compound levels only where the prices are adverts that name them
        self.local = "compound" in self.df and self.df.compound.notna().mean() > 0.5
        self.places = {"zone": self.df.city}
        if self.local:
            self.places |= {c: place_key(self.df, c) for c in ("district", "compound")}

    @functools.lru_cache(maxsize=None)
    def _sums(self, place):
        return _Sums(self.places[place], self.day, self.resid)

    @functools.cached_property
    def own_features(self):
        """Price features of the context's own rows, as in training: no row sees its own price."""
        return self.features(self.df, own=True)

    def activity_level(self, d):
        return d.subtype.fillna("").map(self.activity).fillna(self.global_level).to_numpy()

    def features(self, d, own=False):
        """own=True: d is the frame this context was built from, so leave each row's part out."""
        day, start = _day(d.listing_date), np.zeros(len(d), dtype=np.int64)
        keys = {"zone": d.city, **({c: place_key(d, c) for c in ("district", "compound")} if self.local else {})}

        def level(place, first, last):
            total, n = self._sums(place)(keys[place], first, last)
            if own:
                same = keys[place] + "|" + self.part  # stays unknown where the place is unknown
                t0, n0 = _Sums(same, self.day, self.resid)(same, first, last)
                total, n = np.where(n > n0, total - t0, 0.0), n - n0
            return total, n

        end = start + _Sums.BIG - 1
        total, n = level("zone", start, end)
        out = {"zone_level": total / (n + SHRINK)}
        total, n = level("zone", day - WINDOW.days, day)
        out["zone_30d"] = np.where(n > 0, total / (n + SHRINK), np.nan)
        out["activity_level"] = self.activity_level(d)
        parent = out["zone_level"]
        for place in ("district", "compound") if self.local else ():  # each level leans on the wider one when prices are few
            total, n = level(place, start, end)
            parent = out[f"{place}_level"] = (total + SHRINK * parent) / (n + SHRINK)
        out = pd.DataFrame(out, index=d.index)
        return out if self.markets is None else pd.concat([out, self.markets.features(d, self.name)], axis=1)

    def baseline(self, d):
        """The simple rule to beat: median price per m2 of the area (all areas if the area is new)."""
        y = np.log(self.df.price_per_m2)
        out = d.city.map(y.groupby(self.df.city).median()).fillna(self.global_level)
        if self.local:  # for adverts the rule to beat is the median of the same compound
            out = place_key(d, "compound").map(y.groupby(self.places["compound"]).median()).fillna(out)
        return out.to_numpy()


def _params(n):
    if n < 600:
        return dict(leaves=7, min_rows=8, depth=3, trees=250)
    return dict(leaves=63, min_rows=20, depth=7, trees=500) if n > 5000 else dict(leaves=31, min_rows=20, depth=5, trees=400)


def make(algorithm, n, objective=None):
    p = _params(n)
    if algorithm == "lightgbm":
        kw = {} if objective is None else {"objective": "quantile", "alpha": objective}
        return LGBMRegressor(n_estimators=p["trees"], learning_rate=0.03, num_leaves=p["leaves"], min_child_samples=p["min_rows"],
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=3, random_state=0, n_jobs=2,
                             verbose=-1, **kw)
    return XGBRegressor(n_estimators=p["trees"], learning_rate=0.03, max_depth=p["depth"], min_child_weight=4, subsample=0.8,
                        colsample_bytree=0.6, reg_lambda=3, random_state=0, n_jobs=2)


def conformal_shift(scores, coverage=TARGET_COVERAGE):
    """How much to widen (or narrow) the quantile range so that it covers the target share."""
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * coverage) / n), method="higher"))


def _calibration_scores(algorithm, df, tr, cal, markets=None):
    """How far each held-out price falls outside the range of a model that never saw it."""
    m = UseModel(algorithm).fit(df.iloc[tr], calibrate=False, markets=markets)
    lo, hi = m._quantiles(df.iloc[cal], PriceContext(df.iloc[tr], markets))
    t = np.log(df.price_per_m2.iloc[cal].to_numpy())
    return np.maximum(lo - t, t - hi)


class UseModel:
    def __init__(self, algorithm="lightgbm"):
        self.algorithm = algorithm

    def _x(self, d, f, ctx, own=False):
        return pd.concat([f, ctx.features(d, own)], axis=1)[self.columns]

    def fit(self, df, calibrate=True, ranges=True, jobs=1, markets=None):
        d, f = add_features(df)
        ctx, y = PriceContext(d, markets), np.log(d.price_per_m2)
        full = pd.concat([f, ctx.features(d, own=True)], axis=1)
        rare = {c for c in ("floor", "finishing", "view", "building_age", "outdoor") if full[c].notna().mean() <= MIN_STATED}
        self.columns = [c for c in full.columns if c not in rare and full[c].nunique(dropna=True) > 1]
        x, n = full[self.columns], len(d)
        self.cities = set(d.city)
        self.mid = make(self.algorithm, n).fit(x, y)
        self.shift = {"known": 0.0, "new": 0.0}
        if not ranges:
            return self
        self.lo, self.hi = (make("lightgbm", n, a).fit(x, y) for a in (0.10, 0.90))
        if calibrate:
            for name, groups in (("known", price_group(d)), ("new", d.city)):
                scores = np.full(n, np.nan)
                parts = list(GroupKFold(5).split(d, groups=groups))
                for (_, cal), s in zip(parts, joblib.Parallel(n_jobs=jobs)(
                        joblib.delayed(_calibration_scores)(self.algorithm, df, tr, cal, markets) for tr, cal in parts)):
                    scores[cal] = s
                self.shift[name] = conformal_shift(scores)
        return self

    def _quantiles(self, df, ctx):
        d, f = add_features(df)
        x = self._x(d, f, ctx)
        lo, hi = self.lo.predict(x), self.hi.predict(x)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def predict_mid(self, df, ctx):
        d, f = add_features(df)
        return np.exp(self.mid.predict(self._x(d, f, ctx)))

    def predict(self, df, ctx):
        """Price per m2: low, mid, high."""
        d, f = add_features(df)
        mid = self.mid.predict(self._x(d, f, ctx))
        lo, hi = self._quantiles(df, ctx)
        s = d.city.map(lambda c: self.shift["known" if c in self.cities else "new"]).to_numpy()
        return pd.DataFrame({"low": np.exp(np.minimum(lo - s, mid)), "mid": np.exp(mid), "high": np.exp(np.maximum(hi + s, mid))},
                            index=df.index)

    def predict_known(self, ids, ctx):
        """Expected price per m2 of rows already in the context, by id, without their own price in the area levels."""
        rows = ctx.df[ctx.df.id.isin(ids)]
        d, f = add_features(rows)
        x = pd.concat([f, ctx.own_features.loc[rows.index].set_axis(f.index)], axis=1)[self.columns]
        return dict(zip(d.id, np.exp(self.mid.predict(x))))

    def explain(self, df, ctx):
        """SHAP values on the log scale, one row per property."""
        d, f = add_features(df)
        x = self._x(d, f, ctx)
        if not hasattr(self, "_explainer"):  # reading the trees takes seconds, so do it once per process
            self._explainer = shap.TreeExplainer(self.mid)
        v = np.asarray(self._explainer.shap_values(x))
        return pd.DataFrame(v, columns=self.columns, index=df.index), x.set_index(df.index)
