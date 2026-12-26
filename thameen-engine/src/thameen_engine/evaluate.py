"""IAAO accuracy report on the held-out real prices, and drift against the training data."""
import json

import numpy as np
import pandas as pd

from .config import DATABASE_URL, ROOT, TARGET_COVERAGE, USE_NAMES
from .data import add_features, load_test, load_training
from .metrics import LIMITS, psi, ratio_study
from .model import PriceContext
from .train import load_current, subset


def evaluate(url=DATABASE_URL):
    version, models, meta = load_current()
    train, test = load_training(url), load_test(url)
    assert not set(train.id) & set(test.id)
    result = {"version": version, "by_use": {}}
    for (use, deal), t in test.groupby(["use_type", "deal_type"]):
        name, t = f"{use}_{deal}", t.reset_index(drop=True)
        d, basis = subset(train, use, deal)
        if basis != "real" or name not in models or meta["models"][name]["basis"] != "real":
            result["by_use"][name] = {"n": len(t), "measurable": False, "reason": "no model trained on real prices"}
            continue
        ctx = PriceContext(d)
        p = models[name].predict(t, ctx)
        r = ratio_study(p.mid, t.price_per_m2)
        r["baseline"] = ratio_study(np.exp(ctx.baseline(t)), t.price_per_m2)
        r["coverage"] = float(((t.price_per_m2 >= p.low) & (t.price_per_m2 <= p.high)).mean())
        r["median_width"] = float(((p.high - p.low) / p.mid).median())
        result["by_use"][name] = r
    return result, meta


def drift(url=DATABASE_URL):
    """PSI of the newest 30 days against earlier rows, for each model trained on real prices."""
    _, _, meta = load_current()
    df, out = load_training(url), {}
    for name, info in meta["models"].items():
        if info["basis"] != "real":
            continue
        d, _ = subset(df, *name.rsplit("_", 1))
        new = (d.listing_date > d.listing_date.max() - pd.Timedelta(days=30)).to_numpy()
        _, f = add_features(d)
        f["log_price"] = np.log(d.price_per_m2.to_numpy())
        v = {c: psi(f[c][~new], f[c][new]) for c in ("log_area", "log_price", "km_cairo")}
        out[name] = {"new_rows": int(new.sum()), "psi": v, "retrain": bool(max((x for x in v.values() if x == x), default=0) > 0.25)}
    return out


def report(result, meta):
    f = lambda s, k, pct=False: "—" if not s.get("measurable") else f"{100 * s[k]:.0f}%" if pct else f"{s[k]:.2f}"
    L = ["# تقرير الدقة بمعايير IAAO", "", f"إصدار الموديل: `{result['version']}`", "",
         "المقارنة على أسعار محجوزة ما دخلتش التدريب. الأراضي: أسعار طرح حكومي في الأغلب. باقي الأنواع: **أسعار معلنة في إعلانات**، مش أسعار بيع نهائية، فالدقة هنا معناها القرب من السعر المعلن مش من القيمة السوقية الفعلية.", "",
         "## مجموعة الاختبار", "", "| النوع | العدد | Median Ratio | COD | PRD | جوه ±10% | وسيط الخطأ | تغطية النطاق |", "|---|---|---|---|---|---|---|---|",
         f"| المطلوب | | {LIMITS['median_ratio'][0]:.2f} – {LIMITS['median_ratio'][1]:.2f} | ≤ {LIMITS['cod'][1]} | {LIMITS['prd'][0]} – {LIMITS['prd'][1]} | | | {TARGET_COVERAGE:.0%} |"]
    checks = []
    for name, r in result["by_use"].items():
        use, deal = name.rsplit("_", 1)
        label = USE_NAMES[use][0] + (" بيع" if deal == "sale" else " إيجار")
        if not r["measurable"]:
            L.append(f"| {label} | {r['n']} | غير قابل للقياس | | | | | |")
            continue
        for who, s in ((label, r), (label + " (baseline: وسيط المنطقة أو الكمبوند)", r["baseline"])):
            L.append(f"| {who} | {s['n']} | {f(s, 'median_ratio')} | {f(s, 'cod')} | {f(s, 'prd')} | {f(s, 'within_10pct', True)} | "
                     f"{f(s, 'median_abs_error', True)} | {format(s['coverage'], '.0%') if 'coverage' in s else ''} |")
        ok = r["passes"]
        checks += ["", f"{label}: " + "، ".join(f"{k} {'ناجح' if v else 'لسه'}" for k, v in (("Median Ratio", ok["median_ratio"]), ("COD", ok["cod"]), ("PRD", ok["prd"]))) + "."]
    L += checks + ["", "أي نوع مش ظاهر في الجدول مالوش ولا سعر حقيقي محجوز، فمفيش دقة نقدر نعلنها ليه.", "",
          "## المراجعة المتقاطعة على بيانات التدريب", "", "| الموديل | الطريقة | الـ baseline COD | الموديل COD | الموديل Median | وسيط الخطأ |", "|---|---|---|---|---|---|"]
    names = {"known_area": "منطقة معروفة", "new_notice": "إعلان جديد بالكامل", "new_area": "مدينة جديدة بالكامل", "new_compound": "كمبوند جديد بالكامل", "time": "القديم يتوقع الأحدث"}
    for name, i in meta["models"].items():
        for how, r in i.get("cv", {}).items():
            m, b = r[i["algorithm"]], r["baseline"]
            if m["measurable"]:
                L.append(f"| {name} ({i['algorithm']}) | {names[how]} | {b['cod']:.1f} | {m['cod']:.1f} | {m['median_ratio']:.2f} | {m['median_abs_error']:.0%} |")
    synth = [n for n, i in meta["models"].items() if i["basis"] == "synthetic"]
    L += ["", "## موديلات تجريبية بس", "", "الموديلات دي متدربة على بيانات مولّدة لاختبار النظام، ومالهاش دقة معلنة: " + "، ".join(f"`{n}`" for n in synth) + "."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res, meta = evaluate()
    res["drift"] = drift()
    (ROOT / "docs/ACCURACY_REPORT.md").write_text(report(res, meta), encoding="utf-8")
    (ROOT / "docs/accuracy.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
