"""IAAO accuracy report on the held-out real prices, and drift against the training data."""
import json

import numpy as np
import pandas as pd

from .config import DATABASE_URL, ROOT, TARGET_COVERAGE, USE_NAMES
from .data import add_features, load_test, load_training
from .metrics import IAAO_2026, LIMITS, psi, ratio_study
from .model import Markets, PriceContext
from .train import load_current, subset


def evaluate(url=DATABASE_URL):
    version, models, meta = load_current()
    train, test = load_training(url), load_test(url)
    assert not set(train.id) & set(test.id)
    result, markets = {"version": version, "by_use": {}}, Markets(train)  # training rows only
    for (use, deal), t in test.groupby(["use_type", "deal_type"]):
        name, t = f"{use}_{deal}", t.reset_index(drop=True)
        d, basis = subset(train, use, deal)
        if basis != "real" or name not in models or meta["models"][name]["basis"] != "real":
            result["by_use"][name] = {"n": len(t), "measurable": False, "reason": "no model trained on real prices"}
            continue
        ctx = PriceContext(d, markets)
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


def _standard_2026(by_use):
    """The same held-out prices against the 2026 edition: both its general and its emerging-market limits, and the two weakest points said openly."""
    L = ["## نفس النتايج بنسخة المعيار الجديدة (سبتمبر 2026)", "",
         "[معيار IAAO](https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf) اتحدّث: بقى فيه حد لكل نوع عقار، وحدود منفصلة للأسواق الناشئة (اللي مفيهاش بيانات بيع سابقة موثوقة ومتاحة). "
         "**اعتبار مصر سوق ناشئة قرارنا إحنا مش قرار الوزارة**، والحد العام مكتوب جنبه دايمًا. والمعيار معمول لأسعار بيع فعلية وإحنا بنقيس على أسعار معلنة، فالنجاح هنا مؤشر مش شهادة.", "",
         "| النوع | COD | الحد العام | حد السوق الناشئة | COD من غير القيم الشاذة (نسبتها) | VEI (المطلوب ±10%) |", "|---|---|---|---|---|---|"]

    for name, r in by_use.items():
        if not r["measurable"]:
            continue
        use, deal = name.rsplit("_", 1)
        general, emerging = IAAO_2026[use]
        mark = lambda ok: "العدد أقل من 30، مش حكم" if r["n"] < 30 else "ناجح" if ok else "لسه"
        vei = "—" if r["vei"] is None else f"{r['vei']:+.0f}%: {mark(r['vei_ok'])}"
        L.append(f"| {USE_NAMES[use][0]} {'بيع' if deal == 'sale' else 'إيجار'} | {r['cod']:.1f} ({r['n']} سعر) | {general}: {mark(r['cod'] <= general)} | {emerging}: {mark(r['cod'] <= emerging)} | "
                 f"{r['cod_trimmed']:.1f} ({r['trimmed_share']:.1%}) | {vei} |")
    return L + ["", "القيم الشاذة: برّه 1.5 من المدى الربيعي، وبحد أقصى 10% من العينة. النجاح محسوب على COD الكامل، مش على اللي من غير القيم الشاذة. "
                "VEI بالسالب معناه إن العقار اللي سعره المعلن عالي بيطلع أقل منه، واللي سعره واطي بيطلع أعلى. بيتحسب ناجح لو نطاق الثقة بتاعه لمس ±10%.", ""]


def _advert_check():
    """What checking the adverts against their own words did, old and new model on the same rows (docs/advert_check.json)."""
    f = ROOT / "docs/advert_check.json"
    if not f.exists():
        return []
    L = ["## تأثير مراجعة الإعلانات (28/12/2026)", "",
         "اتشالت الإعلانات اللي **كلامها هي نفسها** بيقول إن السعر مقدم أو تقسيط، أو إن المساحة أو السعر أو النوع غير المكتوب. القاعدة ما بتشوفش تقدير الموديل، واتطبقت على التدريب والاختبار بالتساوي. "
         "فجزء من التحسّن جاي من إن مجموعة الاختبار نفسها بقت أنضف، والجدول بيفصل ده.", "",
         "| النوع | COD الموديل القديم على كل الإعلانات | COD الموديل الجديد على كل الإعلانات | COD القديم على المراجَعة | COD الجديد على المراجَعة | العدد قبل/بعد |", "|---|---|---|---|---|---|"]
    for name, r in json.loads(f.read_text(encoding="utf-8")).items():
        use, deal = name.rsplit("_", 1)
        L.append(f"| {USE_NAMES[use][0]} {'بيع' if deal == 'sale' else 'إيجار'} | " + " | ".join(f"{x['cod']:.1f}" for x in r) + f" | {r[0]['n']} / {r[2]['n']} |")
    return L + [""]


def _prd_check():
    """Whether the high PRD comes from the models or from scattered prices (tools/check_prd.py, training rows only)."""
    f = ROOT / "docs/prd_check.json"
    if not f.exists():
        return []
    c = json.loads(f.read_text(encoding="utf-8"))
    L = [f"## ليه الـ PRD عالي؟ (فحص {c['date']}، موديل `{c['version']}`)", "",
         "الفحص على بيانات التدريب بمراجعة متقاطعة، ومن غير أسعار الاختبار. \"تقدير من غير ميل\" = نفس تقديراتنا، بس الأسعار متولّدة حواليها بنفس تفاوت أسعارنا من غير أي ميل للغالي أو الرخيص. "
         "لو الرقمين قريبين، يبقى الـ PRD جاي من تفاوت الأسعار المعلنة لعقارات متشابهة، مش من ميل في الموديل.", "",
         "| النوع | PRD عندنا | PRD لتقدير من غير ميل (90% من المرات) | السعر ÷ التقدير: أرخص خُمس | أغلى خُمس | لو شدّينا التقديرات ×1.2 |", "|---|---|---|---|---|---|"]
    for name, r in c["by_use"].items():
        use, deal = name.rsplit("_", 1)
        q, (lo, hi), w = r["price_over_estimate"], r["prd_no_lean_range"], r["stretched"]
        L.append(f"| {USE_NAMES[use][0]} {'بيع' if deal == 'sale' else 'إيجار'} ({r['n']}) | {r['prd']:.2f} | {r['prd_no_lean']:.2f} ({lo:.2f} – {hi:.2f}) | {q['cheapest']:.2f} | {q['dearest']:.2f} | "
                 f"PRD {w['prd']:.2f}، وCOD من {r['cod']:.1f} لـ {w['cod']:.1f} |")
    lean = [f"{USE_NAMES[n.rsplit('_', 1)[0]][0]} {'بيع' if n.endswith('sale') else 'إيجار'}: {part} خُمس، سعره المعلن {'أعلى' if v > 1 else 'أقل'} من التقدير بـ{abs(v - 1):.0%}"
            for n, r in c["by_use"].items() for part, v in zip(("أرخص", "أغلى"), r["price_over_estimate"].values()) if abs(v - 1) > 0.05]
    return L + ["", "**ميل حقيقي أكتر من 5%:** " + ("، ".join(lean) if lean else "مفيش") + ".", "", "الترتيب لأخماس هنا **بالتقدير** مش بالسعر المعلن. الـ PRD لسه **مش ناجح** في المعيار، والفحص بيشرح السبب بس. ما شدّيناش التقديرات، لأن ده بيحسّن الـ PRD على الورق "
                "من غير ما يقرّب التقدير من السعر.", ""]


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
    L += checks + ["", *_standard_2026(result["by_use"]), *_prd_check(), *_advert_check(), "أي نوع مش ظاهر في الجدول مالوش ولا سعر حقيقي محجوز، فمفيش دقة نقدر نعلنها ليه.", "",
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
