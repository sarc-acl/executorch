#!/usr/bin/env python3
"""score_v2.py RANKINGS_JSON MEASURED_CSV [SCREEN_CSV]: score rankings against measured times with the SPEC-v2 bars.

RANKINGS_JSON: {method: {label: {"ranking": [{"arm", "pred", ...}] fastest predicted first, "k_adaptive": int (optional)}}}; the stock
route is arm "auto" in the ranking and in the measurements. MEASURED_CSV: label, arm, measured_us (the confirm medians); SCREEN_CSV:
label, arm, measured_us, validation (one round of every eligible arm). The measured value of an arm is its confirm median where it
has one, else its screen round (PM3 scoring plan). Arms refused or failed in the screen are dropped from every ranking.

Per method: per layer the first pick's time over the layer's fastest arm (median, geometric mean), the same in total and by tercile of the
fastest time; first pick within 5 % of the fastest; fastest of the first three within 5 %; first pick slower than stock (and by more
than 2 %); median time error (all priced arms validated in the screen, and the confirmed ones); adaptive shortlist size and hit
rate (it holds an arm within 5 % of the fastest)."""
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict


def load(measured, screen=None):
    conf, scr = defaultdict(dict), defaultdict(dict)
    for r in csv.DictReader(open(measured)):
        conf[r["label"]][r["arm"]] = float(r["measured_us"])
    if screen:
        for r in csv.DictReader(open(screen)):
            if r["validation"] == "PASS" and r["measured_us"]:
                scr[r["label"]][r["arm"]] = float(r["measured_us"])
    return conf, scr


def score(rank, conf, scr, labels=None, tol=0.05, ref="all", class_of=None):
    """ref "all": a layer's fastest arm over its confirm and screen values (M51 PM3); ref "confirmed" (780M port): its fastest
    confirmed arm. class_of(arm) -> group name: adds per-group results keyed by the reference arm's group ("by_reference_class")."""
    labels = labels or sorted(conf)
    per = []
    err_all, err_conf = [], []
    for lab in labels:
        t = dict(scr.get(lab, {}))
        t.update(conf.get(lab, {}))
        if not t:
            continue
        r = [x for x in rank[lab]["ranking"] if x["arm"] in t]
        if not r:
            continue
        best = min(conf[lab].values()) if ref == "confirmed" and conf.get(lab) else min(t.values())
        ref_arm = min((a for a in (conf[lab] if ref == "confirmed" and conf.get(lab) else t)), key=lambda a: t[a])
        first = t[r[0]["arm"]]
        top3 = min(t[x["arm"]] for x in r[:3])
        top2 = min(t[x["arm"]] for x in r[:2])
        top5 = min(t[x["arm"]] for x in r[:5])
        k = rank[lab].get("k_adaptive")
        short = None
        if k:
            sl = [x for x in r][:k]
            short = {"k": k, "hit": min(t[x["arm"]] for x in sl) <= best * (1 + tol)}
        stock = t.get("auto")
        per.append({"label": lab, "best": best, "ref_arm": ref_arm, "first": first, "first_arm": r[0]["arm"], "top3": top3, "top2": top2, "top5": top5,
                    "stock": stock, "short": short, "ratio": first / best, "ratio3": top3 / best, "first3": [x["arm"] for x in r[:3]]})
        for x in r:
            if x["arm"] != "auto":
                e = abs(x["pred"] / t[x["arm"]] - 1)
                err_all.append(e)
                if x["arm"] in conf.get(lab, {}):
                    err_conf.append(e)
    n = len(per)
    if not n:
        return {"layers": 0}
    ratios = [p["ratio"] for p in per]
    out = {"layers": n, "first_median": st.median(ratios), "first_geomean": math.exp(st.mean(math.log(x) for x in ratios)),
           "first_total": sum(p["first"] for p in per) / sum(p["best"] for p in per) - 1,
           "top3_total": sum(p["top3"] for p in per) / sum(p["best"] for p in per) - 1,
           "top2_total": sum(p["top2"] for p in per) / sum(p["best"] for p in per) - 1, "top5_total": sum(p["top5"] for p in per) / sum(p["best"] for p in per) - 1,
           "first_within": sum(p["ratio"] <= 1 + tol for p in per) / n, "top3_within": sum(p["ratio3"] <= 1 + tol for p in per) / n,
           "slower_than_stock": sum(1 for p in per if p["stock"] and p["first"] > p["stock"]),
           "slower_than_stock_2pct": sum(1 for p in per if p["stock"] and p["first"] > 1.02 * p["stock"]),
           "first_is_stock": sum(1 for p in per if p["first_arm"] == "auto"),
           "median_error_all": st.median(err_all) if err_all else None, "within20_all": sum(e <= 0.2 for e in err_all) / len(err_all) if err_all else None,
           "median_error_confirmed": st.median(err_conf) if err_conf else None, "priced_all": len(err_all), "priced_confirmed": len(err_conf)}
    s = [p["short"] for p in per if p["short"]]
    if s:
        out["shortlist_size_median"] = st.median(x["k"] for x in s)
        out["shortlist_size_mean"] = st.mean(x["k"] for x in s)
        out["shortlist_hit_rate"] = sum(x["hit"] for x in s) / len(s)
    order = sorted(per, key=lambda p: p["best"])
    bins = {}
    for i, name in enumerate(("short", "medium", "long")):
        sub = order[i * n // 3:(i + 1) * n // 3] if i < 2 else order[2 * n // 3:]
        if sub:
            bins[name] = {"layers": len(sub), "first_total": sum(p["first"] for p in sub) / sum(p["best"] for p in sub) - 1,
                          "first_median": st.median(p["ratio"] for p in sub), "first_within": sum(p["ratio"] <= 1 + tol for p in sub) / len(sub),
                          "top3_within": sum(p["ratio3"] <= 1 + tol for p in sub) / len(sub)}
    out["by_time_bin"] = bins
    if class_of:
        grp = {}
        for p in per:
            grp.setdefault(class_of(p["ref_arm"]), []).append(p)
        out["by_reference_class"] = {g: {"layers": len(v), "first_within": sum(p["ratio"] <= 1 + tol for p in v) / len(v),
                                         "top3_within": sum(p["ratio3"] <= 1 + tol for p in v) / len(v),
                                         "first_total": sum(p["first"] for p in v) / sum(p["best"] for p in v) - 1} for g, v in sorted(grp.items())}
    out["per_layer"] = per
    return out


def bars(s):
    return {"median_time_error<=15%": s["median_error_all"] is not None and s["median_error_all"] <= 0.15,
            "first_within5>=70%": s["first_within"] >= 0.70, "top3_within5>=85%": s["top3_within"] >= 0.85,
            "never_slower_than_stock": s["slower_than_stock"] == 0}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    R = json.load(open(sys.argv[1]))
    conf, scr = load(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    for m, rank in R.items():
        s = score(rank, conf, scr)
        print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k not in ("per_layer", "by_time_bin")})
        print("  bars", bars(s))
        for b, v in s["by_time_bin"].items():
            print("  ", b, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
