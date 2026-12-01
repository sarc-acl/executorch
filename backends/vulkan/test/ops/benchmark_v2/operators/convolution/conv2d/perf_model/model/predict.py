#!/usr/bin/env python3
"""predict.py "LABEL" [FORM...]: the second model's predicted GPU time (us) of one convolution layer for the stock
route and for every form it can price (or only the forms named), fastest first, with the time of each term.

    predict.py "3x3 s1x1 p1x1 d1x1 256-256 28x28"
    predict.py "1x1 s1x1 p0x0 d1x1 1024-512 28x28" amd_t64x64_f32_alc_af_sd amd_t128x128_f32_alc_af

LABEL is "KHxKW sSHxSW pPHxPW dDHxDW CIN-COUT HxW". Parameters: params/*-<PERF_MODEL_DEVICE>.json (default 780m).
The first three lines of the ranking are the shortlist to time (README: the model is used to nominate, not to decide).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import eligible  # noqa: E402
import model as cm  # noqa: E402
import model2  # noqa: E402
import params as params_mod  # noqa: E402
import props as props_mod  # noqa: E402
import stock as stock_mod  # noqa: E402

TERMS = ("setup", "fetch", "matrix", "store", "loop", "drain", "start", "merge", "gather")


def setup():
    P = params_mod.default()
    return stock_mod.Stock(P), props_mod.load_props(), model2.Model2(model2.load_params(), cm.Model(P), cm.geometry)


def predict_layer(label, arms=None, state=None):
    """[(form, prediction)] sorted by predicted time; form "auto" is the stock route. Forms that are not eligible on
    the layer, have no compile statistics or belong to an uncalibrated family are left out."""
    St, props, M2 = state or setup()
    s = data.parse_label(label)
    out = [("auto", {"total": St.predict(s)["total"], "terms": {}})]
    measured = M2.p.get("capacity_by_form") or {}
    for a in arms or sorted(props):
        if a not in props or not (props[a].get("aco") or a in measured) or not eligible.eligible(s, props[a])[0]:
            continue
        p = M2.predict(s, a, props[a], props_mod.aco_for(props, a, label))
        if p["total"] is not None:
            out.append((a, p))
    return sorted(out, key=lambda x: (x[1]["total"], x[0]))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = predict_layer(sys.argv[1], sys.argv[2:] or None)
    print(f"{'form':40s} {'us':>9s}  " + " ".join(f"{t:>7s}" for t in TERMS) + "  capacity groups")
    for a, p in rows:
        t = p.get("terms") or {}
        print(f"{a:40s} {p['total']:9.2f}  " + " ".join(f"{t.get(k, 0.0):7.2f}" for k in TERMS)
              + (f"  {p['capacity']:8d} {p['G']:6d}" if t else "  (stock route, measured rates of similar layers)"))
