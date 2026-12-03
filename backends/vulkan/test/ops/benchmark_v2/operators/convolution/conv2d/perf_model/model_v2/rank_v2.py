#!/usr/bin/env python3
"""rank_v2.py: the v2 ranking of a layer, a confidence range for every prediction, and the adaptive shortlist.

    rank_v2.py "LABEL"     the eligible forms (eligible_v2) and the stock route, fastest predicted first, with the range

Range: the prediction times exp(+-z sigma), sigma the spread of the cross-validated log errors of the prediction's (time bin, form class)
(`noise` block of the parameter file; the bin of the predicted time, the class from the form's tile area and variant). The stock route
is priced by the kit's stock predictor (measured stock rates of similar layers) with its own sigma.
Adaptive shortlist: the smallest k such that every candidate beyond the first k has a lower bound above the first pick's upper bound,
that is, cannot beat the first pick within the range."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible_v2  # noqa: E402
import model2  # noqa: E402
import model_v2 as mv  # noqa: E402


def form_class(f):
    area = f["m"] * f["n"]
    size = "small" if area <= 1024 else "medium" if area <= 4096 else "large"
    kind = "sk" if f["k_slices"] > 1 else "i2c" if f["route"] == "i2c" else "plain"
    return f"{size}-{kind}"


def sigma_of(noise, t_us, cls):
    edges = noise["bin_edges_us"]
    b = sum(t_us > e for e in edges)
    for key in (f"{cls}|{b}", f"*|{b}"):
        if key in noise["sigma"]:
            return noise["sigma"][key]
    return noise["default"]


class MeasuredStock:
    """Stock route (arm `auto`) priced by its own measured time where the layer has one (stock is timed, not modelled), else by the fallback."""

    def __init__(self, auto_times, fallback=None):
        self.t, self.fb = auto_times or {}, fallback

    def predict(self, shape):
        lab = shape["label"]
        if lab in self.t:
            return {"total": self.t[lab], "measured": True}
        return {**self.fb.predict(shape), "measured": False}


def rank(label, model, stock, props, noise, z, lim=None, stock_sigma=0.25):
    """[{arm, pred, sigma, lo, hi}] sorted by predicted time. `stock` is a kit Stock predictor (or None: no stock arm)."""
    s = data.parse_label(label)
    lim = lim or eligible_v2.limits()
    out = []
    for a in eligible_v2.eligible_forms(s, props, lim):
        p = model.predict(s, a, model2.family_of(a))["total"]
        sg = sigma_of(noise, p, form_class(props[a]))
        out.append({"arm": a, "pred": p, "sigma": sg})
    if stock is not None:
        sp = stock.predict(s)
        out.append({"arm": "auto", "pred": sp["total"], "sigma": noise.get("stock_measured_sigma", 0.05) if sp.get("measured") else stock_sigma})
    for x in out:
        x["lo"], x["hi"] = x["pred"] * math.exp(-z * x["sigma"]), x["pred"] * math.exp(z * x["sigma"])
    return sorted(out, key=lambda x: (x["pred"], x["arm"]))


def adaptive_k(ranked):
    """Smallest k such that no candidate beyond the first k can beat the first pick within the range."""
    if not ranked:
        return 0
    hi = ranked[0]["hi"]
    k = 1
    for i, x in enumerate(ranked[1:], start=2):
        if x["lo"] <= hi:
            k = i
    return k


if __name__ == "__main__":
    sys.exit(__doc__)
