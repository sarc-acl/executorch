"""Stock-route predictor from P10: T = 2 M N K / rate_stock(shape) (P10 handoff: used alone, no P8 added).

rate_stock is interpolated over the P10 entries (survey, grid and matched sets, all parameters) of the same kernel
class (1x1 or not): inverse-distance weighting of ln(rate) over the K_NN nearest entries in (ln M, ln N, ln K, ln taps, ln stride,
ln dilation), taps = KH KW, stride and dilation the larger of the two axes.
An entry at distance 0 is returned as is (a measured point). `exclude` drops entries of the given labels, which is
how the survey layers are scored leave-one-out (their own P10 entry and any grid or matched duplicate removed).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

K_NN = 4


def features(s):
    return (math.log(s["M"]), math.log(s["N"]), math.log(s["K"]), math.log(s["kh"] * s["kw"]),
            math.log(max(s["sh"], s["sw"])), math.log(max(s["dh"], s["dw"])))


def p10_label(pid):
    """Survey label of a P10 entry id, e.g. P10.matched.pw-M-1x1_s1x1_... -> 1x1 s1x1 ..."""
    tail = pid.split(".", 2)[2]
    if tail.startswith(("pw-", "c3-")):
        tail = tail.split("-", 2)[2]
    return tail.replace("_", " ")


class Stock:
    def __init__(self, params):
        self.P = params
        self.pts = []
        for x in params.p10_entries():
            params.used.add(x["id"])
            lab = p10_label(x["id"])
            self.pts.append({"id": x["id"], "label": lab, "one": x["kernel"] == "1x1",
                             "f": features(data.parse_label(lab)),
                             "rate": x["value"], "family": x["shader_family"]})

    def rate(self, shape, exclude=()):
        one = shape["kh"] == 1 and shape["kw"] == 1
        f = features(shape)
        cand = [p for p in self.pts if p["one"] == one and p["label"] not in exclude]
        ds = sorted(((math.dist(f, p["f"]), p) for p in cand), key=lambda x: (x[0], x[1]["id"]))[:K_NN]
        if ds[0][0] == 0.0:
            same = [p for d, p in ds if d == 0.0]
            return math.exp(sum(math.log(p["rate"]) for p in same) / len(same)), [p["id"] for p in same]
        w = [1.0 / d for d, _ in ds]
        lr = sum(wi * math.log(p["rate"]) for wi, (_, p) in zip(w, ds)) / sum(w)
        return math.exp(lr), [p["id"] for _, p in ds]

    def predict(self, shape, exclude=()):
        """The stock prediction has one named term, `stock_route`: the P10 route time 2 M N K / rate, the whole route
        interval of the route `auto` takes (P10 handoff: used alone, no P8 added). It equals the total."""
        r, used = self.rate(shape, exclude)
        flop = 2.0 * shape["M"] * shape["N"] * shape["K"]
        t = flop / (r * 1e3)
        return {"total": t, "terms": {"stock_route": t}, "rate_gflops": r, "neighbours": used}
