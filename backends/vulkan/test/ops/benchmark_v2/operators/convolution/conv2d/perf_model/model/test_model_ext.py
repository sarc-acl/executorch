#!/usr/bin/env python3
"""Unit tests of model_ext.py on hand-computed cases: the made-up laws and form of test_model2.py, one extended term at a time."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import model as cm_model  # noqa: E402
import model_ext  # noqa: E402


class FakeCM:
    def __init__(self, cap):
        self.cap = cap

    def capacity(self, form, vgprs, lds):
        return self.cap, "test"


def law(a, b=0.0):
    return {"a": a, "b": b, "established": True}


class t2:  # the laws and form of test_model2.py
    FakeCM = FakeCM
    P = {"conversion": {"ns_per_cycle": 0.5}, "start_us_per_dispatch": 2.0, "merge": {"ns_per_texel": 0.1}, "gather": {"ns_per_texel": 0.2},
         "families": {"amd_t16x32_f16_alc": {"laws": {"setup": law(100.0), "fetch.pw": law(50.0, 10.0), "fetch.i2c": law(30.0), "matrix": law(40.0),
                                                       "store": law(20.0), "loop": law(10.0), "drain.plain": law(200.0)}}}}
    FORM = {"m": 16, "n": 32, "k": 32, "k_slices": 1, "route": "pw", "sg_drain": False, "mma_per_sg": [1, 2], "subgroups": 1,
            "drain_passes": 1, "acc_bytes": 2, "aligned": True, "clamp_n": True, "wg": 32}
    ACO = {"vgprs": 160, "lds": 8192}


fails = 0


def check(name, got, want, tol=1e-9):
    global fails
    ok = abs(got - want) <= tol * max(1.0, abs(want))
    print(("PASS" if ok else "FAIL"), name, got, want)
    fails += not ok


def model(ext, params=None):
    p = {**(params or t2.P), "ext": ext}
    return model_ext.ModelExt(p, t2.FakeCM(96), cm_model.geometry)


ARM = "amd_t16x32_f16_alc"
s = data.parse_label("1x1 s1x1 p0x0 d1x1 256-128 56x56")
# No term: the kit's number. 784 groups, capacity 96, 1900 cycles per group (test_model2.py case 1): 0.5 x 784 x 1900 / 96 / 1000 + 2.
check("no term equals the kit", model({}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 784 * 1900 / 96 / 1000 + 2.0)
# rounds: ceil(784 / 96) = 9 rounds of 1900 cycles: 0.5 x 9 x 1900 / 1000 = 8.55, plus 2.
check("rounds", model({"rounds": True}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 9 * 1900 / 1000 + 2.0)
# class cost: the t16x32 class costs 25 %: cycles / 1.25 (and 16 x 32 with at most 8 groups would use the :small entry; 784 groups do not).
check("class cost", model({"class_cost": {"t16x32": 0.25, "all": 0.0}}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 784 * 1900 / 1.25 / 96 / 1000 + 2.0)
check("class cost, class missing", model({"class_cost": {"all": 0.1}}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 784 * 1900 / 1.1 / 96 / 1000 + 2.0)
# start: the fitted start-up replaces the hardware parameter (2.0).
check("start", model({"start": {"us_per_dispatch": 0.5}}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 784 * 1900 / 96 / 1000 + 0.5)
# counter: share_hat = 0.5 (law = [0.5, 0, 0, 0]), mean 0.3, beta 2: cycles x exp(0.4).
ct = {"law": [0.5, 0.0, 0.0, 0.0], "mean": 0.3, "beta": 2.0}
check("counter", model({"counter": ct}).predict(s, ARM, t2.FORM, t2.ACO)["total"], 0.5 * 784 * 1900 * math.exp(0.4) / 96 / 1000 + 2.0)
# gather from the plane size: 3x3 32-32 16x16: M = 256, K packed = 9 x 32 = 288, gathered texels = 256 x 288 / 4 = 18432; plane_line a + b log2 M = 0.2 + 0.1 x 8 = 1.0 ns.
FI = {**t2.FORM, "route": "i2c"}
si = data.parse_label("3x3 s1x1 p1x1 d1x1 32-32 16x16")
P = {**t2.P, "families": {ARM: {"laws": {**t2.P["families"][ARM]["laws"]}}}}
g = model({"gather": {"kind": "plane_line", "a": 0.2, "b": 0.1}}, P).predict(si, ARM, FI, t2.ACO)
check("gather, plane_line", g["terms"]["gather"], 1.0 * 18432 / 1000)
# plane_pw: points (log2 M, ns) = (6, 3.0), (10, 1.0); M = 256 (8): halfway: 2.0 ns.
g = model({"gather": {"kind": "plane_pw", "points": [[6, 3.0], [10, 1.0]]}}, P).predict(si, ARM, FI, t2.ACO)
check("gather, plane_pw", g["terms"]["gather"], 2.0 * 18432 / 1000)
check("gather, flat outside the points", model_ext.interp([(6, 3.0), (10, 1.0)], 12), 1.0)
check("kit gather without the term", model({}, P).predict(si, ARM, FI, t2.ACO)["terms"]["gather"], 0.2 * 18432 / 1000)
print("FAILS", fails)
sys.exit(1 if fails else 0)
