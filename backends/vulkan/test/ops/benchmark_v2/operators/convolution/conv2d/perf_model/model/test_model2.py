#!/usr/bin/env python3
"""Unit tests of model2.py on hand-computed cases (task 3.1). The laws are made up for the test; the geometry is CM's.
Each expected value is worked out by hand in the comment above it."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402
import model as cm_model  # noqa: E402
import model2  # noqa: E402


class FakeCM:
    def __init__(self, cap):
        self.cap = cap

    def capacity(self, form, vgprs, lds):
        return self.cap, "test"


def law(a, b=0.0):
    return {"a": a, "b": b, "established": True}


P = {"conversion": {"ns_per_cycle": 0.5}, "start_us_per_dispatch": 2.0, "merge": {"ns_per_texel": 0.1},
     "gather": {"ns_per_texel": 0.2},
     "families": {"amd_t16x32_f16_alc": {"laws": {
         "setup": law(100.0), "fetch.pw": law(50.0, 10.0), "fetch.i2c": law(30.0), "matrix": law(40.0), "store": law(20.0),
         "loop": law(10.0), "drain.plain": law(200.0)}}}}
FORM = {"m": 16, "n": 32, "k": 32, "k_slices": 1, "route": "pw", "sg_drain": False, "mma_per_sg": [1, 2], "subgroups": 1,
        "drain_passes": 1, "acc_bytes": 2, "aligned": True, "clamp_n": True, "wg": 32}
ACO = {"vgprs": 160, "lds": 8192}
fails = 0


def check(name, got, want, tol=1e-9):
    global fails
    ok = abs(got - want) <= tol * max(1.0, abs(want))
    print(("PASS" if ok else "FAIL"), name, got, want)
    fails += not ok


# 1. 1x1 256-128 56x56: M = 3136, G = ceil(3136/16) ceil(128/32) = 196 x 4 = 784; K steps = 256 / 32 = 8; cap 96 ->
#    resident 96, R = 96 / 12 = 8. Per step: fetch 50 + 10 x 8 = 130, matrix 40, store 20, loop 10 -> 200; group cycles
#    100 + 8 x 200 + 200 = 1900. Multiply: 0.5 ns x 784 x 1900 / 96 / 1000 = 7.758333 us; start 1 x 2 = 2 -> 9.758333.
M2 = model2.Model2(P, FakeCM(96), cm_model.geometry)
s = data.parse_label("1x1 s1x1 p0x0 d1x1 256-128 56x56")
r = M2.predict(s, "amd_t16x32_f16_alc", FORM, ACO)
check("G", r["G"], 784)
check("group cycles", r["parts"][0]["group_cycles_total"], 1900.0)
check("total, G above capacity", r["total"], 0.5 * 784 * 1900 / 96 / 1000 + 2.0)
check("fetch term", r["terms"]["fetch"], 0.5 * 784 * (8 * 130) / 96 / 1000)
check("shares sum", sum(r["shares"].values()), 1.0)
# 2. 1x1 256-128 7x7: M = 49, G = ceil(49/16) x 4 = 16 < cap 96 -> resident 16, R = 16/12; fetch per step
#    50 + 10 x 16/12 = 63.3333; per step 133.3333; group 100 + 8 x 133.3333 + 200 = 1366.6667; multiply
#    0.5 x 16 x 1366.6667 / 16 / 1000 = 0.6833333; total 2.6833333.
s2 = data.parse_label("1x1 s1x1 p0x0 d1x1 256-128 7x7")
r2 = M2.predict(s2, "amd_t16x32_f16_alc", FORM, ACO)
check("total, G below capacity", r2["total"], 0.5 * (100 + 8 * (50 + 10 * 16 / 12 + 70) + 200) / 1000 + 2.0)
# 3. Split-K 2 on 1x1 2048-128 7x7: K steps 64, 2 slices of 32 -> q = 32; G = 4 x 4 x 2 = 32 < 96 -> R = 32/12;
#    group 100 + 32 x (50 + 10 x 32/12 + 70) + 200 = 5000 + ... ; merge texels = slices x M x N4 x acc_bytes / 2 =
#    2 x 49 x 32 x 1 = 3136 -> merge 0.1 x 3136 / 1000 = 0.3136 us; dispatches 2 -> start 4.
F3 = {**FORM, "k_slices": 2}
s3 = data.parse_label("1x1 s1x1 p0x0 d1x1 2048-128 7x7")
r3 = M2.predict(s3, "amd_t16x32_f16_alc_sk2", F3, ACO)
gc = 100 + 32 * (50 + 10 * 32 / 12 + 70) + 200
check("split-K group cycles", r3["parts"][0]["group_cycles_total"], gc)
check("split-K merge", r3["terms"]["merge"], 0.1 * 2 * 49 * 32 / 1000)
check("split-K total", r3["total"], 0.5 * 32 * gc / 32 / 1000 + 2 * 2.0 + 0.1 * 3136 / 1000)
# 4. A law not established: the nearest calibration pair's value (in log R): points at R = 1 (value 500) and R = 8
#    (value 900); case 1 has R = 8 -> setup 900 instead of 100: group 1900 + 800 = 2700.
P4 = {**P, "families": {"amd_t16x32_f16_alc": {"laws": {**P["families"]["amd_t16x32_f16_alc"]["laws"],
      "setup": {"established": False, "points": [{"R": 1.0, "q": 8, "value": 500.0}, {"R": 8.0, "q": 8, "value": 900.0}]}}}}}
r4 = model2.Model2(P4, FakeCM(96), cm_model.geometry).predict(s, "amd_t16x32_f16_alc", FORM, ACO)
check("nearest pair for a law not established", r4["parts"][0]["group_cycles_total"], 2700.0)
# 5. Coverage: an uncalibrated family and an uncalibrated pattern give no prediction.
r5 = M2.predict(s, "nvidia_t16x32_f16_alc", FORM, ACO)
check("uncalibrated family has no prediction", float(r5["total"] is None), 1.0)
r6 = M2.predict(s, "amd_t16x32_f16_alc_dg", {**FORM, "route": "dg"}, ACO)
check("uncalibrated pattern has no prediction", float(r6["total"] is None), 1.0)
# 6. Family names.
check("family of a split-K direct-gather _sd form", float(model2.family_of("amd_t64x128_f32_alc_af_sd_sk2_dg") == "amd_t64x128_f32_alc_af"), 1.0)
check("family of _ps_sd", float(model2.family_of("amd_t96x128_f32_alc_af_ps_sd") == "amd_t96x128_f32_alc_af_ps"), 1.0)
check("family of an LDS-padded study twin", float(model2.family_of("amd_t64x64_f32_alc_af_sd_lp34816_dg") == "amd_t64x64_f32_alc_af"), 1.0)
# A measured capacity per form (capacity_by_form in the parameter file) replaces the residency rule.
P_CAP = {**P, "capacity_by_form": {"amd_t16x32_f16_alc": 6}}
r_cap = model2.Model2(P_CAP, FakeCM(96), cm_model.geometry).predict(s, "amd_t16x32_f16_alc", FORM, ACO)
check("capacity_by_form is used", r_cap["capacity"], 6)
check("without it the rule is used", M2.predict(s, "amd_t16x32_f16_alc", FORM, ACO)["capacity"], 96)
# The residency scale comes from the device parameters (P11.cu_count_query) and falls back to 12.
class HW:
    e = {"P11.cu_count_query": {"value": 16}}


class FakeCM16(FakeCM):
    P = HW()


# Case 2 again with 16 compute units: R = 16 / 16 = 1; fetch per step 50 + 10 = 60; group 100 + 8 x (60 + 70) + 200 = 1340.
r16 = model2.Model2(P, FakeCM16(96), cm_model.geometry).predict(s2, "amd_t16x32_f16_alc", FORM, ACO)
check("scale from the device parameters", r16["total"], 0.5 * 1340 / 1000 + 2.0)
check("scale falls back to 12", model2.residency_scale(None), 12)
print("FAILS", fails)
sys.exit(1 if fails else 0)
