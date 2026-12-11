#!/usr/bin/env python3
"""Unit tests of the v2 model on hand-computed cases and synthetic data (no device record). Prints FAILS n."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import features_v2 as fx  # noqa: E402
import fit_v2  # noqa: E402
import model_v2 as mv  # noqa: E402
import rank_v2 as rk  # noqa: E402
import score_v2 as sc  # noqa: E402

FAILS = 0


def check(name, got, want, tol=1e-9):
    global FAILS
    ok = abs(got - want) <= tol * max(1.0, abs(want)) if isinstance(want, (int, float)) and not isinstance(want, bool) else got == want
    if not ok:
        FAILS += 1
        print(f"FAIL {name}: got {got!r}, want {want!r}")


FORM = {"m": 16, "n": 32, "k": 32, "sg_grid": [1, 1], "subgroups": 1, "subgroup_size": 32, "wg": 32, "mma": [16, 16], "mma_per_sg": [1, 2], "reuse": 4 / 3,
        "acc": "f32", "acc_bytes": 4, "k_slices": 1, "route": "pw", "sg_drain": False, "aligned": True, "clamp_n": True, "async_a": False,
        "pad_sink": False, "drain_g": 1, "drain_passes": 1, "aco": {"lds": 4096}}
ARM = "amd_t16x32_f32_alc"


def flat_laws(value):
    """Laws whose every phase is the constant `value` cycles (zero weights but the intercept)."""
    laws = {}
    for ph in fx.PHASES:
        n = len(fx.phase_features(ph, fx.form_vec(ARM, FORM), 1.0, 1.0))
        laws[ph] = {"w": [math.log(value)] + [0.0] * (n - 1), "mean": [1.0] * n, "scale": [0.0] * n, "standardized": True}
    return laws


def model(theta=0.0, scale=1.0, start=0.0, floor=None, gather=None):
    p = {"laws": flat_laws(1000.0), "delta": {}, "merge_ns": 0.2, "gather": gather or {"kind": "const", "ns": 0.3}, "theta": theta, "scale": scale,
         "start_us": start, "floor": floor}
    return mv.ModelV2(p, {ARM: FORM}, {ARM: 4}, 2)


SH = data.parse_label("1x1 s1x1 p0x0 d1x1 128-64 8x8")   # M 64, N 64, K 128: tiles 4 x 2 = 8 groups, 4 K steps
m = model()
r = m.predict(SH, ARM, "f")
# C = setup + drain + q (fetch + matrix + store + loop) = 1000 + 1000 + 4 x 4000 = 18000 cycles; G 8, conc min(8, 4) = 4: X = 2 rounds
check("group cycles", m.group_cycles(ARM, "f", 2.0, 4.0)[0], 18000.0)
check("fractional rounds time", r["total"], 2 * 18000 / 1000.0)
check("whole rounds, exact multiple", model(theta=1.0).predict(SH, ARM, "f")["total"], 2 * 18000 / 1000.0)
SH5 = data.parse_label("1x1 s1x1 p0x0 d1x1 128-64 10x8")   # M 80: 5 x 2 = 10 groups, conc 4: 2.5 rounds
check("fractional 2.5 rounds", m.predict(SH5, ARM, "f")["total"], 2.5 * 18000 / 1000.0)
check("whole rounds 3", model(theta=1.0).predict(SH5, ARM, "f")["total"], 3 * 18000 / 1000.0)
check("half-way rounds 2.75", model(theta=0.5).predict(SH5, ARM, "f")["total"], 2.75 * 18000 / 1000.0)
check("start added once per dispatch", model(start=3.0).predict(SH, ARM, "f")["total"], 3.0 + 36.0)
check("scale", model(scale=1.5).predict(SH, ARM, "f")["total"], 54.0)
fl = {"start_us": 1.0, "bytes_per_us": 100.0}
bytes_ = 64 * (128 + 64) * 2.0
check("floor binds", model(floor={"start_us": 50.0, "bytes_per_us": 100.0}).predict(SH, ARM, "f")["total"], 50.0 + bytes_ / 100.0)
check("floor does not bind", model(floor={"start_us": 0.0, "bytes_per_us": 1e9}).predict(SH, ARM, "f")["total"], 36.0)
check("family correction", math.exp(0.5) * 1000.0, mv.ModelV2({**model().p, "delta": {"setup": {"f": 0.5}}}, {ARM: FORM}, {ARM: 4}, 2).phase_cycles(ARM, "f", 1.0, 1.0)["setup"])
check("piecewise gather", mv.interp([(0.0, 1.0), (2.0, 3.0)], 1.0), 2.0)
check("gather flat outside", mv.interp([(0.0, 1.0), (2.0, 3.0)], 5.0), 3.0)
# synthetic law recovery: log value = 2 + 0.5 log R on twenty rows of one form
rows = []
for R_, q_ in [(r_, q_) for r_ in (0.5, 1, 2, 4, 8) for q_ in (2.0, 4.0, 8.0)]:
    meas = {ph: math.exp(2.0 + 0.5 * math.log(R_)) for ph in fx.PHASES}
    rows.append({"arm": ARM, "family": "f", "R": R_, "q": q_, "measured": meas})
fit_v2.PROPS = {ARM: FORM}
laws, delta = fit_v2.fit_laws(rows, {"feat": "min", "ridge": 1e-9, "fam": None})
mm = mv.ModelV2({"laws": laws, "delta": delta}, {ARM: FORM}, {ARM: 4}, 2)
check("recovered law", mm.phase_cycles(ARM, "f", 3.0, 4.0)["matrix"], math.exp(2.0 + 0.5 * math.log(3.0)), 1e-6)
# adaptive shortlist
ranked = [{"arm": "a", "pred": 10.0, "sigma": 0.1, "lo": 9.0, "hi": 11.0}, {"arm": "b", "pred": 11.0, "sigma": 0.1, "lo": 9.9, "hi": 12.1},
          {"arm": "c", "pred": 20.0, "sigma": 0.1, "lo": 18.0, "hi": 22.0}]
check("adaptive k", rk.adaptive_k(ranked), 2)
ranked[2]["lo"] = 10.5
check("adaptive k with a wide third", rk.adaptive_k(ranked), 3)
noise = {"bin_edges_us": [30.0, 80.0], "sigma": {"small-plain|0": 0.4, "*|2": 0.1}, "default": 0.3}
check("sigma by bin and class", rk.sigma_of(noise, 20.0, "small-plain"), 0.4)
check("sigma bin fallback", rk.sigma_of(noise, 200.0, "large-sk"), 0.1)
check("sigma default", rk.sigma_of(noise, 50.0, "large-sk"), 0.3)
# scoring
rank = {"L1": {"ranking": [{"arm": "x", "pred": 10.0}, {"arm": "auto", "pred": 12.0}, {"arm": "y", "pred": 15.0}], "k_adaptive": 2},
        "L2": {"ranking": [{"arm": "auto", "pred": 20.0}, {"arm": "x", "pred": 22.0}], "k_adaptive": 1}}
conf = {"L1": {"x": 10.0, "auto": 20.0, "y": 9.0}, "L2": {"auto": 30.0, "x": 31.0}}
s = sc.score(rank, conf, {})
check("score layers", s["layers"], 2)
check("first total", s["first_total"], (10.0 + 30.0) / (9.0 + 30.0) - 1)
check("first within 5 %", s["first_within"], 0.5)
check("best of three within 5 %", s["top3_within"], 1.0)
check("slower than stock", s["slower_than_stock"], 0)
check("shortlist hit rate", s["shortlist_hit_rate"], 0.5)
# dispatch-law cross-validation on synthetic dispatch times: six im2col layers (gather = 5 + 0.2 per 1000 texels, no merge dispatch) and six split-K layers
# (merge = 3 + 0.05 per 1000 texels, no gather dispatch)
from types import SimpleNamespace
SIZES = [(49, 7000), (196, 25000), (784, 90000), (3136, 450000), (12544, 1400000), (50176, 2900000)]
tg = [{"layer": f"G{i}", "shape": {"M": M}, "gather_us": 5.0 + 0.2 * tex / 1000.0, "merge_us": 0.0, "geo": {"gathered_texels": float(tex), "merge_texels": 0.0}}
      for i, (M, tex) in enumerate(SIZES)]
tg += [{"layer": f"S{i}", "shape": {"M": M}, "gather_us": 0.0, "merge_us": 3.0 + 0.05 * tex / 1000.0, "geo": {"gathered_texels": 0.0, "merge_texels": float(tex)}}
       for i, (M, tex) in enumerate(SIZES)]
Dsyn = SimpleNamespace(targets=tg, props={}, caps={}, cus=1)
try:
    g, mgc = fit_v2.gather_cv(Dsyn), fit_v2.merge_cv(Dsyn)
    check("gather cv affine recovers the synthetic law", g["affine"][0] < 1e-6, True)
    check("gather cv constant is worse", g["const"][0] > 0.05, True)
    check("gather cv counts only the gather layers", g["affine"][1], 6)
    check("merge cv affine recovers the synthetic law", mgc["affine"][0] < 1e-6, True)
    check("merge cv constant is worse", mgc["const"][0] > 0.05, True)
    check("merge cv counts only the split-K layers", mgc["affine"][1], 6)
except ValueError as e:
    check(f"dispatch-law cross-validation raised: {e}", False, True)
check("gather samples need no merge dispatch", len(fit_v2.gather_samples([x for x in tg if x["gather_us"] > 0])), 6)
try:
    fit_v2.fit_dispatch_laws([x for x in tg if x["gather_us"] > 0])
    check("no merge data raises", False, True)
except ValueError:
    pass
# 780M port: direct-gather forms and their load options are columns of the laws
DG = {**FORM, "route": "dg", "m": 64, "n": 128, "tap_uniform": True}
vd = fx.form_vec("amd_t64x128_f32_alc_af_dg_tu", DG)
check("dg flag", (vd["dg"], vd["i2c"], vd["tu"], vd["ti"]), (1, 0, 1, 0))
check("pw form has no dg flag", fx.form_vec(ARM, FORM)["dg"], 0)
for ph in fx.PHASES:
    check(f"{ph} row length does not depend on the route", len(fx.phase_features(ph, vd, 1.0, 4.0)), len(fx.phase_features(ph, fx.form_vec(ARM, FORM), 1.0, 4.0)))
# 780M part C: split-K route overhead and the split-K indicator, both off unless the parameters carry them
SKF = {**FORM, "k_slices": 2}
SKA = "amd_t16x32_f32_alc_sk2"
ovh = {"kind": "backlog", "a_us": 2.0, "us_per_MB": 10.0, "W_us": 20.0}
msk = mv.ModelV2({**model().p, "skovh": ovh}, {SKA: SKF}, {SKA: 4}, 2)
check("overhead, short multiply: every scratch byte counts", msk.splitk_overhead_us(4096, 10.0), 2.0 + 10.0 * 4096 * 8e-6)
check("overhead, long multiply: the last W us count", msk.splitk_overhead_us(4096, 40.0), 2.0 + 10.0 * 4096 * 8e-6 * 0.5)
rs = msk.predict(SH, SKA, "f")
r0 = mv.ModelV2(model().p, {SKA: SKF}, {SKA: 4}, 2).predict(SH, SKA, "f")
check("overhead is one added term", rs["total"] - r0["total"], msk.splitk_overhead_us(fx.layer_geometry(SH, SKF, 4)["merge_texels"], r0["terms"]["start"] + r0["terms"]["cycles"]))
check("no overhead term without the law", "skovh" in r0["terms"], False)
check("no overhead on a non-split-K form", "skovh" in mv.ModelV2({**model().p, "skovh": ovh}, {ARM: FORM}, {ARM: 4}, 2).predict(SH, ARM, "f")["terms"], False)
vs, vp = fx.form_vec(SKA, SKF), fx.form_vec(ARM, FORM)
for ph in fx.PHASES:
    extra = 1 if ph in fx.SPLITK_PHASES else 0
    check(f"{ph} skfeat row length", len(fx.phase_features(ph, vs, 1.0, 4.0, True, False, True)), len(fx.phase_features(ph, vs, 1.0, 4.0, True)) + extra)
    if extra:
        check(f"{ph} skfeat column", (fx.phase_features(ph, vs, 1.0, 4.0, True, False, True)[-1], fx.phase_features(ph, vp, 1.0, 4.0, True, False, True)[-1]), (1, 0))
print("FAILS", FAILS)
sys.exit(1 if FAILS else 0)
