#!/usr/bin/env python3
"""Tests of eligible_v2: hand-written cases always (780M port: direct-gather rules and per-axis work-group limits added; with
PERF_MODEL_DEVICE=780m and PERF_MODEL_SCREENS, the kernel's own refusals and admissions on the 780M records, see data_checks_780m); with PERF_MODEL_DEVICE=m51 and the local record (PERF_MODEL_WORK holds
the PM3 blind screen at blind/screen.csv and the PM2 calibration pairs at calib/pairs.json, V1WORK points at them when the
v2 work directory is another; the v2 blind screen is checked too when it exists), it also checks the kernel's refusals: every arm a
screen refused is refused, every arm it validated is admitted, and the two PM2 pairs that the kernel refused (calibration layers with 112 output channels
on `_al` forms) are refused. Prints FAILS n."""
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible_v2 as e2  # noqa: E402

FAILS = 0


def check(name, got, want):
    global FAILS
    if got != want:
        FAILS += 1
        print(f"FAIL {name}: got {got!r}, want {want!r}")


def form(m, n, k, route="pw", aligned=True, clamp_n=True, s=1, acc="f32"):
    return {"m": m, "n": n, "k": k, "route": route, "aligned": aligned, "clamp_n": clamp_n, "k_slices": s, "acc": acc}


def shape(label):
    return data.parse_label(label)


def ok(sh, f, lim=None):
    return e2.refusal(shape(sh), f, lim) is None


alc, al, plain = form(16, 32, 32), form(16, 32, 32, clamp_n=False), form(16, 16, 16, aligned=False, clamp_n=False)
L1 = "1x1 s1x1 p0x0 d1x1 {} 28x28"
check("alc admits Cout 112 (clamped N)", ok(L1.format("256-112"), alc), True)
check("al refuses Cout 112", ok(L1.format("256-112"), al), False)
check("al admits Cout 128", ok(L1.format("256-128"), al), True)
check("al refuses Cin 48", ok(L1.format("48-128"), al), False)
check("alc refuses Cin 48", ok(L1.format("48-128"), alc), False)
check("unaligned form admits Cin 48 Cout 24", ok(L1.format("48-24"), plain), True)
check("pw refuses 3x3", ok("3x3 s1x1 p1x1 d1x1 64-64 28x28", alc), False)
check("pw refuses stride 2", ok("1x1 s2x2 p0x0 d1x1 64-64 28x28", alc), False)
check("pw refuses one pixel", ok("1x1 s1x1 p0x0 d1x1 64-64 1x1", alc), False)
check("split-K needs two steps per slice", ok(L1.format("64-64"), form(16, 32, 32, s=4)), False)
check("split-K admits deep K", ok(L1.format("512-64"), form(16, 32, 32, s=4)), True)
ic, ial = form(16, 32, 32, route="i2c"), form(16, 32, 32, route="i2c", clamp_n=False)
I3 = "3x3 s1x1 p1x1 d1x1 {} 28x28"
check("i2c alc admits packed K multiple of 32", ok(I3.format("64-64"), ic), True)
check("i2c alc refuses packed K 9 x 40", ok(I3.format("40-64"), ic), False)
check("i2c al refused everywhere", ok(I3.format("64-64"), ial), False)
check("i2c admits stride 2", ok("3x3 s2x2 p1x1 d1x1 64-64 28x28", ic), True)
check("i2c refuses 1x1 (selection sends 1x1 to the pointwise gate)", ok("1x1 s1x1 p0x0 d1x1 64-64 28x28", ic), False)
check("i2c refuses 1x1 stride 2", ok("1x1 s2x2 p0x0 d1x1 256-512 28x28", ic), False)
check("i2c refuses a tap-free layer", ok("3x3 s1x1 p0x0 d1x1 64-64 1x1", ic), False)
check("i2c reports channel chunking as not modelled", e2.refusal(shape("3x3 s1x1 p1x1 d1x1 2048-64 14x14"), form(16, 32, 32, route="i2c", aligned=False, clamp_n=False)) is None
      or "chunk" in e2.refusal(shape("3x3 s1x1 p1x1 d1x1 2048-64 14x14"), form(16, 32, 32, route="i2c", aligned=False, clamp_n=False)), True)
check("work-group count limit", ok(L1.format("256-64"), form(16, 32, 32), {**e2.limits(), "max_count": 1, "max_count_xyz": [1, 1, 1]}), False)
check("pixel tiles above the y limit continue in z", ok("1x1 s1x1 p0x0 d1x1 64-64 512x512", form(16, 32, 32), {**e2.limits(), "max_count_xyz": [2 ** 32 - 1, 65535, 65535]}), True)
# direct gather (780M port): conv2d_direct_coopmat_ineligible
dg, dgal = form(64, 128, 32, route="dg"), form(64, 128, 32, route="dg", clamp_n=False)
tu, ti = {**dg, "tap_uniform": True}, {**dg, "tap_item": True}
check("dg admits 3x3 with Cin 40 (no K-step rule for _alc)", ok(I3.format("40-64"), dg), True)
check("dg admits 1x1 stride 2", ok("1x1 s2x2 p0x0 d1x1 64-64 28x28", dg), True)
check("dg al refused", ok(I3.format("64-64"), dgal), False)
check("dg tu refuses Cin 48 with K step 32", ok(I3.format("48-64"), tu), False)
check("dg tu admits Cin 64", ok(I3.format("64-64"), tu), True)
check("dg ti refuses Cin 12", ok(I3.format("12-64"), ti), False)
check("dg ti admits Cin 24", ok(I3.format("24-64"), ti), True)
check("dg refuses a tap-free layer", ok("3x3 s1x1 p0x0 d1x1 64-64 1x1", dg), False)
check("dg split-K needs two steps per slice", ok(I3.format("16-64"), {**dg, "k_slices": 4}), False)


def data_checks_780m():
    """780M port: PERF_MODEL_SCREENS (comma-separated csv files: label, arm, validation; SKIP = the kernel refused the arm, PASS = it
    ran and validated) against eligible_v2 with the device's form properties: every refusal reproduced, every validated arm admitted."""
    files = [Path(x) for x in os.environ.get("PERF_MODEL_SCREENS", "").split(",") if x]
    if not files:
        print("780M data checks skipped (PERF_MODEL_SCREENS not set)")
        return
    import props as props_mod
    props = props_mod.load_props()
    lim = e2.limits()
    for scr in files:
        n_ref = n_ok = refused = admitted = 0
        miss = []
        for r in csv.DictReader(open(scr)):
            if r["arm"] not in props:
                continue
            got = e2.refusal(shape(r["label"]), props[r["arm"]], lim)
            if r["validation"] == "SKIP":
                n_ref += 1
                refused += got is not None
                if got is None:
                    miss.append(("refused by the kernel, admitted by eligible_v2", r["label"], r["arm"]))
            elif r["validation"] == "PASS":
                n_ok += 1
                admitted += got is None
                if got is not None:
                    miss.append(("validated by the kernel, refused by eligible_v2", r["label"], r["arm"], got))
        print(f"{scr}: refused {refused} of {n_ref} kernel refusals; admitted {admitted} of {n_ok} validated arms")
        for m in miss[:10]:
            print("  ", m)
        check(f"{scr} refusals reproduced", refused, n_ref)
        check(f"{scr} validations admitted", admitted, n_ok)


def data_checks():
    w = Path(os.environ.get("PERF_MODEL_WORK", ""))
    v1 = Path(os.environ.get("V1WORK", w))
    screens = [p for p in dict.fromkeys((v1 / "blind/screen.csv", w / "blind/screen.csv")) if p.exists()]
    if data.DEVICE != "m51" or not screens:
        print("data checks skipped (needs PERF_MODEL_DEVICE=m51 and a local blind screen)")
        return
    import props as props_mod
    props = props_mod.load_props()
    lim = e2.limits()
    for scr in screens:
        refused = admitted = n_ref = n_ok = 0
        for r in csv.DictReader(open(scr)):
            if r["arm"] not in props:
                continue
            got = e2.refusal(shape(r["label"]), props[r["arm"]], lim)
            if r["validation"] == "SKIP":
                n_ref += 1
                refused += got is not None
            elif r["validation"] == "PASS":
                n_ok += 1
                admitted += got is None
        print(f"{scr.parent.parent.name} screen: refused {refused} of {n_ref} refusals; admitted {admitted} of {n_ok} validations")
        check(f"{scr} refusals reproduced", refused, n_ref)
        check(f"{scr} validations admitted", admitted, n_ok)
    pairs = {p["tag"]: p for p in json.loads(next(p for p in (v1 / "calib/pairs.json", w / "calib/pairs.json") if p.exists()).read_text())["pairs"]}
    for t in ("c006", "c024"):
        p = pairs[t]
        check(f"{t} {p['arm']} refused", e2.refusal(shape(p["label"]), props[p["arm"]], lim) is not None, True)
    other = [t for t, p in pairs.items() if t not in ("c006", "c024") and e2.refusal(shape(p["label"]), props[p["arm"]], lim)]
    check("every other PM2 calibration pair admitted", other, [])


data_checks()
if data.DEVICE == "780m":
    data_checks_780m()
print("FAILS", FAILS)
sys.exit(1 if FAILS else 0)
