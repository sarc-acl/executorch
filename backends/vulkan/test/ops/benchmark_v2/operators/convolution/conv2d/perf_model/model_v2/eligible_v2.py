"""Which forms the kernel runs on a layer: the refusal rules of the pw and im2col coopmat routes, read from
conv2d_pw_coopmat_ineligible (Conv2dPW.cpp) and conv2d_im2col_coopmat_ineligible (im2col/Conv2dGemm.cpp), only the
shape-dependent ones, for an FP16 batch-1 layer with constant FP16 weights and bias on channels-packed texture3d
(the benchmark case). Replaces the kit's eligible.py (kept as it is) for v2.

What the kit's rule missed (PM3: 117 of 1588 screened arms refused by the kernel):
  - pw, `_al` (aligned, not clamped): the kernel needs Cin % K step == 0 and Cout % N tile == 0; `_alc` needs only the K step;
  - i2c, `_al`: refused on every layer ("the route does not check N % tile_n"); `_alc`: the gathered K of one chunk % K step.
Rules that depend on device limits (image sizes, work-group counts, storage range) use `limits()`.
Forms the model does not price (chunked `_ck`, direct gather `_dg`, `NO_EPILOGUE`) are not in the form properties; a layer
whose im2col route would chunk the channels is reported as not modelled.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import model as cm  # noqa: E402

KMERGE = 64
_DEFAULT = {"max_texture2d": 16384, "max_texture3d": 8192, "max_buffer_bytes": 2 ** 32 - 1, "max_count": 65535}


def limits(vkjson=None):
    """Device limits of the rules: from a vkjson file (argument or PERF_MODEL_VKJSON), else the usual desktop-class defaults."""
    p = vkjson or os.environ.get("PERF_MODEL_VKJSON")
    if not p:
        return dict(_DEFAULT)
    d = json.loads(Path(p).read_text())
    dev = d["devices"][0] if "devices" in d else d
    lim = dev["properties"]["limits"]
    return {"max_texture2d": int(lim["maxImageDimension2D"]), "max_texture3d": int(lim["maxImageDimension3D"]),
            "max_buffer_bytes": int(lim["maxStorageBufferRange"]), "max_count": int(min(lim["maxComputeWorkGroupCount"]))}


def _slices_ok(form, k_total):
    steps = cm.ceil_div(k_total, form["k"])
    q = cm.ceil_div(steps, form["k_slices"])
    for j in range(form["k_slices"]):
        b = min(j * q, steps)
        if min(b + q, steps) < b + 2:
            return False, f"{steps} K steps: fewer than two in a slice of {form['k_slices']}"
    return True, None


def refusal(shape, form, lim=None):
    """None if the kernel runs `form` on `shape`, else the reason it refuses (or "not modelled: ...")."""
    lim = lim or limits()
    M, N, cin = shape["M"], shape["N"], shape["cin"]
    N4 = cm.ceil_div(N, 4)
    s = form["k_slices"]
    if form["route"] == "pw":
        if not (shape["kh"] == shape["kw"] == 1 and shape["sh"] == shape["sw"] == 1 and shape["ph"] == shape["pw"] == 0):
            return "pw form needs a 1x1 stride-1 padding-0 convolution"
        if M <= 1:
            return "single output pixel"
        if form["aligned"] and not form["clamp_n"] and (cin % form["k"] or N % form["n"]):
            return f"_al: Cin {cin} or Cout {N} not a multiple of the K step {form['k']} and N tile {form['n']}"
        if form["aligned"] and form["clamp_n"] and cin % form["k"]:
            return f"_alc: Cin {cin} not a multiple of the K step {form['k']}"
        if s > 1:
            ok, why = _slices_ok(form, cin)
            if not ok:
                return why
            rows = cm.ceil_div(cin, 4) + cm.ceil_div(M * s * (2 if form["acc"] == "f32" else 1), 4)
            if rows * N4 * 32 > lim["max_buffer_bytes"]:
                return "packed weights and split-K scratch exceed the storage range"
            if cm.ceil_div(M * N4, KMERGE) > lim["max_count"]:
                return "the merge needs more work groups than the device allows"
        if cm.ceil_div(N, form["n"]) * s > lim["max_count"]:
            return "dispatch needs more work groups in x than the device allows"
        return None
    if form["route"] != "i2c":
        return f"not modelled: route {form['route']}"
    th = cm.live_taps(shape["h"], shape["oh"], shape["kh"], shape["sh"], shape["ph"], shape["dh"])
    tw = cm.live_taps(shape["w"], shape["ow"], shape["kw"], shape["sw"], shape["pw"], shape["dw"])
    if th == 0 or tw == 0:
        return "no kernel tap reads the input for any output pixel"
    taps = th * tw
    plan = cm.im2col_plan(shape, form, taps)
    if plan["chunks"] == 0:
        return "the live taps of 4 input channels exceed the 3D image limit"
    if plan["chunks"] > 1:
        return "not modelled: the route would chunk the input channels (_ck)"
    if M <= 1:
        return "single output pixel"
    kc = plan["k_chunk"]
    k4 = kc // 4
    if k4 > lim["max_texture3d"]:
        return "gathered K exceeds the 3D image limit"
    if shape["ow"] > lim["max_texture3d"] or plan["oh_tile"] > lim["max_texture3d"]:
        return "the gathered tile exceeds the 3D image limit"
    if cm.ceil_div(k4, 16) > lim["max_count"] or cm.ceil_div(shape["ow"] * plan["oh_tile"], 4) > lim["max_count"]:
        return "the gather needs more work groups than the device allows"
    if form["aligned"] and not form["clamp_n"]:
        return "_al: the im2col route refuses the variant (N % tile_n is not checked)"
    if form["aligned"] and form["clamp_n"] and kc % form["k"]:
        return f"_alc: gathered K {kc} not a multiple of the K step {form['k']}"
    if k4 > lim["max_texture2d"] or N4 * 4 > lim["max_texture2d"]:
        return "the texture2d weights of the conv2d_gemm fallback exceed the 2D image limit"
    scratch = cm.ceil_div(M * s * (2 if form["acc"] == "f32" else 1), 4) if s > 1 else 0
    if (k4 + scratch) * N4 * 32 > lim["max_buffer_bytes"]:
        return "packed weights and split-K scratch exceed the storage range"
    if s > 1:
        ok, why = _slices_ok(form, kc)
        if not ok:
            return why
        if cm.ceil_div(M * N4, KMERGE) > lim["max_count"]:
            return "the merge needs more work groups than the device allows"
    if cm.ceil_div(N, form["n"]) * s > lim["max_count"]:
        return "dispatch needs more work groups in x than the device allows"
    return None


def eligible_v2(shape, form, lim=None):
    why = refusal(shape, form, lim)
    return why is None, why


def eligible_forms(shape, props, lim=None):
    lim = lim or limits()
    return [a for a in sorted(props) if refusal(shape, props[a], lim) is None]
