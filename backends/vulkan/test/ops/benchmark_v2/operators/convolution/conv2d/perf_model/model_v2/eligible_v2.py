"""Which forms the kernel runs on a layer: the refusal rules of the pw, im2col and direct-gather coopmat routes, read from
conv2d_pw_coopmat_ineligible (Conv2dPW.cpp), conv2d_im2col_coopmat_ineligible and conv2d_direct_coopmat_ineligible
(im2col/Conv2dGemm.cpp), only the shape-dependent ones, for an FP16 batch-1 layer with constant FP16 weights and bias on channels-packed texture3d
(the benchmark case). Replaces the kit's eligible.py (kept as it is) for v2.

What the kit's rule missed (PM3: 117 of 1588 screened arms refused by the kernel):
  - pw, `_al` (aligned, not clamped): the kernel needs Cin % K step == 0 and Cout % N tile == 0; `_alc` needs only the K step;
  - i2c, `_al`: refused on every layer ("the route does not check N % tile_n"); `_alc`: the gathered K of one chunk % K step.
Rules that depend on device limits (image sizes, work-group counts, storage range) use `limits()`.
Forms the model does not price (chunked `_ck`, `NO_EPILOGUE`) are not in the form properties; a layer
whose im2col route would chunk the channels is reported as not modelled.

780M port (branch topic/780m-perf-model-v2, kernel of 7dabf9e883): the direct-gather route (`_dg`, with its `_tu` and `_ti`
options) is priced on this device and its rules are added (conv2d_direct_coopmat_ineligible: no live tap; `_al` refused; `_tu`
needs Cin % K step == 0, `_ti` Cin % 8 == 0; packed weights and split-K scratch within the storage range; the weight prepack
grid; two K steps per split-K slice; merge and multiply grids). Work-group counts are checked per axis, as the kernel does
(conv2d_pw_coopmat_workgroups: x = channel tiles x slices, y = pixel tiles up to maxComputeWorkGroupCount.y, the rest in z).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import model as cm  # noqa: E402

KMERGE = 64
_DEFAULT = {"max_texture2d": 16384, "max_texture3d": 8192, "max_buffer_bytes": 2 ** 32 - 1, "max_count": 65535}
# Radeon 780M, RADV (Mesa 26.1.1, rocky-ryzen vulkaninfo 2026-12-11): maxComputeWorkGroupCount = (4294967295, 65535, 65535)
_DEVICE = {"780m": {"max_texture2d": 16384, "max_texture3d": 8192, "max_buffer_bytes": 2 ** 32 - 1, "max_count": 65535,
                    "max_count_xyz": [2 ** 32 - 1, 65535, 65535]}}


def limits(vkjson=None):
    """Device limits of the rules: from a vkjson file (argument or PERF_MODEL_VKJSON), else the usual desktop-class defaults."""
    p = vkjson or os.environ.get("PERF_MODEL_VKJSON")
    if not p:
        return dict(_DEVICE.get(os.environ.get("PERF_MODEL_DEVICE", ""), _DEFAULT))
    d = json.loads(Path(p).read_text())
    dev = d["devices"][0] if "devices" in d else d
    lim = dev["properties"]["limits"]
    return {"max_texture2d": int(lim["maxImageDimension2D"]), "max_texture3d": int(lim["maxImageDimension3D"]),
            "max_buffer_bytes": int(lim["maxStorageBufferRange"]), "max_count": int(min(lim["maxComputeWorkGroupCount"])),
            "max_count_xyz": [int(x) for x in lim["maxComputeWorkGroupCount"]]}


def _xyz(lim):
    return lim.get("max_count_xyz") or [lim["max_count"]] * 3


def _grid_ok(N, pixels, form, lim):
    """conv2d_pw_coopmat_workgroups against maxComputeWorkGroupCount, per axis."""
    mx = _xyz(lim)
    tiles = cm.ceil_div(pixels, form["m"])
    y = min(tiles, mx[1])
    return cm.ceil_div(N, form["n"]) * form["k_slices"] <= mx[0] and y <= mx[1] and cm.ceil_div(tiles, y) <= mx[2]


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
            if cm.ceil_div(M * N4, KMERGE) > _xyz(lim)[0]:
                return "the merge needs more work groups than the device allows"
        if not _grid_ok(N, M, form, lim):
            return "dispatch needs more work groups than the device allows"
        return None
    if form["route"] == "dg":
        return _refusal_dg(shape, form, lim)
    if form["route"] != "i2c":
        return f"not modelled: route {form['route']}"
    if shape["kh"] == 1 and shape["kw"] == 1:
        # Conv2d.cpp (conv2d_method, the coopmat table branch) sends every 1x1 layer to the pointwise gate, which refuses
        # im2col variants; only the benchmark's explicit im2col_coopmat route would run one (780M port check)
        return "1x1 kernel: the selection sends it to the pointwise gate, which refuses im2col variants"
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
    if cm.ceil_div(k4, 16) > _xyz(lim)[0] or cm.ceil_div(shape["ow"] * plan["oh_tile"], 4) > _xyz(lim)[1]:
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
        if cm.ceil_div(M * N4, KMERGE) > _xyz(lim)[0]:
            return "the merge needs more work groups than the device allows"
    if not _grid_ok(N, shape["ow"] * plan["oh_tile"], form, lim):
        return "dispatch needs more work groups than the device allows"
    return None


def _refusal_dg(shape, form, lim):
    """conv2d_direct_coopmat_ineligible (im2col/Conv2dGemm.cpp), the shape-dependent rules."""
    M, N, cin = shape["M"], shape["N"], shape["cin"]
    N4 = cm.ceil_div(N, 4)
    s = form["k_slices"]
    th = cm.live_taps(shape["h"], shape["oh"], shape["kh"], shape["sh"], shape["ph"], shape["dh"])
    tw = cm.live_taps(shape["w"], shape["ow"], shape["kw"], shape["sw"], shape["pw"], shape["dw"])
    if th == 0 or tw == 0:
        return "no kernel tap reads the input for any output pixel"
    K = th * tw * 4 * cm.ceil_div(cin, 4)
    packed_k4 = cm.ceil_div(K, form["k"]) * form["k"] // 4
    if form["aligned"] and not form["clamp_n"]:
        return "_al: the direct route refuses the variant (N % tile_n is not checked)"
    if form.get("tap_uniform") and cin % form["k"]:
        return f"_tu: Cin {cin} not a multiple of the K step {form['k']}"
    if form.get("tap_item") and cin % 8:
        return f"_ti: Cin {cin} not a multiple of 8"
    scratch = cm.ceil_div(M * s * (2 if form["acc"] == "f32" else 1), 4) if s > 1 else 0
    if (packed_k4 + scratch) * N4 * 32 > lim["max_buffer_bytes"]:
        return "packed weights and split-K scratch exceed the storage range"
    mx = _xyz(lim)
    gy = min(cm.ceil_div(packed_k4, 16), mx[1])
    if cm.ceil_div(N4, 4) > mx[0] or cm.ceil_div(packed_k4, gy * 16) > mx[2]:
        return "the weight prepack needs more work groups than the device allows"
    if s > 1:
        ok, why = _slices_ok(form, K)
        if not ok:
            return why
        if cm.ceil_div(M * N4, KMERGE) > mx[0]:
            return "the merge needs more work groups than the device allows"
    if not _grid_ok(N, M, form, lim):
        return "dispatch needs more work groups than the device allows"
    return None


def eligible_v2(shape, form, lim=None):
    why = refusal(shape, form, lim)
    return why is None, why


def eligible_forms(shape, props, lim=None):
    lim = lim or limits()
    return [a for a in sorted(props) if refusal(shape, props[a], lim) is None]
