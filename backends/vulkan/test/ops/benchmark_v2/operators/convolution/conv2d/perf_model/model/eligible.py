"""Which forms a shape admits, from the shape and the form's static properties (for shapes without an admission
run, e.g. the table generator on a device that cannot be swept). Rules read from conv2d_pw_coopmat_ineligible
(Conv2dPW.cpp), conv2d_direct_coopmat_ineligible and conv2d_im2col_coopmat_ineligible (Conv2dGemm.cpp) at
3ea94688a7, only the shape-dependent ones:
  - pw (no _dg, no _i2c): an ungrouped 1x1 convolution with stride 1 and padding 0, more than one output pixel;
  - i2c: K = live taps x Cin;
  - ALIGNED + CLAMP_N: on pw, Cin a multiple of the K step; on i2c (review round 23), the packed K of one chunk,
    plan.K_chunk = live taps x align_up_4(chunk channels), a multiple of the K step (Conv2dGemm.cpp,
    conv2d_im2col_coopmat_ineligible: "gathered K ... not a multiple of the variant's K step"); dg pads its packed
    weights to whole K steps;
  - split-K: every slice holds at least two K steps;
  - dg and i2c (review round 13): some kernel tap reads the input in both axes (conv2d_direct_coopmat_ineligible and
    conv2d_im2col_coopmat_ineligible: "no kernel tap reads the input for any output pixel");
  - i2c (review round 13): an unchunked run needs more than one output pixel (conv2d_im2col_coopmat_ineligible,
    plan.chunks == 1 && !conv2d_im2col_coopmat_runnable);
  - i2c (review round 23): shapes whose route would chunk the input channels (plan.chunks != 1) are reported
    unsupported. The chunk plan depends on maxImageDimension3D, a device limit that is in neither the parameter file
    nor the forms' compile statistics, so no strict prediction is made from it; the limit only decides support.
Device limits (buffer range, work-group counts, image sizes) are not modelled. data/eligibility-check.json compares
the rule with every timed or refused survey record and with the hold-out admission run (no disagreement).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as model_mod  # noqa: E402


def eligible(shape, form):
    one = shape["kh"] == shape["kw"] == 1 and shape["sh"] == shape["sw"] == 1 and shape["ph"] == shape["pw"] == 0
    if form["route"] == "pw" and not one:
        return False, "pw form needs a 1x1 stride-1 padding-0 convolution"
    if form["route"] == "pw" and shape["M"] <= 1:
        return False, "single output pixel"
    if form["route"] in ("dg", "i2c"):
        th = model_mod.live_taps(shape["h"], shape["oh"], shape["kh"], shape["sh"], shape["ph"], shape["dh"])
        tw = model_mod.live_taps(shape["w"], shape["ow"], shape["kw"], shape["sw"], shape["pw"], shape["dw"])
        if th == 0 or tw == 0:
            return False, "no kernel tap reads the input for any output pixel"
        if form["route"] == "i2c":
            plan = model_mod.im2col_plan(shape, form, th * tw)
            if plan["chunks"] != 1:
                return False, ("unsupported: the route would chunk the input channels; the chunk plan depends on "
                               "maxImageDimension3D, which is not a parameter")
            if shape["M"] <= 1:
                return False, "single output pixel (unchunked im2col leaves it to the conv2d_gemm fallback)"
            if form["aligned"] and form["clamp_n"] and plan["k_chunk"] % form["k"]:
                return False, f"packed K {plan['k_chunk']} not a multiple of the K step {form['k']}"
    g = model_mod.geometry(shape, form)
    if form["route"] in ("pw", "i2c") and form["aligned"] and form["clamp_n"]:
        k = shape["cin"] if form["route"] == "pw" else g["k_packed"]
        if k % form["k"]:
            return False, f"K {k} not a multiple of the K step {form['k']}"
    if form["k_slices"] > 1:
        s, q = g["steps"], g["steps_per_group"]
        last = s - q * (form["k_slices"] - 1)
        if q < 2 or last < 2:
            return False, f"{s} K steps: fewer than two in a slice of {form['k_slices']}"
    return True, None
