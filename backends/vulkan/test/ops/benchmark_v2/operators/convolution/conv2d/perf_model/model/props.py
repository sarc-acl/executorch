"""Static properties of the forms (params/form-props-<device>.json) and two helpers.

props[form]: tile m x n, K step k, subgroup grid, work-group size wg, accumulator, split-K slices, route
(pw | dg | i2c), drain type, all derived from conv2d_pw_coopmat.yaml by static_props.derived(); "aco": the form's
compile statistics on RADV (VGPRs and shared-memory bytes decide how many work groups a compute unit holds), and
"aco_by_layer" where a layer's capture differs from the form's fallback capture.
"""
import json
import math

import data


def load_props(path=None):
    return json.loads((path or data.HW / f"form-props-{data.DEVICE}.json").read_text())["props"]


def aco_for(props, arm, label):
    """Compile statistics of `arm` on `label`: that layer's capture when it differs, otherwise the fallback capture."""
    p = props[arm]
    if not p.get("aco"):   # no compile statistics on this driver: the capacity is measured (capacity_by_form)
        return {"vgprs": None, "lds": None, "source": "none"}
    by = p.get("aco_by_layer") or {}
    if label in by:
        return {"vgprs": by[label]["vgprs"], "lds": by[label]["lds"], "source": "same layer"}
    return {"vgprs": p["aco"]["vgprs"], "lds": p["aco"]["lds"], "source": "fallback: " + p["aco"]["fallback_layer"]}


def q(vals, p):
    """Quantile p of vals, linear interpolation."""
    v = sorted(vals)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)
