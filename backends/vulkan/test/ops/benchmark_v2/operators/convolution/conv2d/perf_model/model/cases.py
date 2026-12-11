"""benchmark_v2 definitions of FP16 convolution cases in the form of the saved R2 sessions' planned cases.

case(shape, arm, name): one definition with one route and one argument set. Arm "auto" is the stock route (string
route, validation atol 0.25); a cooperative-matrix arm uses route direct_coopmat (_dg), im2col_coopmat (_i2c) or
pw_coopmat, atol 0.1. Weights are uniform in +-1/sqrt(Cin KH KW) rounded as the saved cases are (4 significant
digits). test_cases.py checks that every definition of the saved confirmation-occ session is reproduced exactly.
"""
import math


def route_of(arm):
    if arm == "auto":
        return "auto"
    t = arm.split("_")
    if "dg" in t:      # _dg and its options (_dg_tu, _dg_ti, _dg_tu_bt)
        return "direct_coopmat"
    if "i2c" in t:
        return "im2col_coopmat"
    return "pw_coopmat"


def variant_of(arm):
    return f"conv2d_pw_coopmat_{arm}_half"


def _tensor(name, sizes, storage, data, layout=True):
    t = {"name": name, "sizes": sizes, "dtype": "float16", "storage": storage}
    if layout:
        t["layout"] = "channels"
    t["data"] = data
    return {"tensor": t}


def weight_bound(shape):
    return float(f"{1.0 / math.sqrt(shape['cin'] * shape['kh'] * shape['kw']):.4g}")


def case(shape, arm, name, benchmark_runs=5, target_ms=50, warmup_runs=3):
    b = weight_bound(shape)
    args = [
        _tensor("input", [1, shape["cin"], shape["h"], shape["w"]], "texture3d", {"rand_uniform_float": [-1, 1]}),
        _tensor("weight", [shape["cout"], shape["cin"], shape["kh"], shape["kw"]], "constant",
                {"rand_uniform_float": [-b, b]}, layout=False),
        _tensor("bias", [shape["cout"]], "constant", {"rand_uniform_float": [-1, 1]}, layout=False),
        {"int_list": [shape["sh"], shape["sw"]]},
        {"int_list": [shape["ph"], shape["pw"]]},
        {"int_list": [shape["dh"], shape["dw"]]},
        {"bool": False},
        {"int_list": [0, 0]},
        {"int": 1},
        _tensor("output", [1, shape["cout"], shape["oh"], shape["ow"]], "texture3d", {"fill": 0}),
    ]
    r = route_of(arm)
    d = {"name": name, "operator": "aten.convolution.default", "target_ms": target_ms, "warmup_runs": warmup_runs,
         "benchmark_runs": benchmark_runs,
         "validation_method": {"function": "is_close", "atol": 0.25 if r == "auto" else 0.1, "rtol": 0.01,
                               "outputs": ["output"]}}
    d["route"] = "auto" if r == "auto" else {"name": r, "options": {"variant": variant_of(arm)}}
    d["args_sweep"] = [args]
    return d
