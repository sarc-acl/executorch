"""features_v2.py: the form properties and per-layer geometry that the v2 phase laws are functions of.

Form properties (from the kit's static properties and the pipeline statistics of the form): tile m x n, K step k, subgroups S, work-group
size, MMA ops per subgroup and K step, bytes a thread moves per K step, drain bytes per thread, shared bytes, and the load-pattern flags
(`af` async A staging, `ps` pad sink, `sd` subgroup drain, `bt` transposed B packing, `w16`, `bcm`, `i2c` gathered input; 780M port:
`dg` direct gather of k x k taps, with its `tu` tap-uniform and `ti` tap-item load options).
Layer geometry comes from the kit's `model.geometry` (work groups, K steps per slice, dispatches, merge texels, packed K)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import model as cm  # noqa: E402

FLAGS = ("af", "ps", "sd", "bt", "w16", "bcm", "i2c", "dg", "tu", "ti")


def tokens(arm):
    return set(arm.split("_"))


def form_vec(arm, f):
    """Numeric description of a form: the columns the laws are built from."""
    a, b = f["mma_per_sg"]
    t = tokens(arm)
    lds = (f.get("aco") or {}).get("lds") or 0
    v = {"m": f["m"], "n": f["n"], "k": f["k"], "S": f["subgroups"], "wg": f["wg"], "mma": a * b * f["k"] // 16,
         "bytes_thr": (f["m"] + f["n"]) * f["k"] * 2 / f["wg"], "drain_thr": f["m"] * f["n"] * f["acc_bytes"] / f["wg"],
         "area": f["m"] * f["n"], "lds": lds, "reuse": f["reuse"]}
    v.update({fl: int(fl in t or (fl == "af" and f["async_a"]) or (fl == "ps" and f["pad_sink"]) or (fl == "sd" and f["sg_drain"])
                      or (fl == "i2c" and f["route"] == "i2c") or (fl == "dg" and f["route"] == "dg")) for fl in FLAGS})
    v["nvidia"] = int(arm.startswith("nvidia"))
    v["unal"] = int(not f["aligned"])
    v["clamp"] = int(f["clamp_n"])
    v["splitk"] = int(f["k_slices"] > 1)
    return v


SPLITK_PHASES = ("setup", "drain", "store", "loop")


def phase_features(phase, v, R, q, qfeat=False, ldsfeat=False, skfeat=False):
    """Design row of one phase law for form vector v at residency R (work groups per CU) and q K steps (qfeat: log q in every law;
    skfeat (780M): a split-K indicator in the laws of SPLITK_PHASES, since split-K forms drain into the scratch buffer)."""
    if skfeat:
        row = phase_features(phase, v, R, q, qfeat, ldsfeat)
        return row + [v["splitk"]] if phase in SPLITK_PHASES else row
    lR = math.log(max(R, 1e-3))
    base = [1.0, lR]
    if ldsfeat and phase in ("fetch", "store", "loop"):
        return phase_features(phase, v, R, q, qfeat) + [math.log(max(v["lds"], 1.0))]
    if qfeat and phase in ("matrix", "fetch", "store", "loop"):
        base = base + [math.log(max(q, 1.0))]
        return base + phase_features(phase, v, R, q)[2:]
    if phase == "matrix":
        return base + [math.log(v["mma"]), math.log(v["S"]), math.log(v["k"])]
    if phase in ("fetch", "store"):
        return base + [math.log(v["bytes_thr"]), math.log(v["S"]), v["af"], v["ps"], v["bt"], v["w16"], v["bcm"], v["i2c"], v["nvidia"], v["unal"], v["clamp"], v["dg"], v["tu"], v["ti"]]
    if phase == "loop":
        return base + [math.log(v["S"]), math.log(v["k"]), v["sd"], v["unal"], v["clamp"]]
    if phase == "setup":
        return base + [math.log(v["area"]), math.log(v["S"]), v["i2c"], math.log(max(q, 1.0)), v["unal"], v["clamp"], v["dg"]]
    if phase == "drain":
        return base + [math.log(v["drain_thr"]), math.log(v["S"]), v["sd"], math.log(max(q, 1.0)), v["unal"], v["clamp"]]
    raise KeyError(phase)


PHASES = ("setup", "fetch", "matrix", "store", "loop", "drain")


def layer_geometry(shape, f, cap):
    """Per-form work on a layer: work groups of each multiply dispatch, resident groups, K steps, dispatch count, merge and gather volumes."""
    g = cm.geometry(shape, f)
    q = sum(g["slice_steps"]) / f["k_slices"]
    parts = [{"G": p["G"], "count": p["count"], "conc": min(p["G"], cap)} for p in g["parts"]]
    return {"parts": parts, "q": q, "dispatches": g["dispatches"], "merge_texels": g["merge_texels"],
            "gathered_texels": shape["M"] * g["k_packed"] / 4.0 * (g["im2col_plan"]["chunks"] if g["im2col_plan"] else 0) if f["route"] == "i2c" else 0.0,
            "k_packed": g["k_packed"], "G": g["G"], "padded_flop": g["padded_flop"], "real_flop": g["real_flop"]}
