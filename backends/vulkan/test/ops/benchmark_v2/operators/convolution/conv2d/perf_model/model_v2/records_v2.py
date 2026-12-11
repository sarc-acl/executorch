"""records_v2.py: the (form, layer) records of the v2 fit, from the local measurement directories.

A pair set is a directory `phases/<name>` with the decoded phase records (dec/<tag>.json), the raw timed processes
(raw/<tag>/{plain,prof}/result.json) and the pairs file that names (tag, arm, label). `rows()` extracts what the kit's fit.py extracts per
admitted pair (same schema: measured phase cycles per work group, G, q, R, plain timing, merge and gather dispatches) and
`plain_table()` keeps the validated plain route time of every runnable pair, whether or not it has a phase record (split-K and
`nvidia_t16x16` pairs have none). Sets: v1 calibration (`calib`), the v1 im2col add-on (`addon`), calibration v2 (`cal2`).
Nothing is typed here: capacities, form properties and parameters come from the local record (PERF_MODEL_DEVICE files)."""
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import model as cm  # noqa: E402
import model2  # noqa: E402
import params as params_mod  # noqa: E402
import props as props_mod  # noqa: E402

V1 = Path(os.environ.get("V1WORK", data.OUT))
W2 = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))
# Largest phase-sum gap of an accepted record: 1 % on the M51; 0.1 % on the 780M (TASK of the 780M port).
GAP_MAX = float(os.environ.get("PERF_MODEL_GAP_MAX", "0.001" if data.DEVICE == "780m" else "0.01"))
SETS = {"calib": (V1, "calib/pairs.json"), "addon": (V1, "addon/pairs.json"), "cal2": (W2, "calib2/pairs.json"),
        # 780M round 2: the second calibration set (K3), loaded only when PERF_MODEL_SETS names it
        "cal3": (W2, "calib3/pairs.json")}


def is_mult(n):
    return "coopmat" in n and "merge" not in n and "im2col" not in n.split("coopmat")[0]


def timed(path, validated):
    p = Path(path)
    if not p.exists():
        return None
    x = json.loads(p.read_text())[0]
    if not x.get("gpu_timestamp_route_us") or (validated and (x.get("validation") or {}).get("status") != "PASS"):
        return None
    return {"route_us": x["gpu_timestamp_route_us"]["p50"], "runs": x.get("benchmark_runs"),
            "shaders": [[b["shader_name"], b["gpu_timestamp_shader_us"]["p50"]] for b in x["shader_breakdown"]]}


def pairs_of(name):
    root, rel = SETS[name]
    return json.loads((root / rel).read_text())["pairs"]


def phase_dir(name):
    return SETS[name][0] / "phases" / name


def rows(name, props=None, caps=None, cus=None):
    """Admitted phase records of a pair set -> (rows, excluded)."""
    props = props or props_mod.load_props()
    caps = caps or json.loads((data.HW / "capacity-by-form.json").read_text())
    cus = cus or model2.residency_scale(params_mod.default())
    D = phase_dir(name)
    pc = data.HW / "props-check.json"
    prof_differs = {x["arm"] for x in json.loads(pc.read_text())["differ"]} if pc.exists() else set()
    # props-pairs.json (optional, 780M): PLAIN against PROF compile statistics of each calibration pair at its own shape.
    # Pipelines are specialized per shape (K steps, unrolling), so where a pair has its own verdict it replaces the form's.
    pp = data.HW / "props-pairs.json"
    pair_equal = {t: v["equal"] for t, v in json.loads(pp.read_text())["pairs"].items()} if pp.exists() else {}
    out, excl = [], []
    for p in pairs_of(name):
        tag, arm = p["tag"], p["arm"]
        form = props[arm]
        s = data.parse_label(p["label"])
        r = {"set": name, "tag": tag, "family": model2.family_of(arm), "arm": arm, "label": p["label"], "pattern": form["route"],
             "drain": "sd" if form["sg_drain"] else "plain"}
        f = D / f"dec/{tag}.json"
        dec = json.loads(f.read_text()) if f.exists() else {"pass": False, "why": "no record"}
        if not dec.get("pass") or "sum_gap_max" not in dec:
            excl.append({**r, "why": dec.get("why") or "phase record failed its output check"})
            continue
        if dec["sum_gap_max"] > GAP_MAX:
            excl.append({**r, "why": f"phase sum gap {dec['sum_gap_max']:.4f} above {GAP_MAX:.1%}"})
            continue
        if (not pair_equal[tag]) if tag in pair_equal else (arm in prof_differs):
            # the PROF build compiles to other VGPRs or shared memory than PLAIN (props-pairs.json at the pair's shape, else
            # props-check.json for the form; 780M port): its phase record does not describe the plain kernel
            excl.append({**r, "why": "PROF build compiles differently from PLAIN (VGPRs or LDS)"})
            continue
        g = cm.geometry(s, form)
        G = g["parts"][0]["G"]
        cap = caps[arm]
        conc = min(G, cap)
        pk = dec["occupancy"]["peak_resident_work_groups"]
        if dec["work_groups_decoded"] == G and pk != conc and data.DEVICE == "780m":
            # every group decoded: the record's peak of resident groups must be min(G, probe capacity), else the
            # instrumentation changed residency (780M port)
            excl.append({**r, "why": f"instrumented peak residency {pk} differs from min(G, capacity) {conc}"})
            continue
        if form["k_slices"] > 1 and dec["work_groups_decoded"] != G and data.DEVICE == "780m":
            # a split-K record enters only with its residency checked, so every group must have decoded (split-K records, 780M)
            excl.append({**r, "why": f"split-K record decoded {dec['work_groups_decoded']} of {G} groups: residency not checked"})
            continue
        q = sum(g["slice_steps"]) / form["k_slices"]
        gr = dec["group"]
        r.update({"G": G, "q": q, "capacity": cap, "resident": conc, "R": conc / cus, "peak_resident_measured": dec["occupancy"]["peak_resident_work_groups"],
                  "mean_resident_measured": dec["occupancy"]["mean_resident_work_groups"], "shader_clock_ghz": dec["occupancy"]["shader_clock_ghz_median"],
                  "sum_gap_max": dec["sum_gap_max"], "groups_decoded": dec["work_groups_decoded"],
                  "measured": {"setup": gr["setup_max"], "drain": gr["drain_max"], "loop": gr["loop_ctl_max"] / q, "fetch": gr["fetch_of_slowest"] / q,
                               "matrix": gr["mma_of_slowest"] / q, "store": gr["store_of_slowest"] / q},
                  "total_wave_cycles": gr["total_max_wave"], "mean_group_cycles": gr["total_sum_mean"]})
        if form["k_slices"] > 1 and dec.get("stray_differences") is None:
            r["splitk_unchecked"] = True
        tm = timed(D / f"raw/{tag}/plain/result.json", True)
        if tm:
            km = [u for n, u in tm["shaders"] if is_mult(n)]
            r["plain_timing"] = tm
            r["merge_us"] = sum(u for n, u in tm["shaders"] if "merge" in n)
            r["gather_us"] = sum(u for n, u in tm["shaders"] if not is_mult(n) and "merge" not in n)
            r["mult_us"] = km[0] if km else None
            r["merge_texels"] = g["merge_texels"]
            r["gathered_texels"] = s["M"] * g["k_packed"] / 4.0 if form["route"] == "i2c" else 0.0
        out.append(r)
    return out, excl


def plain_table(name):
    """{tag: {arm, label, route_us, shaders}} of the pairs whose validated plain timed process exists (any pair, phase record or not)."""
    D = phase_dir(name)
    t = {}
    for p in pairs_of(name):
        tm = timed(D / f"raw/{p['tag']}/plain/result.json", True)
        if tm:
            t[p["tag"]] = {"set": name, "arm": p["arm"], "label": p["label"], "route_us": tm["route_us"], "shaders": tm["shaders"]}
    return t


if __name__ == "__main__":
    for n in sys.argv[1:] or ["calib", "addon"]:
        r, e = rows(n)
        print(n, len(r), "rows,", len(e), "excluded,", len(plain_table(n)), "plain timings")
