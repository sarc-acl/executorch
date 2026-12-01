#!/usr/bin/env python3
"""res_decode.py NAME [TAG...]: resident work groups of each study case from the residency probe (tools/prof_apply.py res):
per process, each work group's first start and last end on the device clock, the mean (sum of durations / makespan) and
the peak of concurrently running work groups. Writes residency/NAME/summary.json and prints medians over the processes."""
import glob, json, os, re, statistics as st, sys
import numpy as np, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import data  # noqa: E402
OUT = str(data.OUT); NAME = sys.argv[1]; R = f"{OUT}/residency/{NAME}"
TICK_NS = float(os.environ.get("PERF_MODEL_TICK_NS", "10.019036293029785"))  # timestampPeriod of the device; default: the 780M
y = yaml.safe_load(open(data.YAML))["conv2d_pw_coopmat"]; DEF = y["parameter_names_with_default_values"]; VAR = {v["NAME"]: {**DEF, **v} for v in y["shader_variants"]}
def out_size(x):
    if isinstance(x, dict):
        if x.get("name") == "output" and "sizes" in x: return x["sizes"][-3:]
        x = list(x.values())
    if isinstance(x, list):
        for z in x:
            r = out_size(z)
            if r: return r
res = {}
for tag in sys.argv[2:] or sorted(os.listdir(R)):
    if not os.path.isdir(f"{R}/{tag}") or tag == "cases": continue
    C, H, W = out_size(json.load(open(f"{R}/cases/{tag}-arm.json"))[0]); M = H * W; N4 = -(-C // 4); runs = []; kern = None
    for d in sorted(glob.glob(f"{R}/{tag}/r*")):
        kern = next(n for n in json.load(open(f"{d}/result.json"))[0]["execute_nodes"] if "coopmat" in n and "merge" not in n); v = VAR[kern]
        tm, tn, nsg, sl = v["WG_TILE_M"], v["WG_TILE_N"], v["SG_GRID_X"] * v["SG_GRID_Y"], v["K_SLICES"]
        x = np.fromfile(sorted(glob.glob(f"{d}/out_*_output.f32"))[-1], dtype=np.float32).reshape(C, H, W).astype(np.float64); iv = []
        for t in range(-(-N4 * 4 // tn)):
            n0 = t * tn // 4
            if n0 + 1 >= N4: continue
            for m0 in range(0, M, tm):
                for s in range(sl):
                    a, b = [], []
                    for g in range(nsg):
                        row = m0 + s * nsg + g
                        if row >= M: break
                        p = x[4 * n0: 4 * n0 + 8, row // W, row % W]
                        if p[3] != 1 or p[7] != 1: break
                        a.append(p[0] * 2**20 + p[1] * 1024 + p[2]); b.append(p[4] * 2**20 + p[5] * 1024 + p[6])
                    if a: iv.append((a, b))
        P = 2**30; base = min(min(a) for a, _ in iv); S = []
        for a, b in iv:
            u = [(q - base) % P for q in a]; e = [(q - base) % P for q in b]; S.append((min(u), max(e)))
        span = max(e for _, e in S) - min(u for u, _ in S); ev = sorted([(u, 1) for u, _ in S] + [(e, -1) for _, e in S], key=lambda z: (z[0], z[1])); cur = pk = 0
        for _, q in ev: cur += q; pk = max(pk, cur)
        runs.append({"work_groups": len(S), "mean_resident": sum(e - u for u, e in S) / span, "peak_resident": pk, "makespan_us": span * TICK_NS / 1e3})
    res[tag] = {"kernel": kern, "runs": runs, "mean_resident_median": st.median(r["mean_resident"] for r in runs), "peak_resident_median": st.median(r["peak_resident"] for r in runs),
                "peak_resident_max": max(r["peak_resident"] for r in runs), "work_groups": runs[0]["work_groups"]}
    print(f"{tag:40s} {kern[18:-5]:30s} WGs {runs[0]['work_groups']:4d} mean resident {res[tag]['mean_resident_median']:5.1f} peak {res[tag]['peak_resident_median']:.0f} (max {res[tag]['peak_resident_max']}) over {len(runs)} processes")
json.dump(res, open(f"{R}/summary.json", "w"), indent=1)
