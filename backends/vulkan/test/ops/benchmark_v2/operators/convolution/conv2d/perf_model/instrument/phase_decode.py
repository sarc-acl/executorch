#!/usr/bin/env python3
"""phase_decode.py NAME [TAG...]: decodes the phase slots of WORK/phases/NAME/raw/<tag>/prof (layout:
prof_apply.py; profnr mode, so per-wave totals only, no per-step records) and keeps every decoded work group's per-wave totals (OUT/phases/NAME/dec/<tag>.npz, array [group, wave, 11]:
setup, barrier, fetch, mma, store, drain, loop, total, K steps, realtime start, realtime end; cycles, clock ticks).
Checks: the output outside the slots equals the unmodified kernel's (dump binary) and each wave's phases sum to
its cycles. Split-K: the merge skips the slot texels the slices marked (prof_apply.py), so the same check applies. Writes OUT/phases/NAME/dec/<tag>.json."""
import glob
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
import data  # noqa: E402

O = str(data.OUT); NAME = sys.argv[1]; R = f"{O}/phases/{NAME}"
y = yaml.safe_load(open(data.YAML))["conv2d_pw_coopmat"]; DEF = y["parameter_names_with_default_values"]
VAR = {v["NAME"]: {**DEF, **v} for v in y["shader_variants"]}
NAMES = ("setup", "barrier", "fetch", "mma", "store", "drain", "loop")
# Period of the device clock read by clockRealtime2x32EXT, in ns: VkPhysicalDeviceLimits::timestampPeriod of the device.
TICK_NS = float(os.environ.get("PERF_MODEL_TICK_NS", "10.019036293029785"))  # default: the 780M


def out_size(x):
    if isinstance(x, dict):
        if x.get("name") == "output" and "sizes" in x:
            return x["sizes"][-3:]
        x = list(x.values())
    if isinstance(x, list):
        for z in x:
            r = out_size(z)
            if r:
                return r


def decode(tag):
    res = json.load(open(f"{R}/raw/{tag}/prof/result.json"))[0]
    if "execute_nodes" not in res:
        return {"tag": tag, "pass": False, "why": f"not run: {res.get('skip_reason')}"}
    kern = next(n for n in res["execute_nodes"] if "coopmat" in n and "merge" not in n and "im2col" not in n.split("coopmat")[0])
    v = VAR[kern]
    tm, tn, nsg, slices = v["WG_TILE_M"], v["WG_TILE_N"], v["SG_GRID_X"] * v["SG_GRID_Y"], v["K_SLICES"]
    C, H, W = out_size(json.load(open(f"{R}/cases/{tag}-arm.json"))[0]); M = H * W; N4 = -(-C // 4)
    da = sorted(glob.glob(f"{R}/raw/{tag}/dump/out_*_output.f32")); db = sorted(glob.glob(f"{R}/raw/{tag}/prof/out_*_output.f32"))
    if not da or not db:
        return {"tag": tag, "kernel": kern, "pass": False, "why": "no output dump"}
    a = np.fromfile(da[-1], dtype=np.float32); b = np.fromfile(db[-1], dtype=np.float32)
    if a.size != C * H * W or b.size != a.size:
        return {"tag": tag, "kernel": kern, "pass": False, "why": f"sizes {a.size} {b.size}"}
    x, ref = b.reshape(C, H, W), a.reshape(C, H, W); mask = np.zeros(x.shape, np.int32); S = []
    # profnr: no per-step rows are written (g_prof_n = 0), but the slot layout still reserves rec_rows = ceil(16 / tt).

    def texel(m, n4):
        return x[4 * n4: 4 * n4 + 4, m // W, m % W]

    def mark(m, n4):
        mask[4 * n4: 4 * n4 + 4, m // W, m % W] += 1
    for t in range(-(-N4 * 4 // tn)):
        n0 = t * tn // 4; tt = min(tn // 4, N4 - n0)
        for m0 in range(0, M, tm):
            for sl in range(slices):
                # profnr: split-K slots are packed (slice sl at rows sl * nsg ...); a slot row outside the tile is not written
                base = m0 + sl * nsg; wg = []
                for sg in range(nsg):
                    row = base + sg
                    if row >= M or row >= m0 + tm or tt < 5:
                        wg = None; break
                    p = np.concatenate([texel(row, n0 + i) for i in range(5)]).astype(float)
                    for i in range(5):
                        mark(row, n0 + i)
                    wg.append([*(p[:4] * 32), p[4] * 32, p[5] * 32, p[8] * 32, p[6] * 32, p[7],
                               p[12] * 2**20 + p[13] * 1024 + p[14], p[16] * 2**20 + p[17] * 1024 + p[18]])
                if wg and len(wg) == nsg and float(min(q[7] for q in wg)) > 0:
                    S.append(wg)
    stray = int((((x != ref) & ~(np.isnan(x) & np.isnan(ref))) & (mask == 0)).sum())
    collisions = int((mask > 1).sum()) // 4   # texels claimed by two slots (one would overwrite the other)
    if not S:
        return {"tag": tag, "kernel": kern, "pass": False, "why": "no slots decoded"}
    s = np.array(S)
    if not np.isfinite(s).all():
        return {"tag": tag, "kernel": kern, "pass": False, "why": "a counter overflowed its fp16 slot"}
    s[:, :, 7] += 2**20 * np.round((s[:, :, :7].sum(2) - s[:, :, 7]) / 2**20)   # 20-bit total, unwrapped (R2)
    np.savez_compressed(f"{R}/dec/{tag}.npz", s=s)
    per = np.median(s, axis=0); gaps = np.abs(s[:, :, :7].sum(2) - s[:, :, 7]) / s[:, :, 7]
    work = s[:, :, 2] + s[:, :, 3] + s[:, :, 4]               # fetch + matrix + store of each wave, whole kernel
    step_wall = s[:, :, 1] + work + s[:, :, 6]                # barrier + work + loop: the K loop of each wave
    P = 2**30; t0 = s[:, :, 9]; base = t0.min(); st = (t0 - base) % P; en = st + (s[:, :, 10] - t0) % P
    w0, w1 = st.min(1), en.max(1); span = float(w1.max() - w0.min())
    ev = sorted([(float(q), 1) for q in w0] + [(float(q), -1) for q in w1], key=lambda z: (z[0], z[1])); cur = pk = 0
    for _, d in ev:
        cur += d; pk = max(pk, cur)
    dur = (en - st) * TICK_NS * 1e-9
    o = {"tag": tag, "kernel": kern, "C": C, "H": H, "W": W, "subgroups": nsg, "slices": slices, "tile_m": tm, "tile_n": tn,
         "tile_k": v["WG_TILE_K"], "work_groups_decoded": len(S), "stray_differences": stray, "slot_collisions": collisions,
         "sum_gap_max": float(gaps.max()), "sum_gap_median": float(np.median(gaps)), "k_steps": float(np.median(s[:, :, 8])),
         "per_subgroup_median_cycles": [{k: float(q) for k, q in zip(NAMES + ("total",), p[:8])} for p in per],
         "phase_share_mean": {k: float(per[:, i].sum() / per[:, :7].sum()) for i, k in enumerate(NAMES)},
         "group": {  # medians over decoded work groups
             "total_max_wave": float(np.median(s[:, :, 7].max(1))), "slowest_work": float(np.median(work.max(1))),
             "fastest_work": float(np.median(work.min(1))), "loop_wall_wave0": float(np.median(step_wall[:, 0])),
             "loop_wall_max": float(np.median(step_wall.max(1))),
             "setup_max": float(np.median(s[:, :, 0].max(1))), "drain_max": float(np.median(s[:, :, 5].max(1))),
             "loop_ctl_max": float(np.median(s[:, :, 6].max(1))),
             "fetch_of_slowest": float(np.median(s[np.arange(len(s)), work.argmax(1), 2])),
             "mma_of_slowest": float(np.median(s[np.arange(len(s)), work.argmax(1), 3])),
             "store_of_slowest": float(np.median(s[np.arange(len(s)), work.argmax(1), 4])),
             "fetch_max": float(np.median(s[:, :, 2].max(1))), "mma_max": float(np.median(s[:, :, 3].max(1))),
             "store_max": float(np.median(s[:, :, 4].max(1))), "total_sum_mean": float(s[:, :, 7].max(1).mean())},
         "occupancy": {"makespan_us": span * TICK_NS / 1e3, "mean_resident_work_groups": float((w1 - w0).sum() / span) if span else None,
                       "peak_resident_work_groups": pk, "work_group_duration_us_median": float(np.median(w1 - w0)) * TICK_NS / 1e3,
                       "shader_clock_ghz_median": float(np.median(s[:, :, 7] / dur)) / 1e9}}
    o["output_checked"] = True
    o["pass"] = bool(stray == 0 and collisions == 0 and o["sum_gap_max"] <= 0.10)
    if stray:
        o["why"] = f"{stray} output values outside the slots differ from the unmodified kernel"
    elif collisions:
        o["why"] = f"{collisions} slot texels claimed by two slots"
    return o


if __name__ == "__main__":
    os.makedirs(f"{R}/dec", exist_ok=True)
    tags = sys.argv[2:] or sorted(d for d in os.listdir(f"{R}/raw") if os.path.isdir(f"{R}/raw/{d}") and d != "cases")
    for t in tags:
        o = decode(t)
        json.dump(o, open(f"{R}/dec/{t}.json", "w"), indent=1)
        print(t, o.get("kernel", "")[18:-5], "PASS" if o["pass"] else f"FAIL {o.get('why', '')}",
              f"gap {o.get('sum_gap_max', 0):.4f} stray {o.get('stray_differences')} WG {o.get('work_groups_decoded')} "
              f"res {o.get('occupancy', {}).get('peak_resident_work_groups')}" if "sum_gap_max" in o else "")
