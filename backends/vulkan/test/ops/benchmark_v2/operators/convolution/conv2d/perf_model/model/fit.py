#!/usr/bin/env python3
"""fit.py: OUT/phase-params-780m.json and OUT/calib/fit.md from the calibration records only (design D3; no end-to-end
time of any test, hold-out or survey layer is read).

Inputs: calib/pairs.json; phases/calib/dec/<tag>.json (tools/phase_decode.py); the compile statistics of the plain
(phases/calib/co-plain) and the instrumented form (phases/calib/co-prof); the validated timed processes of the plain form and
the timed process of the instrumented form from the phase loop (phases/calib/raw/<tag>/{plain,prof}); HW's P8 (dispatch start-up) through CM's parameter reader.

Per pair:
  - residency: capacity of the plain and of the instrumented form (CM Model.capacity from VGPRs and shared memory);
    a pair whose capacity changed is excluded and listed; the phase run's measured peak resident groups is reported
    next to min(G, capacity);
  - phase sum: the largest gap between a wave's phase sum and its kernel cycles must be at most 1 %, else excluded;
  - measured per work group (medians over decoded groups): setup, drain and loop control of the slowest wave, and the
    fetch, matrix and store cycles of the group's slowest wave (largest fetch + matrix + store), per K step (q = the
    group's K steps); composition check: setup + fetch + matrix + store + loop + drain of those against the longest
    wave's kernel cycles;
  - barrier (derived, not fitted): slowest wave's work minus wave 0's work, against wave 0's measured barrier cycles;
  - conversion: kappa = GPU time (p50 of the timestamps) of the multiply dispatch of the plain form, from its validated
    timed process in the phase loop (5 runs, procedure C1's case, right after the phase record) x 1000 / (G x mean
    cycles of a group / min(G, capacity)) [ns per cycle]; the instrumented kernel's own time gives the overhead.
Laws (per family; fetch per access pattern, drain per drain type): value = a + b R, R = min(G, capacity) / CUS (the device parameter P11.cu_count_query, else 12), least
squares over the family's admitted pairs; b = 0 when the pairs have a single R. Residual = RMS of the relative error on
those pairs; above 15 % the law is not established and the model uses the nearest pair's value. Conversion: median
kappa over all admitted pairs. Merge (split-K) and gather (im2col): ns per texel of the merge and producer dispatches of
the calibration pairs, from the GPU timestamps of their validated plain timed processes (dispatch-time terms, like
kappa; no phase record is involved, so the split-K pairs whose phase records cannot be validated still give them), median."""
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aco_classes  # noqa: E402
import data  # noqa: E402
import props as evaluate  # noqa: E402

OUT = data.OUT
import model as cm  # noqa: E402
import model2  # noqa: E402
import params as params_mod  # noqa: E402

LAW_MAX = 0.15
GAP_MAX = 0.01


def cap_of(Mcm, form, aco):
    return Mcm.capacity(form, aco["vgprs"], aco["lds"])[0]


def is_mult(n):
    return "coopmat" in n and "merge" not in n and "im2col" not in n.split("coopmat")[0]


def timed(path, validated):
    """Route-interval p50 and per-shader p50 (us) of one timed process (json_full); validated: its validation must PASS."""
    if not Path(path).exists():
        return None
    x = json.loads(Path(path).read_text())[0]
    if not x.get("gpu_timestamp_route_us") or (validated and (x.get("validation") or {}).get("status") != "PASS"):
        return None
    return {"route_us": x["gpu_timestamp_route_us"]["p50"], "validation": (x.get("validation") or {}).get("status"),
            "runs": x.get("benchmark_runs"), "shaders": [[b["shader_name"], b["gpu_timestamp_shader_us"]["p50"]] for b in x["shader_breakdown"]]}


def lsq(xs, ys):
    if len(set(round(x, 9) for x in xs)) < 2:
        return st.mean(ys), 0.0
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def main(name="calib", kinds=("calib1", "calib1-r2")):
    P = params_mod.default(); Mcm = cm.Model(P); cus = model2.residency_scale(P)
    props = evaluate.load_props()
    pairs = json.loads((OUT / "calib/pairs.json").read_text())["pairs"]
    D = OUT / "phases" / name
    # Capacity (resident work groups) of each form. With RADV compile captures (co-plain, co-prof): the residency rule
    # on the form's VGPRs and shared memory. Without them (a driver that prints no such statistics): the measured
    # peak of the residency probe per form, OUT/capacity-by-form.json {form: groups}; it is then written into the
    # parameter file and model2 uses it as is.
    caps = json.loads((OUT / "capacity-by-form.json").read_text()) if (OUT / "capacity-by-form.json").exists() else None
    idx = {e["tag"]: e["i"] for e in json.loads((D / "co-plain/index.json").read_text())} if caps is None else {}
    rows, excluded = [], []
    dispatch = []   # merge and im2col producer dispatches: from the validated plain timing of every pair (phase admission aside)
    for p in pairs:
        tmp = timed(D / f"raw/{p['tag']}/plain/result.json", True)
        if tmp:
            fm = props[p["arm"]]; gg = cm.geometry(data.parse_label(p["label"]), fm)
            dispatch.append({"tag": p["tag"], "merge_us": sum(u for n, u in tmp["shaders"] if "merge" in n), "merge_texels": gg["merge_texels"],
                             "gather_us": sum(u for n, u in tmp["shaders"] if not is_mult(n) and "merge" not in n),
                             "gathered_texels": data.parse_label(p["label"])["M"] * gg["k_packed"] / 4.0 if fm["route"] == "i2c" else 0.0})
    for p in pairs:
        tag, arm = p["tag"], p["arm"]; form = props[arm]; s = data.parse_label(p["label"])
        dec = json.loads((D / f"dec/{tag}.json").read_text()) if (D / f"dec/{tag}.json").exists() else {"pass": False, "why": "no record"}
        if caps is None:
            i = idx[tag]
            aco_p = aco_classes.parse(D / f"co-plain/{i}.dump.gz", form["wg"]) if (D / f"co-plain/{i}.rc").read_text().strip() == "0" else None
            aco_i = aco_classes.parse(D / f"co-prof/{i}.dump.gz", form["wg"]) if (D / f"co-prof/{i}.rc").read_text().strip() == "0" else None
        else:
            aco_p = aco_i = {"vgprs": None, "lds": None} if arm in caps else None
        r = {"tag": tag, "family": model2.family_of(arm), "arm": arm, "label": p["label"], "driver": p["driver"],
             "pattern": form["route"], "drain": "sd" if form["sg_drain"] else "plain"}
        if not dec.get("pass") or aco_p is None or aco_i is None:
            excluded.append({**r, "why": dec.get("why") or "phase record failed its output check" if not dec.get("pass") else "no compile statistics or capacity"}); continue
        g = cm.geometry(s, form)
        cp, ci = (cap_of(Mcm, form, aco_p), cap_of(Mcm, form, aco_i)) if caps is None else (caps[arm], caps[arm])
        G = g["parts"][0]["G"]; conc = min(G, cp); q = sum(g["slice_steps"]) / form["k_slices"]
        r.update({"G": G, "q": q, "capacity_plain": cp, "capacity_instrumented": ci, "resident": conc, "R": conc / cus,
                  "vgprs": [aco_p["vgprs"], aco_i["vgprs"]], "lds": [aco_p["lds"], aco_i["lds"]],
                  "peak_resident_measured": dec["occupancy"]["peak_resident_work_groups"],
                  "mean_resident_measured": dec["occupancy"]["mean_resident_work_groups"],
                  "shader_clock_ghz": dec["occupancy"]["shader_clock_ghz_median"], "sum_gap_max": dec["sum_gap_max"],
                  "groups_decoded": dec["work_groups_decoded"],
                  "k_steps_recorded": dec["k_steps"]})
        if cp != ci:
            excluded.append({**r, "why": f"instrumentation changed the capacity {cp} -> {ci}"}); continue
        if dec["sum_gap_max"] > GAP_MAX:
            excluded.append({**r, "why": f"phase sum gap {dec['sum_gap_max']:.4f} above 1 %"}); continue
        gr = dec["group"]
        r["measured"] = {"setup": gr["setup_max"], "drain": gr["drain_max"], "loop": gr["loop_ctl_max"] / q,
                         "fetch": gr["fetch_of_slowest"] / q, "matrix": gr["mma_of_slowest"] / q, "store": gr["store_of_slowest"] / q}
        comp = gr["setup_max"] + gr["fetch_of_slowest"] + gr["mma_of_slowest"] + gr["store_of_slowest"] + gr["loop_ctl_max"] + gr["drain_max"]
        r["composition"] = {"composed": comp, "kernel_cycles_longest_wave": gr["total_max_wave"], "ratio": comp / gr["total_max_wave"]}
        w = dec["per_subgroup_median_cycles"]
        work = [x["fetch"] + x["mma"] + x["store"] for x in w]
        r["barrier"] = {"derived_wave0": max(work) - work[0], "measured_wave0": w[0]["barrier"],
                        "matrix_slowest_over_fastest": max(x["mma"] for x in w) / max(1.0, min(x["mma"] for x in w))}
        tm = timed(D / f"raw/{tag}/plain/result.json", True)
        ti = timed(D / f"raw/{tag}/prof/result.json", False)
        if tm:
            km = [u for n, u in tm["shaders"] if is_mult(n)]
            r["plain_timing"] = tm
            r["instrumented_timing"] = ti
            r["instrumentation_overhead"] = ([u for n, u in ti["shaders"] if is_mult(n)][0] / km[0]) if ti and km else None
            r["kappa"] = km[0] * 1000.0 / (G * gr["total_sum_mean"] / conc) if km else None
            r["merge_us"] = sum(u for n, u in tm["shaders"] if "merge" in n)
            r["gather_us"] = sum(u for n, u in tm["shaders"] if not is_mult(n) and "merge" not in n)
            r["merge_texels"] = g["merge_texels"]; r["gathered_texels"] = s["M"] * g["k_packed"] / 4.0 if form["route"] == "i2c" else 0.0
        else:
            r["kappa"] = None
        rows.append(r)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    out = {"source": "model2/fit.py from the calibration phase records (phases/calib), compile statistics and calibration sessions",
           "law_form": "value = a + b R, R = min(G, capacity) / residency_scale (resident work groups per CU)", "residency_scale": cus, "residual": "RMS relative error on the family's admitted calibration pairs",
           "not_established_above": LAW_MAX, "families": {}, "excluded_pairs": excluded}
    for f, rr in sorted(fams.items()):
        laws = {}
        groups = {"setup": rr, "matrix": rr, "store": rr, "loop": rr}
        for pat in sorted({r["pattern"] for r in rr}):
            groups[f"fetch.{pat}"] = [r for r in rr if r["pattern"] == pat]
        for dr in sorted({r["drain"] for r in rr}):
            groups[f"drain.{dr}"] = [r for r in rr if r["drain"] == dr]
        for k, sub in groups.items():
            ph = k.split(".")[0]
            xs = [r["R"] for r in sub]; ys = [r["measured"][ph] for r in sub]
            a, b = lsq(xs, ys)
            rel = [((a + b * x) - y) / y for x, y in zip(xs, ys) if y > 0]
            rms = math.sqrt(sum(e * e for e in rel) / len(rel)) if rel else None
            laws[k] = {"a": a, "b": b, "free_numbers": 2 if len(set(round(x, 9) for x in xs)) > 1 else 1, "pairs": len(sub),
                       "residual_rms": rms, "residual_max": max((abs(e) for e in rel), default=None),
                       "established": rms is not None and rms <= LAW_MAX,
                       "points": [{"tag": r["tag"], "R": r["R"], "q": r["q"], "value": r["measured"][ph]} for r in sub]}
        out["families"][f] = {"pairs": [r["tag"] for r in rr], "laws": laws}
    ks = [r["kappa"] for r in rows if r.get("kappa")]
    out["conversion"] = {"ns_per_cycle": st.median(ks) if ks else None, "pairs": len(ks),
                         "p10": evaluate.q(ks, 0.1) if ks else None, "p90": evaluate.q(ks, 0.9) if ks else None,
                         "min": min(ks) if ks else None, "max": max(ks) if ks else None,
                         "by_family": {f: st.median([r["kappa"] for r in rr if r.get("kappa")]) for f, rr in fams.items() if any(r.get("kappa") for r in rr)}}
    mg = [r["merge_us"] * 1000 / r["merge_texels"] for r in dispatch if r["merge_us"] and r["merge_texels"]]
    ga = [r["gather_us"] * 1000 / r["gathered_texels"] for r in dispatch if r["gather_us"] and r["gathered_texels"]]
    out["merge"] = {"ns_per_texel": st.median(mg), "pairs": len(mg), "values": mg} if mg else None
    out["gather"] = {"ns_per_texel": st.median(ga), "pairs": len(ga), "values": ga} if ga else None
    out["start_us_per_dispatch"] = P.v("P8.onewg.batch200")
    if caps is not None:
        out["capacity_by_form"] = caps
    out["rows"] = rows
    (OUT / f"phase-params-{data.DEVICE}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(rows), "pairs admitted,", len(excluded), "excluded; conversion", out["conversion"]["ns_per_cycle"])
    return out


if __name__ == "__main__":
    main()
