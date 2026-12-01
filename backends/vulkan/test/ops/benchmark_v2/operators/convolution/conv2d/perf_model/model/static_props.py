"""Static properties of every FP16 cooperative-matrix form, generated, not typed.

From the yaml at the table commit (conv2d_pw_coopmat.yaml): tile M and N, K step, subgroup grid, subgroup size,
accumulator type, split-K slices, route flags (DIRECT, I2C, SG_DRAIN, A_PAD_SINK), and the derived per-subgroup MMA
counts, operand reuse and drain passes (the wrapper's formula, conv2d_pw_coopmat.glsl lines 44 to 50).
From compile statistics (RADV_DEBUG=shaders,shaderstats dumps of the HEAD binary, aco/<dir>/<i>.dump.gz): the
cooperative-matrix shader's VGPRs, LDS bytes, ACO's subgroups per SIMD, workgroup size, subgroup size, and its
s_barrier and v_wmma counts.

    static_props.py [STATS_DIR...]   # writes data/static-props.json and data/static-props.md
"""
import gzip
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

MMA = 16
# Compile-only captures (review round 2, S1): no prepack, no dispatch. aco/stats (round 0) is kept as a log only.
COMPLIANT_DIRS = ("aco/stats-co", "aco/holdout3-co", "aco/holdout5-co", "aco/holdout6-co")  # holdout5-co: review round 7, new layers only


def yaml_variants(text=None):
    """{short name: switches} of every conv2d_pw_coopmat variant (defaults applied)."""
    import yaml
    y = yaml.safe_load(text if text is not None else data.YAML.read_text())["conv2d_pw_coopmat"]
    base = y["parameter_names_with_default_values"]
    out = {}
    for v in y["shader_variants"]:
        sw = {**base, **v}
        out[v["NAME"].removeprefix("conv2d_pw_coopmat_").removesuffix("_half")] = sw
    return out


def derived(sw):
    m, n, k = int(sw["WG_TILE_M"]), int(sw["WG_TILE_N"]), int(sw["WG_TILE_K"])
    gx, gy, sg = int(sw["SG_GRID_X"]), int(sw["SG_GRID_Y"]), int(sw["SUBGROUP_SIZE"])
    mma_m, mma_n = int(sw.get("MMA_M", MMA)), int(sw.get("MMA_N", MMA))
    a, b = m // gy // mma_m, n // gx // mma_n
    acc = str(sw["ACC_TYPE"])
    acc_bytes = 4 if acc == "f32" else 2
    budget = 32768
    drain_g = max(g for g in (1, 2, 4, 8, 16) if a % g == 0 and gy * mma_m * g * n * acc_bytes <= budget)
    route = "dg" if sw.get("DIRECT") is True else "i2c" if sw.get("I2C") is True else "pw"
    return {"m": m, "n": n, "k": k, "sg_grid": [gx, gy], "subgroups": gx * gy, "subgroup_size": sg,
            "wg": gx * gy * sg, "mma": [mma_m, mma_n], "mma_per_sg": [a, b], "reuse": 2 * a * b / (a + b),
            "acc": acc, "acc_bytes": acc_bytes, "k_slices": int(sw["K_SLICES"]), "route": route,
            "sg_drain": sw.get("SG_DRAIN") is True, "aligned": sw.get("ALIGNED") is True,
            "clamp_n": sw.get("CLAMP_N") is True, "async_a": sw.get("ASYNC_A") is True,
            "pad_sink": sw.get("A_PAD_SINK") is True, "drain_g": drain_g, "drain_passes": a // drain_g}


def parse_dump(path):
    """Statistics of the cooperative-matrix shader in one dump: the shader whose listing has v_wmma."""
    text = gzip.open(path, "rt", errors="replace").read() if str(path).endswith(".gz") else open(path).read()
    parts = text.split("*** SHADER STATS ***")
    found = []
    for i in range(1, len(parts)):
        prev = parts[i - 1]
        # The listing of this shader is the text after the previous statistics block.
        listing = prev.split("********************")[-1] if i > 1 else prev
        wmma = len(re.findall(r"\bv_wmma", listing))
        if not wmma:
            continue
        stats = dict(re.findall(r"^([A-Za-z][A-Za-z /]+): (\d+)$", parts[i].split("********************")[0], re.M))
        sg = re.findall(r"api_subgroup_size: (\d+)", listing)
        wg = re.findall(r"workgroup_size: ([\d, ]+)", listing)
        found.append({"vgprs": int(stats["VGPRs"]), "spilled_vgprs": int(stats.get("Spilled VGPRs", 0)),
                      "lds": int(stats["LDS size"]), "aco_waves": int(stats["Subgroups per SIMD"]),
                      "sgprs": int(stats["SGPRs"]), "instructions": int(stats["Instructions"]),
                      "wg": [int(x) for x in wg[-1].split(",")] if wg else None,
                      "subgroup_size": int(sg[-1]) if sg else None,
                      "wmma": wmma, "s_barrier": len(re.findall(r"\bs_barrier\b", listing))})
    return found


def build(stats_dirs):
    variants = yaml_variants()
    arms = []  # every form with a compile capture (the 780M run also listed every timed form of its survey)
    props, problems, per_case = {}, [], {}
    for sd in stats_dirs:
        sd = Path(sd)
        for e in json.loads((sd / "index.json").read_text()):
            rc = (sd / f"{e['i']}.rc").read_text().strip()
            st = parse_dump(sd / f"{e['i']}.dump.gz") if rc == "0" else []
            per_case.setdefault(e["arm"], []).append({"label": e["label"], "rc": rc, "stats": st, "dir": str(sd),
                                                      "dump": str((sd / f"{e['i']}.dump.gz").relative_to(data.OUT))})
    for arm in sorted(set(arms) | set(per_case)):
        p = {"arm": arm, **derived(variants[arm])}
        cs = [c for c in per_case.get(arm, []) if len(c["stats"]) == 1]
        # The fallback capture (A8): the one on the survey layer of largest K (first directory only, so later per-shape
        # captures never change it); every per-layer capture is kept apart.
        first_dir = str(stats_dirs[0])
        cs.sort(key=lambda c: (c["dir"] != first_dir, -data.parse_label(c["label"])["K"], c["label"]))
        if cs:
            s0 = cs[0]["stats"][0]
            keys = ("vgprs", "lds", "aco_waves", "wg", "subgroup_size", "s_barrier", "wmma")
            same = all({k: c["stats"][0][k] for k in keys} == {k: s0[k] for k in keys} for c in cs)
            if not same:
                problems.append(f"{arm}: statistics differ between layers "
                                f"{[(c['label'], {k: c['stats'][0][k] for k in keys}) for c in cs]}")
            p["aco"] = {**s0, "layers": [c["label"] for c in cs], "dumps": [c["dump"] for c in cs],
                        "same_on_all_layers": same, "fallback_layer": cs[0]["label"]}
            p["aco_by_layer"] = {c["label"]: {k: c["stats"][0][k] for k in ("vgprs", "lds", "aco_waves", "spilled_vgprs")}
                                 | {"dump": c["dump"]} for c in cs}
            if s0["wg"] and s0["wg"][0] * s0["wg"][1] * s0["wg"][2] != p["wg"]:
                problems.append(f"{arm}: ACO workgroup size {s0['wg']} differs from the yaml's {p['wg']}")
            if s0["subgroup_size"] != p["subgroup_size"]:
                problems.append(f"{arm}: ACO subgroup size {s0['subgroup_size']} differs from the yaml's "
                                f"{p['subgroup_size']}")
        else:
            p["aco"] = None
            problems.append(f"{arm}: no compile statistics ({[(c['label'], c['rc'], len(c['stats'])) for c in per_case.get(arm, [])]})")
        props[arm] = p
    return props, problems


def aco_on(p, label):
    """Compile statistics of form p on layer `label`: the capture on that layer when there is one, otherwise the
    fallback capture (A8, the layer of largest K among the captures). Returns ({vgprs, lds}, source)."""
    by = p.get("aco_by_layer") or {}
    if label in by:
        return {"vgprs": by[label]["vgprs"], "lds": by[label]["lds"]}, "same layer: " + by[label]["dump"]
    a = p["aco"]
    return {"vgprs": a["vgprs"], "lds": a["lds"]}, "fallback: " + (a.get("fallback_layer") or a["layers"][0])


def crosscheck(props):
    """Against a second set of saved row statistics of the same binary, when there is one: VGPRs and LDS per variant."""
    if not (data.OUT / "cases/rows/index.json").exists():
        return []
    rows = json.loads((data.OUT / "cases/rows/index.json").read_text())
    out = []
    for r in rows:
        arm = r["variant"].removeprefix("conv2d_pw_coopmat_").removesuffix("_half")
        dump = data.OUT / "aco/rows" / f"{r['i']}.dump.gz"
        if arm not in props or not props[arm]["aco"] or not dump.exists():
            continue
        st = parse_dump(dump)
        if len(st) != 1:
            continue
        a = props[arm]["aco"]
        out.append({"arm": arm, "label": r["shape"], "saved": [st[0]["vgprs"], st[0]["lds"]],
                    "new": [a["vgprs"], a["lds"]], "equal": [st[0]["vgprs"], st[0]["lds"]] == [a["vgprs"], a["lds"]]})
    return out


def main():
    dirs = sys.argv[1:] or [str(data.OUT / d) for d in COMPLIANT_DIRS if (data.OUT / d / "index.json").exists()]
    props, problems = build(dirs)
    xc = crosscheck(props)
    (data.OUT / "data").mkdir(exist_ok=True)
    (data.OUT / "data/static-props.json").write_text(json.dumps(
        {"source": dirs, "yaml": str(data.YAML), "props": props, "problems": problems, "crosscheck_hw_rows": xc},
        indent=1) + "\n")
    lines = ["# Static properties of the FP16 forms (generated by model/static_props.py)", "",
             f"Forms: {len(props)}. With compile statistics: {sum(1 for p in props.values() if p['aco'])}. "
             f"Without: {', '.join(a for a, p in props.items() if not p['aco']) or 'none'}.", "",
             f"Cross-check against HW's saved row dumps (same binary): {sum(x['equal'] for x in xc)} of {len(xc)} "
             "(variant, layer) pairs have equal VGPRs and LDS.", "",
             "| form | route | tile m x n | K step | subgroups | wg | MMA per subgroup | reuse | acc | split-K | drain "
             "passes | VGPRs | LDS B | ACO waves/SIMD | s_barrier | v_wmma |", "|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a, p in props.items():
        s = p["aco"] or {}
        lines.append(f"| `{a}` | {p['route']} | {p['m']}x{p['n']} | {p['k']} | {p['subgroups']} | {p['wg']} | "
                     f"{p['mma_per_sg'][0]}x{p['mma_per_sg'][1]} | {p['reuse']:.2f} | {p['acc']} | {p['k_slices']} | "
                     f"{'sd' if p['sg_drain'] else p['drain_passes']} | {s.get('vgprs', '-')} | {s.get('lds', '-')} | "
                     f"{s.get('aco_waves', '-')} | {s.get('s_barrier', '-')} | {s.get('wmma', '-')} |")
    lines += ["", "Problems: " + ("none" if not problems else ""), *[f"- {x}" for x in problems]]
    (data.OUT / "data/static-props.md").write_text("\n".join(lines) + "\n")
    print(f"{len(props)} forms, {sum(1 for p in props.values() if p['aco'])} with statistics, "
          f"{len(problems)} problems; crosscheck {sum(x['equal'] for x in xc)}/{len(xc)}")
    for x in problems[:10]:
        print(" ", x[:300])


if __name__ == "__main__":
    main()
