#!/usr/bin/env python3
"""calib_design_v2.py extract|design: the v2 calibration set (SPEC-v2, "Calibration v2"). No v2 measurement enters it; the only
timings read are v1's blind screen (development data), for the definition of a short kernel and a design-time time estimator.

extract (needs torch, torchvision): the conv layers of resnet18, resnet50, mobilenet_v2, mobilenet_v3_small, vgg11, mnasnet1_0 and
        googlenet at 224 (networks not in the new blind set) -> WORK/calib2/real-extracted.json.
design  -> WORK/calib2/pairs.json and disjoint.md.
  Layers: the real layers (ungrouped, undilated), plus synthetic neighbours of them (Cin and Cout x2 and /2, plane x2 and /2) where a
          slot finds no real layer. Label-disjoint from v1's calibration and add-on pairs, v1's blind layers and v2's blind layers;
          every pair is admitted by eligible_v2.
  Short kernel: the estimated time is at most the lower third of the times of v1's validated blind screen arms (design estimator: least
          squares on log time over log rounds of work groups, log K steps and log tile area, fitted on that screen only).
  Quota per family (38 modelled families; 13 priced by v1, 25 not): the 11 unpriced families that won or came close in the PM3 screen
          get 4 pairs, the other 14 unpriced get 3, each priced family gets 1 short pair, and two of the priced forms that win most
          get a second. Slots of a family: short, mid, long (plain form), then a variant slot (split-K, im2col or `_sd` form when the
          family has one: the 3-pair families with a variant spend their long slot on it).
  Real shapes are preferred in every slot; ties are broken by use count of the label, then by random.Random(SEED)."""
import collections
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402

SEED = 20261203
NETS = ("resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_small", "vgg11", "mnasnet1_0", "googlenet")
MAX_GFLOP = 20.0
W = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))
V1 = Path(os.environ.get("V1WORK", W))


def extract():
    import torch
    import torchvision.models as tvm
    out = []
    for name in NETS:
        kw = {"aux_logits": False, "init_weights": False} if name == "googlenet" else {}
        m = getattr(tvm, name)(weights=None, **kw).eval()
        names = {id(mod): n for n, mod in m.named_modules()}
        hs = [mod.register_forward_hook(lambda mod, inp, outp, names=names, name=name: out.append(
            {"network": name, "module": names[id(mod)], "cin": mod.in_channels, "cout": mod.out_channels, "kernel": list(mod.kernel_size),
             "stride": list(mod.stride), "padding": list(mod.padding), "dilation": list(mod.dilation), "groups": mod.groups,
             "h": inp[0].shape[2], "w": inp[0].shape[3]})) for mod in m.modules() if isinstance(mod, torch.nn.Conv2d)]
        with torch.no_grad():
            m(torch.randn(1, 3, 224, 224))
        for h in hs:
            h.remove()
    (W / "calib2").mkdir(parents=True, exist_ok=True)
    (W / "calib2/real-extracted.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out), "conv layers of", len(NETS), "networks")


def variant_of(f):
    if f["k_slices"] > 1:
        return f"sk{f['k_slices']}"
    return "i2c" if f["route"] == "i2c" else ("sd" if f["sg_drain"] else "plain")


def forbidden():
    ex = set()
    for p in ("calib/pairs.json", "addon/pairs.json"):
        ex |= {x["label"] for x in json.loads((V1 / p).read_text())["pairs"]}
    ex |= {x["label"] for x in json.loads((V1 / "blind/layers.json").read_text())["layers"]}
    ex |= {x["label"] for x in json.loads((W / "blind/layers.json").read_text())["layers"]}
    return ex


def design():
    import eligible_v2
    import model as cm
    import model2
    import props as props_mod
    props = props_mod.load_props()
    cap = json.loads((data.HW / f"capacity-by-form-{data.DEVICE}.json").read_text()) if (data.HW / f"capacity-by-form-{data.DEVICE}.json").exists() \
        else json.loads((data.HW / "capacity-by-form.json").read_text())
    lim = eligible_v2.limits()
    priced = set(json.loads((data.HW / f"phase-params-{data.DEVICE}.json").read_text())["families"])
    fam = collections.defaultdict(list)
    for a in props:
        fam[model2.family_of(a)].append(a)

    def feats(a, s):
        f = props[a]
        g = cm.geometry(s, f)
        rounds = sum(p["count"] * math.ceil(p["G"] / cap[a]) for p in g["parts"])
        q = sum(g["slice_steps"]) / f["k_slices"]
        return [1.0, math.log(max(rounds, 1)), math.log(max(q, 1)), math.log(f["m"] * f["n"]), math.log(g["dispatches"]), math.log(max(g["merge_texels"], 1.0)) * (f["k_slices"] > 1)]

    scr = [r for r in csv.DictReader(open(V1 / "blind/screen.csv")) if r["validation"] == "PASS" and r["arm"] in props]
    import numpy as np
    X = np.array([feats(r["arm"], data.parse_label(r["label"])) for r in scr])
    y = np.log([float(r["measured_us"]) for r in scr])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    t_short, t_long = (float(x) for x in np.quantile(np.exp(y), [1 / 3, 2 / 3]))

    def est(a, s):
        return float(np.exp(np.array(feats(a, s)) @ beta))

    bad = forbidden()
    real = {}
    for r in json.loads((W / "calib2/real-extracted.json").read_text()):
        if r["groups"] != 1 or r["dilation"] != [1, 1]:
            continue
        lab = f"{r['kernel'][0]}x{r['kernel'][1]} s{r['stride'][0]}x{r['stride'][1]} p{r['padding'][0]}x{r['padding'][1]} d1x1 {r['cin']}-{r['cout']} {r['h']}x{r['w']}"
        real.setdefault(lab, set()).add(r["network"])

    def neighbours(s):
        for kw in ({"cin": s["cin"] * 2}, {"cin": s["cin"] // 2}, {"cout": s["cout"] * 2}, {"cout": s["cout"] // 2},
                   {"h": s["h"] * 2, "w": s["w"] * 2}, {"h": -(-s["h"] // 2), "w": -(-s["w"] // 2)}):
            t = {**s, **kw}
            if t["cin"] < 16 or t["cout"] < 16 or t["h"] < 4 or t["w"] < 1:
                continue
            try:
                n = data.parse_label(data.label_of(t))
            except Exception:  # noqa: BLE001
                continue
            if n["oh"] >= 2 and n["ow"] >= 1 and n["M"] >= 16 and 2.0 * n["M"] * n["N"] * n["K"] <= MAX_GFLOP * 1e9:
                yield n

    layers = {}
    for lab, nets in real.items():
        s = data.parse_label(lab)
        if lab not in bad and 2.0 * s["M"] * s["N"] * s["K"] <= MAX_GFLOP * 1e9:
            layers[lab] = (s, "real", sorted(nets))
    for lab in list(layers):
        for n in neighbours(layers[lab][0]):
            if n["label"] not in bad and n["label"] not in layers:
                layers[n["label"]] = (n, "synthetic", [])
    rng = random.Random(SEED)
    use = collections.Counter()
    pairs = []

    def candidates(forms, slot):
        out = []
        for lab, (s, kind, nets) in sorted(layers.items()):
            for a in forms:
                if eligible_v2.refusal(s, props[a], lim):
                    continue
                t = est(a, s)
                if slot == "short" and t > t_short or slot == "mid" and not t_short < t <= t_long or slot == "long" and t < 2.5 * t_long:
                    continue
                out.append((0 if kind == "real" else 1, use[lab], rng.random(), lab, a, t, kind, nets))
        return sorted(out)

    byl = collections.defaultdict(list)
    for r in scr:
        byl[r["label"]].append((float(r["measured_us"]), r["arm"]))
    close = {f: 9.0 for f in fam}
    for lab, v in byl.items():
        v.sort()
        for t, a in v:
            close[model2.family_of(a)] = min(close[model2.family_of(a)], t / v[0][0])
    unpriced = sorted((f for f in fam if f not in priced), key=lambda f: (close[f], f))
    four, three = unpriced[:11], unpriced[11:]
    two_extra = ["amd_t16x32_f32_alc", "amd_t16x32_f32_al"]

    def vtypes(f):
        """Variant types a family has, in the order im2col, drain `_sd`, split-K (slots take them in this order)."""
        have = {variant_of(props[a]) for a in fam[f]}
        return [v for v in ("i2c", "sd", "sk4", "sk2") if v in have][:3]
    plan = []
    for f in four:
        plan.append((f, ["short", "mid", "long"] + [f"var:{v}" for v in vtypes(f)[:2]]))
    for f in three:
        vt = vtypes(f)
        plan.append((f, ["short", "mid", f"var:{vt[0]}" if vt else "long"]))
    plan += [(f, ["short"]) for f in sorted(priced)] + [(f, ["short"]) for f in two_extra]
    notes = []
    for f, slots in plan:
        used = set()
        for slot in slots:
            if slot.startswith("var:"):
                forms = [a for a in fam[f] if variant_of(props[a]) == slot[4:]] or [a for a in fam[f] if variant_of(props[a]).startswith(slot[4:][:2])]
                c = [x for x in candidates(forms, "any") if x[3] not in used]
            else:
                forms = plain_forms(fam[f], props)
                c = [x for x in candidates(forms, slot) if x[3] not in used]
            if not c:
                notes.append(f"{f}: no candidate for slot {slot}")
                continue
            _, _, _, lab, a, t, kind, nets = c[0]
            used.add(lab)
            use[lab] += 1
            pairs.append({"tag": f"d{len(pairs):03d}", "family": f, "arm": a, "label": lab, "slot": slot, "kind": kind, "networks": nets,
                          "variant": variant_of(props[a]), "est_us": t, "short": t <= t_short})
    assert not {p["label"] for p in pairs} & bad
    assert all(eligible_v2.refusal(layers[p["label"]][0], props[p["arm"]], lim) is None for p in pairs)
    n = len(pairs)
    summary = {"pairs": n, "layers": len({p["label"] for p in pairs}), "short": sum(p["short"] for p in pairs), "real": sum(p["kind"] == "real" for p in pairs),
               "families": len({p["family"] for p in pairs}), "variants": dict(collections.Counter(p["variant"] for p in pairs)),
               "per_family_min": min(collections.Counter(p["family"] for p in pairs if p["family"] in unpriced).values())}
    (W / "calib2").mkdir(exist_ok=True)
    (W / "calib2/pairs.json").write_text(json.dumps({"rule": __doc__, "seed": SEED, "t_short_us": t_short, "t_long_us": t_long, "summary": summary, "pairs": pairs, "notes": notes}, indent=1) + "\n")
    L = ["# Calibration v2 pairs", "", json.dumps(summary), "", "| tag | family | form | layer | slot | kind | networks |", "|---|---|---|---|---|---|---|"]
    L += [f"| {p['tag']} | `{p['family']}` | `{p['arm']}` | {p['label']} | {p['slot']}{' (short)' if p['short'] else ''} | {p['kind']} | {','.join(p['networks'])} |" for p in pairs]
    L += ["", "Notes:"] + [f"- {x}" for x in notes]
    (W / "calib2/disjoint.md").write_text("\n".join(L) + "\n")
    print(summary, notes)


def plain_forms(forms, props):
    return [a for a in forms if variant_of(props[a]) == "plain"]


if __name__ == "__main__":
    {"extract": extract, "design": design}[sys.argv[1] if len(sys.argv) > 1 else "-"]()
