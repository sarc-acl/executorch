#!/usr/bin/env python3
"""calib_design.py: the calibration set of design D2 -> OUT/calib/pairs.json and OUT/calib/disjoint.md.

Families (form without its split-K, _dg, _i2c and _sd suffixes; access pattern, split-K and drain are covariates of
the laws): every FP16 family the shipped 780M table uses (cooperative-matrix rows), plus amd_t128x128_f32_alc_af and
amd_t128x128_f32_alc (round-1 forms, the most frequent candidates) and amd_t64x32_f16_alc (overrated by the first
model; the t16x32 families are in the table). Per family a small grid around one base 1x1 layer that changes one
driver at a time: K (x4), N (x2), output size (small: fewer groups than the capacity; large), a partly padded N tile,
and the direct-gather pattern (3x3 stride 1 and stride 2) where the family has a _dg form; _sd twins on the base
layer; im2col for amd_t16x32_f16_alc (the table uses it); split-K on deep-K layers for the families the table uses
split. Every pair must be statically eligible (model/eligible.py) and its label must not be any label the model is
later scored on (calib/exclude-labels.txt); a candidate base that collides is shifted (Cin - 32, which keeps every K step aligned) until it does not."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible  # noqa: E402
import props as evaluate  # noqa: E402

O = data.OUT   # measurement directory

LABEL = re.compile(r"\d+x\d+ s\d+x\d+ p\d+x\d+ d\d+x\d+ \d+-\d+ \d+x\d+")
# family: (base cin, cout, hw) of the 1x1 base layer
FAM = {
    "amd_t16x32_f16_alc": (256, 128, 56), "nvidia_t16x32_f16_alc": (256, 128, 56),
    "amd_t16x32_f16_alc_af": (256, 128, 56), "nvidia_t16x32_f16_alc_af": (256, 128, 56),
    "amd_t64x32_f16_alc": (256, 128, 56),
    "amd_t32x64_f32_alc_af": (512, 256, 28), "amd_t64x64_f32_alc_af": (512, 512, 28),
    "amd_t64x128_f32_alc_af": (1024, 512, 28), "amd_t128x64_f32_alc_af": (1024, 512, 28),
    "amd_t96x128_f32_alc_af_ps": (1024, 512, 28), "amd_t128x128_f32_alc_af": (1024, 512, 28),
    "amd_t128x128_f32_alc": (1024, 512, 28),
}
SPLIT = {"amd_t16x32_f16_alc": "amd_t16x32_f16_alc_sk4", "amd_t64x128_f32_alc_af": "amd_t64x128_f32_alc_af_sd_sk2",
         "amd_t128x128_f32_alc_af": "amd_t128x128_f32_alc_af_sk2", "amd_t32x64_f32_alc_af": "amd_t32x64_f32_alc_af_sd_sk2"}


def lab(k, s, p, cin, cout, hw):
    return f"{k}x{k} s{s}x{s} p{p}x{p} d1x1 {cin}-{cout} {hw}x{hw}"


def excluded():
    """Labels the calibration must not use: every layer the model will later be scored on (survey, hold-outs), one
    label per line in WORK/calib/exclude-labels.txt. On the 780M this was 456 labels."""
    p = O / "calib/exclude-labels.txt"
    return {x.strip() for x in p.read_text().splitlines() if x.strip()} if p.exists() else set()


def main():
    props = evaluate.load_props()
    ex = excluded()
    pairs, notes = [], []

    def add(fam, arm, label, driver):
        if arm not in props:
            notes.append(f"{arm}: no static properties (not a saved form), skipped"); return
        s = data.parse_label(label)
        while label in ex:   # shift Cin down by 32 until the label is free (the driver keeps its direction)
            s = data.parse_label(data.label_of({**s, "cin": s["cin"] - 32}))
            label = s["label"]
        ok, why = eligible.eligible(s, props[arm])
        if not ok:
            notes.append(f"{arm} on {label}: not eligible ({why}), skipped"); return
        pairs.append({"tag": f"c{len(pairs):03d}", "family": fam, "arm": arm, "label": label, "driver": driver})

    def free(make, cin):
        while make(cin) in ex:
            cin -= 32
        return cin
    import re as _re

    def fam_of(a):
        return _re.sub(r"_(sk\d|dg|i2c|ck|sd)(?=_|$)", "", _re.sub(r"_(sk\d|dg|i2c|ck|sd)(?=_|$)", "", a))
    saved = {a: x for a, x in props.items() if x.get("aco") and fam_of(a) in FAM}

    def pick(fam, route, sd=False, sk=1):
        c = [a for a, x in saved.items() if fam_of(a) == fam and x["route"] == route and x["k_slices"] == sk
             and x["sg_drain"] == sd]
        return min(c, key=lambda a: (len(a), a)) if c else None
    for fam, (cin, cout, hw) in FAM.items():
        pw, dg, i2c = pick(fam, "pw"), pick(fam, "dg"), pick(fam, "i2c")
        cin = free(lambda c: lab(1, 1, 0, c, cout, hw), cin)   # the base layer's Cin, shifted once; variants derive from it
        if pw:
            for d, l in [("base", lab(1, 1, 0, cin, cout, hw)), ("K x4", lab(1, 1, 0, 4 * cin, cout, hw)),
                         ("N x2", lab(1, 1, 0, cin, 2 * cout, hw)), ("output small", lab(1, 1, 0, cin, cout, hw // 4)),
                         ("output large", lab(1, 1, 0, cin, cout, hw * 2)),
                         ("N tile partly padded", lab(1, 1, 0, cin, cout - cout // 8, hw))]:
                add(fam, pw, l, d)
            if pick(fam, "pw", sd=True):
                add(fam, pick(fam, "pw", sd=True), lab(1, 1, 0, cin, cout, hw), "drain _sd")
        if dg:
            for d, l in [("direct gather 3x3 s1", lab(3, 1, 1, cin // 2, cout, hw)),
                         ("direct gather 3x3 s2", lab(3, 2, 1, cin // 2, cout, 2 * hw)),
                         ("direct gather 3x3 s1, output small", lab(3, 1, 1, cin // 2, cout, hw // 4)),
                         ("direct gather 3x3 s1, K x4", lab(3, 1, 1, 2 * cin, cout, hw))]:
                add(fam, dg, l, d)
            if pick(fam, "dg", sd=True):
                add(fam, pick(fam, "dg", sd=True), lab(3, 1, 1, cin // 2, cout, hw), "direct gather 3x3 s1, drain _sd")
        if i2c and fam == "amd_t16x32_f16_alc":
            add(fam, i2c, lab(3, 1, 1, (cin // 64) * 32, cout, hw // 2), "im2col 3x3 s1")
            add(fam, i2c, lab(3, 2, 1, (cin // 64) * 32, cout, hw), "im2col 3x3 s2")
        for sk in (2, 4):
            for sd in (False, True):
                f = pick(fam, "pw", sd=sd, sk=sk)
                if f and fam in SPLIT and f == SPLIT[fam]:
                    add(fam, f, lab(1, 1, 0, 8 * cin, cout, 7), "split-K, deep K and few pixels")
                    add(fam, pick(fam, "pw", sd=sd) or pw, lab(1, 1, 0, 8 * cin, cout, 7), "same layer unsplit")
    labels = sorted({p["label"] for p in pairs})
    assert not set(labels) & ex
    out = {"rule": __doc__, "pairs": pairs, "skipped": notes, "excluded_label_count": len(ex),
           "families": sorted(FAM)}
    (O / "calib").mkdir(exist_ok=True)
    (O / "calib/pairs.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# Calibration pairs: disjointness (D2)", "",
         f"`tools/calib_design.py`. {len(pairs)} pairs on {len(labels)} layers, {len(FAM)} families.", "",
         f"Excluded labels: {len(ex)} (calib/exclude-labels.txt). Intersection with the calibration layers: "
         f"{len(set(labels) & ex)}.", "",
         "| tag | family | form | layer | driver |", "|---|---|---|---|---|"]
    L += [f"| {p['tag']} | `{p['family']}` | `{p['arm']}` | {p['label']} | {p['driver']} |" for p in pairs]
    L += ["", "Skipped while building the grid:", ""] + [f"- {n}" for n in notes]
    (O / "calib/disjoint.md").write_text("\n".join(L) + "\n")
    print(len(pairs), "pairs,", len(labels), "layers,", len(notes), "skipped; excluded labels", len(ex))


if __name__ == "__main__":
    main()
