#!/usr/bin/env python3
"""calib_design_m51.py: the M51 calibration set (kit design D2 for the M51's modelled families) -> OUT/calib/pairs.json
and OUT/calib/disjoint.md. Edited copy of calib_design.py (not edited in place); no measured values in it.

Families (form without its split-K, _dg, _i2c, _ck and _sd suffixes; access pattern, split-K and drain are covariates of
the laws): the fp32-accumulation 16x16x16 families the M51 rows and the stage-1 to stage-4 timed sets use, one base 1x1
layer each, chosen in the range of the M51 workload (MobileNetV2/V3, ResNet-50 and the stage-4 60-shape set): small-N
families on the 56-pixel plane with 256 input channels, mid tiles on the 28-pixel plane with 512, the 128-wide tiles with
1024 input channels. Per family a small grid around the base that changes one driver at a time: K (x4, /2), N (x2), output
size (small: fewer groups than the capacity; large), a partly padded N tile; _sd twins on the base layer; im2col (3x3,
stride 1 and 2) for the families with an _i2c form; split-K on a deep-K layer for the families in SPLIT. The direct-gather
(_dg) forms fail the M51 fused-residual gate and are not modelled, so the grid has no dg pairs. Every pair must be
statically eligible (model/eligible.py) and its label must not be any layer of the M51 workload (calib/exclude-labels.txt,
which also holds every blind layer); a candidate base that collides is shifted (Cin - 32, which keeps every K step
aligned) until it does not."""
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
    "amd_t16x32_f32_al": (256, 128, 56), "amd_t16x32_f32_alc": (256, 128, 56),
    "amd_t32x32_f32_al": (256, 128, 56), "amd_t32x64_f32_alc_af": (512, 256, 28),
    "amd_t64x64_f32_alc_af": (512, 512, 28), "amd_t64x64_f32_alc_af_bt": (512, 512, 28),
    "amd_t64x128_f32_alc_af": (1024, 512, 28), "amd_t64x128_f32_alc_af_bt": (1024, 512, 28),
    "amd_t128x64_f32_alc_af": (1024, 512, 28), "amd_t96x128_f32_alc_af": (1024, 512, 28),
    "amd_t128x128_f32_alc": (1024, 512, 28), "amd_t128x128_f32_alc_af": (1024, 512, 28),
    "nvidia_t128x128_f32_alc": (1024, 512, 28),
}
SPLIT = {"amd_t16x32_f32_alc": "amd_t16x32_f32_alc_sk4", "amd_t32x64_f32_alc_af": "amd_t32x64_f32_alc_af_sk2",
         "amd_t64x128_f32_alc_af": "amd_t64x128_f32_alc_af_sd_sk2", "amd_t64x128_f32_alc_af_bt": "amd_t64x128_f32_alc_af_sk2_bt",
         "amd_t128x64_f32_alc_af": "amd_t128x64_f32_alc_af_sk2", "amd_t96x128_f32_alc_af": "amd_t96x128_f32_alc_af_sk2",
         "amd_t128x128_f32_alc": "amd_t128x128_f32_alc_sk2", "amd_t128x128_f32_alc_af": "amd_t128x128_f32_alc_af_sk2",
         "nvidia_t128x128_f32_alc": "nvidia_t128x128_f32_alc_sk2"}
I2C = ("amd_t16x32_f32_alc", "amd_t128x128_f32_alc")   # families whose _i2c forms get the im2col pairs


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
        pw, i2c = pick(fam, "pw"), pick(fam, "i2c")
        cin = free(lambda c: lab(1, 1, 0, c, cout, hw), cin)   # the base layer's Cin, shifted once; variants derive from it
        if pw:
            for d, l in [("base", lab(1, 1, 0, cin, cout, hw)), ("K x4", lab(1, 1, 0, 4 * cin, cout, hw)),
                         ("N x2", lab(1, 1, 0, cin, 2 * cout, hw)), ("K /2", lab(1, 1, 0, cin // 2 // 32 * 32, cout, hw)), ("output small", lab(1, 1, 0, cin, cout, hw // 4)),
                         ("output large", lab(1, 1, 0, cin, cout, hw * 2)),
                         ("N tile partly padded", lab(1, 1, 0, cin, cout - cout // 8, hw))]:
                add(fam, pw, l, d)
            if pick(fam, "pw", sd=True):
                add(fam, pick(fam, "pw", sd=True), lab(1, 1, 0, cin, cout, hw), "drain _sd")
        if i2c and fam in I2C:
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
