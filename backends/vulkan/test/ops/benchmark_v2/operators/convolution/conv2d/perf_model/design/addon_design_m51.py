#!/usr/bin/env python3
"""addon_design_m51.py: the M51 im2col add-on calibration set (PM3 step 3.2) -> OUT/addon/pairs.json and OUT/addon/disjoint.md.

The gather law is fitted per plane size, and the PM2 calibration holds four im2col pairs (two families, two planes each). This set adds
about 15 im2col pairs of the same two families (the im2col forms of the t16x32 and the t128x128 tile) that change one property at a
time around a base layer (3x3, stride 1, padding 1, 64 input channels, 128 output channels, 28-pixel plane): the plane size (up to the
largest planes of the workload, where the 780M's gather law was 1.9 to 3.3 times too low), the input channels, the kernel (5x5, 1x7) and
the stride. No measured value enters the design. Every pair must be statically eligible (model/eligible.py), and its label must be in
none of: the blind set, the 119 calibration pairs, the workload exclusion list (calib/exclude-labels.txt)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible  # noqa: E402
import props as evaluate  # noqa: E402

O = data.OUT
A, B = "amd_t16x32_f32_alc_i2c", "amd_t128x128_f32_alc_i2c"


def lab(k, s, p, cin, cout, hw, kw=None):
    kw = kw or k
    return f"{k}x{kw} s{s}x{s} p{p[0]}x{p[1]} d1x1 {cin}-{cout} {hw}x{hw}"


S3, P1 = (3, 1), (1, 1)
DESIGN = [
    # (arm, label, changed property)
    (A, lab(3, 1, P1, 64, 128, 28), "base (t16x32)"),
    (A, lab(3, 1, P1, 64, 128, 7), "plane 7"),
    (A, lab(3, 1, P1, 64, 128, 56), "plane 56"),
    (A, lab(3, 1, P1, 64, 128, 112), "plane 112"),
    (A, lab(3, 1, P1, 64, 128, 160), "plane 160"),
    (A, lab(3, 1, P1, 32, 128, 224), "plane 224, Cin 32"),
    (A, lab(3, 1, P1, 192, 128, 28), "Cin 192"),
    (A, lab(5, 1, (2, 2), 64, 128, 28), "kernel 5x5"),
    (A, lab(1, 1, (0, 3), 64, 128, 28, kw=7), "kernel 1x7"),
    (A, lab(3, 2, P1, 64, 128, 56), "stride 2 (output plane of the base)"),
    (B, lab(3, 1, P1, 64, 128, 28), "base (t128x128)"),
    (B, lab(3, 1, P1, 64, 128, 56), "plane 56"),
    (B, lab(3, 1, P1, 64, 128, 160), "plane 160"),
    (B, lab(3, 1, P1, 32, 128, 224), "plane 224, Cin 32"),
    (B, lab(5, 1, (2, 2), 64, 128, 28), "kernel 5x5"),
]


def main():
    props = evaluate.load_props()
    ex = {x.strip() for x in (O / "calib/exclude-labels.txt").read_text().splitlines() if x.strip()}
    calib = {p["label"] for p in json.loads((O / "calib/pairs.json").read_text())["pairs"]}
    blind = {x["label"] for x in json.loads((O / "blind/layers.json").read_text())["layers"]}
    pairs = []
    for arm, label, driver in DESIGN:
        s = data.parse_label(label)
        ok, why = eligible.eligible(s, props[arm])
        assert ok, (arm, label, why)
        assert label not in ex and label not in calib and label not in blind, label
        pairs.append({"tag": f"a{len(pairs):03d}", "family": arm.rsplit("_i2c", 1)[0], "arm": arm, "label": label, "driver": driver})
    (O / "addon").mkdir(exist_ok=True)
    (O / "addon/pairs.json").write_text(json.dumps({"rule": __doc__, "pairs": pairs}, indent=1) + "\n")
    L = ["# Add-on pairs", "", f"{len(pairs)} pairs on {len({p['label'] for p in pairs})} layers; disjoint from the blind set ({len(blind)}), the calibration pairs ({len(calib)} labels) and the exclusion list ({len(ex)}).", "",
         "| tag | form | layer | changed |", "|---|---|---|---|"]
    L += [f"| {p['tag']} | `{p['arm']}` | {p['label']} | {p['driver']} |" for p in pairs]
    (O / "addon/disjoint.md").write_text("\n".join(L) + "\n")
    print(len(pairs), "pairs")


if __name__ == "__main__":
    main()
