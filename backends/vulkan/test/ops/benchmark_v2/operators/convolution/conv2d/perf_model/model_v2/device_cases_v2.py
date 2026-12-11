#!/usr/bin/env python3
"""device_cases_v2.py startup|floor|blindstock|plain PAIRS_JSON NAME: benchmark cases of the v2 device-parameter steps, into
WORK/dev/<name>/{val.json, r0..r4.json, layers.json}: one validation-only file and five timed round files, each layer one case with a
route sweep whose order rotates per round (kit stock_cases.py convention: benchmark_runs 1, warm-up 20, max_dispatches 2000).

  startup     one work group, 2x2 plane (4 output pixels), K stepped 32..1024 with N fixed, on a coopmat form and the stock
              1x1 route: the time against K extrapolates to zero work (the dispatch start-up)
  floor       copy-like layers (1x1, 16 or 32 channels, planes 128..768 pixels square) on stock and coopmat routes: the time
              against the bytes read and written gives a memory floor
  blindstock  the layers of WORK/blind/layers.json on their stock routes (1x1: auto, pw_tiled_4x8; k x k: auto, direct, im2col);
              no coopmat arm of a blind layer is timed here
  plain       the (form, layer) pairs of PAIRS_JSON ({"pairs": [{"tag", "arm", "label"}]}) as single-arm cases, timed rounds of the
              unmodified kernel (rotation of the pair order per round)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import cases  # noqa: E402
import data  # noqa: E402

D = data.OUT / "dev"
ROUNDS = 5


def route(arm):
    if arm in ("auto", "pw_tiled_4x8", "direct", "im2col"):
        return arm
    return {"name": cases.route_of(arm), "options": {"variant": cases.variant_of(arm)}}


def layer_case(label, arms, rot, runs, warmup, name):
    c = cases.case(data.parse_label(label), "auto", name, benchmark_runs=runs, warmup_runs=warmup)
    c["max_dispatches"] = 2000
    del c["route"]
    k = rot % len(arms)
    c["route_sweep"] = [route(a) for a in arms[k:] + arms[:k]]
    return c


def write(name, layers):
    """layers: [{"label", "arms"}] -> val.json and r0..r4.json."""
    out = D / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "layers.json").write_text(json.dumps(layers, indent=1) + "\n")
    (out / "val.json").write_text(json.dumps([layer_case(L["label"], L["arms"], 0, 1, 0, f"{name} {L['label']}") for L in layers], indent=1) + "\n")
    for r in range(ROUNDS):
        (out / f"r{r}.json").write_text(json.dumps([layer_case(L["label"], L["arms"], r, 1, 20, f"{name} {L['label']}") for L in layers], indent=1) + "\n")
    print(name, len(layers), "layers")


def lab(cin, cout, hw):
    return f"1x1 s1x1 p0x0 d1x1 {cin}-{cout} {hw}x{hw}"


AMD = os.environ.get("PERF_MODEL_DEVICE") == "780m"   # 780M port: AMD forms only (t16x32 aligned and unaligned, t32x32 unaligned)


def startup():
    if AMD:
        layers = [{"label": lab(k, 32, 2), "arms": ["pw_tiled_4x8", "amd_t16x32_f32_alc", "amd_t16x32_f32", "amd_t32x32_f32"]} for k in (32, 64, 128, 256, 512, 1024)]
        layers += [{"label": lab(k, 24, 2), "arms": ["pw_tiled_4x8", "amd_t16x32_f32", "amd_t32x32_f32"]} for k in (16, 48, 80)]
        write("startup", layers)
        return
    layers = [{"label": lab(k, 32, 2), "arms": ["pw_tiled_4x8", "amd_t16x32_f32_alc", "amd_t32x32_f32_al", "nvidia_t16x16_f32"]} for k in (32, 64, 128, 256, 512, 1024)]
    layers += [{"label": lab(k, 16, 2), "arms": ["pw_tiled_4x8", "nvidia_t16x16_f32"]} for k in (16, 48, 80)]
    write("startup", layers)


def floor():
    if AMD:
        arms = ["auto", "pw_tiled_4x8", "amd_t16x32_f32", "amd_t32x32_f32", "amd_t16x32_f32_alc"]
        layers = [{"label": lab(c, c, hw), "arms": [a for a in arms if c == 32 or not a.endswith("_alc")]}
                  for c in (16, 32) for hw in (128, 256, 384, 512, 768)]
        write("floor", layers)
        return
    arms = ["auto", "pw_tiled_4x8", "nvidia_t16x16_f32", "amd_t16x32_f32_alc", "amd_t32x32_f32_al"]
    layers = [{"label": lab(c, c, hw), "arms": [a for a in arms if c == 32 or a in ("auto", "pw_tiled_4x8", "nvidia_t16x16_f32")]}
              for c in (16, 32) for hw in (128, 256, 384, 512, 768)]
    write("floor", layers)


def blindstock():
    blind = json.loads((data.OUT / "blind/layers.json").read_text())["layers"]
    layers = []
    for b in blind:
        s = data.parse_label(b["label"])
        layers.append({"label": b["label"], "arms": ["auto", "pw_tiled_4x8"] if s["kh"] == s["kw"] == 1 else ["auto", "direct", "im2col"]})
    write("blindstock", layers)


def plain(pairs_json, name):
    """Single-arm cases of PAIRS_JSON: val.json (validation once) and DEV_ROUNDS (default 3) timed rounds, the pair order rotated per round."""
    pairs = json.loads(Path(pairs_json).read_text())["pairs"]
    layers = [{"label": p["label"], "arms": [p["arm"]], "tag": p["tag"]} for p in pairs]
    out = D / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "layers.json").write_text(json.dumps(layers, indent=1) + "\n")
    rounds = int(os.environ.get("DEV_ROUNDS", "3"))

    def cs(order, runs, warmup):
        return [layer_case(L["label"], L["arms"], 0, runs, warmup, f"{L['tag']} {L['label']} {L['arms'][0]}") for L in order]
    (out / "val.json").write_text(json.dumps(cs(layers, 1, 0), indent=1) + "\n")
    for r in range(rounds):
        k = r * len(layers) // rounds
        (out / f"r{r}.json").write_text(json.dumps(cs(layers[k:] + layers[:k], 5, 20), indent=1) + "\n")
    print(name, len(layers), "pairs,", rounds, "rounds")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"startup": startup, "floor": floor, "blindstock": blindstock}.get(a[0], lambda: plain(a[1], a[2]))()
