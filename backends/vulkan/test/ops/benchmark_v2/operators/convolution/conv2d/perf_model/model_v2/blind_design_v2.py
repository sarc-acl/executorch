#!/usr/bin/env python3
"""blind_design_v2.py extract|draw: the v2 blind set (SPEC-v2, "New blind set"). No device measurement enters it.

extract (needs torch, torchvision, timm, torchsr; run with the repository's venv): builds each network without weights (shapes do
        not depend on them), runs one forward pass at the input size of examples/models/<network> (224 where the example has
        none; inception_v4 uses 299) and records every nn.Conv2d with a forward hook -> WORK/blind/extracted.json.
draw    keeps the layers the coopmat route can run (ungrouped, undilated; at least one modelled form eligible by eligible_v2; at
        most 20 GFLOP, as the stock-rate grid), drops every label of v1 (calibration pairs, add-on pairs, blind layers, exclusion
        list), stratifies the remaining distinct labels into thirds by the stock predictor's time (the PM2 stock rates, the
        stratifier only), draws 10 per third with random.Random(SEED), and writes WORK/blind/layers.json and FROZEN-V2.txt
        (sha256 and time of layers.json). yolo12 is not extracted: ultralytics is not installed here.
WORK = PERF_MODEL_WORK (v2), V1WORK = the v1 record (read only)."""
import datetime
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402

SEED = 20261202
PER_THIRD = 10
MAX_GFLOP = 20.0
INPUT = {"inception_v3": 224, "inception_v4": 299, "deeplab_v3": 224, "edsr": 224, "densenet161": 224, "efficientnet_b0": 224,
         "regnet_y_400mf": 224, "shufflenet_v2": 224}
W = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))
V1 = Path(os.environ.get("V1WORK", W))


def build(name):
    import torch  # noqa: F401
    import torchvision.models as tvm
    if name == "inception_v3":
        return tvm.inception_v3(weights=None, aux_logits=True, init_weights=False)
    if name == "inception_v4":
        import timm
        return timm.create_model("inception_v4", pretrained=False)
    if name == "deeplab_v3":
        from torchvision.models.segmentation import deeplabv3_resnet50
        return deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=True)
    if name == "edsr":
        from torchsr.models import edsr_r16f64
        return edsr_r16f64(2, False)
    return {"densenet161": tvm.densenet161, "efficientnet_b0": tvm.efficientnet_b0, "regnet_y_400mf": tvm.regnet_y_400mf,
            "shufflenet_v2": tvm.shufflenet_v2_x1_0}[name](weights=None)


def extract():
    import torch
    out = []
    for name, size in INPUT.items():
        m = build(name).eval()
        rec = []

        def hook(mod, inp, outp, nm=None):
            rec.append(mod)
        names = {id(mod): n for n, mod in m.named_modules()}
        hs = [mod.register_forward_hook(lambda mod, inp, outp, names=names: out.append(
            {"network": name, "module": names[id(mod)], "cin": mod.in_channels, "cout": mod.out_channels,
             "kernel": list(mod.kernel_size), "stride": list(mod.stride), "padding": mod.padding if isinstance(mod.padding, str) else list(mod.padding),
             "dilation": list(mod.dilation), "groups": mod.groups, "h": inp[0].shape[2], "w": inp[0].shape[3], "input": size}))
              for mod in m.modules() if isinstance(mod, torch.nn.Conv2d)]
        with torch.no_grad():
            m(torch.randn(1, 3, size, size))
        for h in hs:
            h.remove()
    (W / "blind").mkdir(parents=True, exist_ok=True)
    (W / "blind/extracted.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out), "conv layers of", len(INPUT), "networks")


def v1_labels():
    ex = set()
    for p in ("calib/pairs.json", "addon/pairs.json"):
        ex |= {x["label"] for x in json.loads((V1 / p).read_text())["pairs"]}
    ex |= {x["label"] for x in json.loads((V1 / "blind/layers.json").read_text())["layers"]}
    ex |= {x.strip() for x in (V1 / "calib/exclude-labels.txt").read_text().splitlines() if x.strip()}
    return ex


def draw():
    import eligible_v2
    import props as props_mod
    import params as params_mod
    import stock as stock_mod
    props = props_mod.load_props()
    lim = eligible_v2.limits()
    St = stock_mod.Stock(params_mod.default())
    ex = v1_labels()
    ext = json.loads((W / "blind/extracted.json").read_text())
    cand, drop = {}, {"grouped": 0, "dilated": 0, "string_padding": 0, "no eligible form": 0, "too large": 0, "in v1 lists": 0}
    for r in ext:
        if r["groups"] != 1:
            drop["grouped"] += 1; continue
        if r["dilation"] != [1, 1]:
            drop["dilated"] += 1; continue
        if isinstance(r["padding"], str):
            drop["string_padding"] += 1; continue
        label = (f"{r['kernel'][0]}x{r['kernel'][1]} s{r['stride'][0]}x{r['stride'][1]} p{r['padding'][0]}x{r['padding'][1]} "
                 f"d1x1 {r['cin']}-{r['cout']} {r['h']}x{r['w']}")
        s = data.parse_label(label)
        if 2.0 * s["M"] * s["N"] * s["K"] > MAX_GFLOP * 1e9:
            drop["too large"] += 1; continue
        if not eligible_v2.eligible_forms(s, props, lim):
            drop["no eligible form"] += 1; continue
        if label in ex:
            drop["in v1 lists"] += 1; continue
        c = cand.setdefault(label, {"label": label, "source": []})
        if r["network"] not in c["source"]:
            c["source"].append(r["network"])
    pool = sorted(cand.values(), key=lambda c: c["label"])
    for c in pool:
        c["predicted_stock_us"] = St.predict(data.parse_label(c["label"]))["total"]
    pool.sort(key=lambda c: (c["predicted_stock_us"], c["label"]))
    n = len(pool)
    thirds = {"short": pool[: n // 3], "medium": pool[n // 3: 2 * n // 3], "long": pool[2 * n // 3:]}
    rng = random.Random(SEED)
    layers = []
    for t, items in thirds.items():
        pick = rng.sample(items, PER_THIRD)
        for c in sorted(pick, key=lambda c: c["predicted_stock_us"]):
            layers.append({"label": c["label"], "source": "+".join(c["source"]), "third": t, "predicted_stock_us": c["predicted_stock_us"]})
    doc = {"seed": SEED, "rule": __doc__, "pool_size": n, "third_sizes": {t: len(v) for t, v in thirds.items()}, "dropped": drop,
           "networks": sorted(INPUT), "not_extracted": {"yolo12": "ultralytics not installed"}, "layers": layers}
    (W / "blind/layers.json").write_text(json.dumps(doc, indent=1) + "\n")
    sha = hashlib.sha256((W / "blind/layers.json").read_bytes()).hexdigest()
    (W / "blind/FROZEN-V2.txt").write_text(f"{datetime.datetime.now():%F %H:%M:%S %Z} sha256 {sha} blind/layers.json\n")
    print("pool", n, doc["third_sizes"], "dropped", drop)
    for l in layers:
        print(l["third"], l["label"], l["source"], round(l["predicted_stock_us"], 1))


if __name__ == "__main__":
    {"extract": extract, "draw": draw}[sys.argv[1] if len(sys.argv) > 1 else "-"]()
