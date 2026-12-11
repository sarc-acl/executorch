#!/usr/bin/env python3
"""make_rankings_v2.py LAYERS_JSON OUT_JSON [PARAMS_JSON [AUTO_TIMES_JSON]]: the rankings of a set of layers by v2 and by the v1 kit (for comparison).

For every layer: the eligible forms (eligible_v2), the v2 ranking with a range per prediction and the adaptive shortlist size, and the
v1 kit's ranking restricted to the forms eligible_v2 admits (the kit's own static eligibility lets refused forms through; they are
dropped, so the kit's first three are runnable arms) next to its raw ranking. The stock route `auto` is ranked by the kit's stock
predictor in both. Writes {"v2": {label: {...}}, "kit": {...}}; the file is frozen (sha256) before any timing of the layers' forms.
PARAMS_JSON: params/phase-params-<device>-v2.json (default). z of the range: params["noise"]["z"]. AUTO_TIMES_JSON: {label: measured time of the
stock route `auto`}: v2 prices the stock arm by it (stock is timed, not modelled); the kit keeps its own stock predictor."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible_v2  # noqa: E402
import model as cm  # noqa: E402
import model2  # noqa: E402
import model_v2 as mv  # noqa: E402
import params as params_mod  # noqa: E402
import predict as kit_predict  # noqa: E402
import props as props_mod  # noqa: E402
import rank_v2 as rk  # noqa: E402
import stock as stock_mod  # noqa: E402


def load_model(path=None):
    props = props_mod.load_props()
    P = json.loads(Path(path or data.HW / f"phase-params-{data.DEVICE}-v2.json").read_text())
    caps = json.loads((data.HW / "capacity-by-form.json").read_text())
    cus = model2.residency_scale(params_mod.default())
    return mv.ModelV2(P, props, caps, cus), P, props


def make_kit(labels, auto_times=None):
    """780M port: the v1 kit's ranking as it stands (model2 with the kit's own parameter files, so run without PERF_MODEL_PARAMS), its
    forms restricted to those the kernel admits (eligible_v2's rules applied to the kit's own form properties, so forms v2 does not
    model, such as fp16 accumulation, stay), the stock route `auto` priced by its measured time when given (as v2's)."""
    kit_state = kit_predict.setup()
    props = kit_state[1]
    lim = eligible_v2.limits()
    out = {}
    for lab in labels:
        s = data.parse_label(lab)
        raw = kit_predict.predict_layer(lab, None, kit_state)
        if auto_times and lab in auto_times:
            raw = sorted([(a, p) for a, p in raw if a != "auto"] + [("auto", {"total": auto_times[lab]})], key=lambda x: (x[1]["total"], x[0]))
        runnable = [(a, p) for a, p in raw if a == "auto" or eligible_v2.refusal(s, props[a], lim) is None]
        out[lab] = {"ranking": [{"arm": a, "pred": p["total"]} for a, p in runnable], "raw_ranking": [{"arm": a, "pred": p["total"]} for a, p in raw]}
    return out


def make(labels, params_path=None, model=None, P=None, props=None, stock=None, kit_state=None, auto_times=None):
    if model is None:
        model, P, props = load_model(params_path)
    stock = stock or stock_mod.Stock(params_mod.default())
    v2_stock = rk.MeasuredStock(auto_times, stock) if auto_times else stock
    lim = eligible_v2.limits()
    kit_state = kit_state or kit_predict.setup()
    out = {"v2": {}, "kit": {}}
    for lab in labels:
        s = data.parse_label(lab)
        elig = eligible_v2.eligible_forms(s, props, lim)
        r = rk.rank(lab, model, v2_stock, props, P["noise"], P["noise"]["z"], lim, P["noise"].get("stock_sigma", 0.25))
        out["v2"][lab] = {"eligible": elig, "k_adaptive": rk.adaptive_k(r),
                          "ranking": [{k: x[k] for k in ("arm", "pred", "sigma", "lo", "hi")} for x in r]}
        raw = kit_predict.predict_layer(lab, None, kit_state)
        runnable = [(a, p) for a, p in raw if a == "auto" or a in set(elig)]
        out["kit"][lab] = {"ranking": [{"arm": a, "pred": p["total"]} for a, p in runnable], "raw_ranking": [{"arm": a, "pred": p["total"]} for a, p in raw]}
    return out


def make_v2(labels, params_path=None, auto_times=None):
    """780M port: the v2 part of make() alone (the kit's ranking needs the kit's parameter files: make_kit, another process)."""
    model, P, props = load_model(params_path)
    v2_stock = rk.MeasuredStock(auto_times, None)
    lim = eligible_v2.limits()
    out = {}
    for lab in labels:
        s = data.parse_label(lab)
        r = rk.rank(lab, model, v2_stock, props, P["noise"], P["noise"]["z"], lim, P["noise"].get("stock_sigma", 0.25))
        out[lab] = {"eligible": eligible_v2.eligible_forms(s, props, lim), "k_adaptive": rk.adaptive_k(r),
                    "ranking": [{k: x[k] for k in ("arm", "pred", "sigma", "lo", "hi")} for x in r]}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--v2", "--kit"):
        # make_rankings_v2.py --v2|--kit LAYERS_JSON OUT_JSON AUTO_TIMES_JSON [PARAMS_JSON]  (780M port)
        labels = [x["label"] for x in json.loads(Path(sys.argv[2]).read_text())["layers"]]
        auto = json.loads(Path(sys.argv[4]).read_text())
        out = make_v2(labels, sys.argv[5] if len(sys.argv) > 5 else None, auto) if sys.argv[1] == "--v2" else make_kit(labels, auto)
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
        print(len(labels), "layers ->", sys.argv[3])
        sys.exit(0)
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    labels = [x["label"] for x in json.loads(Path(sys.argv[1]).read_text())["layers"]]
    auto = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else None
    out = make(labels, sys.argv[3] if len(sys.argv) > 3 else None, auto_times=auto)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print(len(labels), "layers ->", sys.argv[2])
