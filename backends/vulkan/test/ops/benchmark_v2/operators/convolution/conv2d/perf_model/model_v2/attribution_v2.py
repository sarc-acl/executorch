#!/usr/bin/env python3
"""attribution_v2.py ATTRIB_WORK: where v2's improvement over the v1 kit comes from (owner's question, coordinator note 2). Reporting only: nothing
frozen changes. Starting from the v1 kit, one change at a time, cumulatively, each step scored with the verdict's metrics on the development set
and on the new blind set (first pick within 5 %, best of three within 5 %, first-pick and best-of-three total over the layers' fastest, median
time error of the priced arms).

  0  v1 kit as ranked in PM3 (own eligibility; refused arms are dropped when scored, as in PM3)
  1  + eligibility from the kernel's refusal rules
  2  + the stock route priced by the layer's measured time (the kit prices it from similar layers)
  3  + the kit refitted on v1 and calibration-v2 records (the kit's own fit.py, unchanged, in ATTRIB_WORK): every family with records priced
  4  + pooled property-based laws in place of per-family laws (constant time scale fitted on route times, the kit's P8 start-up, fractional rounds,
       constant gather and merge per texel); this step also takes the time scale fitted on uninstrumented route times, which cannot be separated
  5  + whole work-group rounds (fitted mix)
  6  + the fitted start-up in place of the P8 bound
  7  + the K-step term and ridge 1 in the laws
  8  + gather per plane size (piecewise in log2 of the output pixels; the owner's step 8)
  9  + affine gather (fixed cost and rate: what v2 uses instead of step 8)
  10 + affine split-K merge
  11 + a time scale per tile class and launch kind
  12 + the shared-bytes term in the laws = frozen v2 (checked equal to the frozen ranking's first picks on the blind set)

Development set: v2 variants are fitted on every target except the development layers (held out together); blind set: every target, as the frozen v2
was (that fit also took the start-up and floor series targets, which the cross-validation treats as evaluation-only). The v1 kit steps use no development or blind data in any fit."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import eligible_v2  # noqa: E402
import fit_v2 as F  # noqa: E402
import model as cm  # noqa: E402
import model2  # noqa: E402
import params as params_mod  # noqa: E402
import predict as kit_predict  # noqa: E402
import props as props_mod  # noqa: E402
import score_v2 as sc  # noqa: E402

V1 = Path(os.environ.get("V1WORK", data.OUT))
W2 = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))

POOLED = {"feat": "full", "ridge": 0.01, "fam": None, "thetas": [0.0], "start": "p8", "gather": "const", "merge": "const", "floor": False}
LADDER = [
    (4, "pooled property-based laws", POOLED),
    (5, "whole work-group rounds", {"thetas": [0.0, 0.25, 0.5, 0.75, 1.0]}),
    (6, "fitted start-up in place of the P8 bound", {"start": "fit"}),
    (7, "K-step term and ridge 1", {"qfeat": True, "ridge": 1.0}),
    (8, "gather per plane size", {"gather": "plane_pw"}),
    (9, "affine gather", {"gather": "affine"}),
    (10, "affine split-K merge", {"merge": "affine"}),
    (11, "scale per tile class and launch", {"cscale": True}),
    (12, "shared-bytes term (= frozen v2)", {"ldsfeat": True}),
]


def rank_kit(label, state, props, lim, model=None, auto=None, eligible=True):
    St, _, M2 = state
    s = data.parse_label(label)
    out = [("auto", St.predict(s)["total"])]
    el = set(eligible_v2.eligible_forms(s, props, lim)) if eligible else None
    for a in sorted(props):
        if el is not None and a not in el:
            continue
        if el is None and not eligible_kit(s, props, a):
            continue
        if model is not None:
            if a not in props:
                continue
        p = M2.predict(s, a, props[a], props_mod.aco_for(props, a, label))
        if p["total"] is not None:
            out.append((a, p["total"]))
    if auto is not None and label in auto:
        out = [(a, auto[label] if a == "auto" else t) for a, t in out]
    return {"ranking": [{"arm": a, "pred": t} for a, t in sorted(out, key=lambda x: (x[1], x[0]))]}


def eligible_kit(s, props, a):
    import eligible
    return eligible.eligible(s, props[a])[0]


def rank_v2m(label, m, props, lim, auto):
    s = data.parse_label(label)
    out = [("auto", auto[label])]
    for a in eligible_v2.eligible_forms(s, props, lim):
        out.append((a, m.predict(s, a, model2.family_of(a))["total"]))
    return {"ranking": [{"arm": a, "pred": t} for a, t in sorted(out, key=lambda x: (x[1], x[0]))]}


def metrics(rank, conf, scr, labels):
    s = sc.score(rank, conf, scr, labels)
    return {k: s[k] for k in ("first_within", "top3_within", "first_total", "top3_total", "median_error_all", "priced_all", "first_is_stock", "slower_than_stock")}


def main(attrib_work):
    D = F.Data()
    F.setup_globals(D)
    props = D.props
    lim = eligible_v2.limits()
    P = params_mod.default()
    v1state = kit_predict.setup()
    kp = model2.load_params(str(Path(attrib_work) / "phase-params-m51.json"))
    refit = (v1state[0], v1state[1], model2.Model2(kp, cm.Model(P), cm.geometry))
    layers = {"dev": [x["label"] for x in json.loads((V1 / "blind/layers.json").read_text())["layers"]],
              "blind": [x["label"] for x in json.loads((W2 / "blind/layers.json").read_text())["layers"]]}
    mc = {"dev": sc.load(V1 / "blind/measured.csv", V1 / "blind/screen.csv"), "blind": sc.load(W2 / "blind/measured.csv", W2 / "blind/screen.csv")}
    auto = {k: {l: t["auto"] for l, t in v[0].items() if "auto" in t} for k, v in mc.items()}
    res = {}

    def put(step, name, setname, rank):
        conf, scr = mc[setname]
        res.setdefault(step, {"name": name})[setname] = metrics(rank, conf, scr, layers[setname])
        print(step, name, setname, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[step][setname].items()}, flush=True)
    for setname, labs in layers.items():
        a = auto[setname]
        put(0, "v1 kit (PM3 ranking, own eligibility)", setname, {l: rank_kit(l, v1state, props, lim, eligible=False) for l in labs})
        put(1, "eligibility from the kernel's refusal rules", setname, {l: rank_kit(l, v1state, props, lim) for l in labs})
        put(2, "measured stock time in the ranking", setname, {l: rank_kit(l, v1state, props, lim, auto=a) for l in labs})
        put(3, "kit refitted on v1 + calibration v2 (all families with records)", setname, {l: rank_kit(l, refit, props, lim, auto=a) for l in labs})
    cfg = {}
    for step, name, upd in LADDER:
        cfg = {**cfg, **upd}
        if cfg["start"] == "p8":
            cfg["start_us"] = F.P8
        for setname, labs in layers.items():
            targets = [t for t in D.targets if setname == "blind" or t["set"] != "dev"]   # the frozen fit used every target, the start-up and floor series included
            m = F.fit(D, dict(cfg), D.rows, targets, F.load_floor())
            put(step, name, setname, {l: rank_v2m(l, m, props, lim, auto[setname]) for l in labs})
            if step == 12 and setname == "blind":
                frozen = json.loads((W2 / "blind/rankings-v2.json").read_text())["v2"]
                same = sum(frozen[l]["ranking"][0]["arm"] == rank_v2m(l, m, props, lim, auto[setname])["ranking"][0]["arm"] for l in labs)
                res[step]["first_picks_equal_to_frozen"] = f"{same} of {len(labs)}"
                print("step 12 first picks equal to the frozen ranking:", same, "of", len(labs))
    (W2 / "attribution.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main(sys.argv[1])
