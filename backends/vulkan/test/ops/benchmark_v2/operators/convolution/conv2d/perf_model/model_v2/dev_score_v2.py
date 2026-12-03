#!/usr/bin/env python3
"""dev_score_v2.py [PARAMS_JSON]: step 2.4, v2 and the v1 kit on the development set (the v1 blind layers with their PM3 timings).

v2 is scored two ways: with the final parameters (the development layers took part in the scalar fit: scale, rounds mix, start, merge and
gather laws; the phase laws never saw them) and leave-one-layer-out (every parameter refitted without the layer). The v1 kit is scored
as it ranked in PM3 (own eligibility) and with the forms eligible_v2 refuses removed. Writes work-v2/dev-score.json and prints the
SPEC-v2 metrics. This is not the verdict: the development set was allowed for tuning."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import fit_v2 as F  # noqa: E402
import make_rankings_v2 as mk  # noqa: E402
import rank_v2 as rk  # noqa: E402
import score_v2 as sc  # noqa: E402

V1 = Path(os.environ.get("V1WORK", data.OUT))
W2 = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))


def main(params_path=None):
    D = F.Data()
    F.setup_globals(D)
    floor = F.load_floor()
    P = json.loads(Path(params_path or data.HW / f"phase-params-{data.DEVICE}-v2.json").read_text())
    cfg = P["cfg"]
    labels = [x["label"] for x in json.loads((V1 / "blind/layers.json").read_text())["layers"]]
    conf, scr = sc.load(V1 / "blind/measured.csv", V1 / "blind/screen.csv")
    model, P, props = mk.load_model(params_path)
    auto = {l: t["auto"] for l, t in conf.items() if "auto" in t}
    final = mk.make(labels, model=model, P=P, props=props, auto_times=auto)
    rankings = {"v2_final": final["v2"], "kit_runnable": final["kit"],
                "kit_pm3": {l: {"ranking": v["raw_ranking"]} for l, v in final["kit"].items()}}
    lolo = {}
    for lab in labels:
        tr_t = [t for t in D.targets if t["layer"] != lab]
        tr_r = [r for r in D.rows if r["label"] != lab]
        m = F.fit(D, cfg, tr_r, tr_t, floor)
        m.p["noise"] = P["noise"]
        lolo[lab] = mk.make([lab], model=m, P=m.p, props=props, auto_times=auto)["v2"][lab]
    rankings["v2_leave_one_layer_out"] = lolo
    out = {}
    for name, rank in rankings.items():
        s = sc.score(rank, conf, scr, labels)
        out[name] = {k: v for k, v in s.items() if k != "per_layer"}
        out[name]["bars"] = sc.bars(s)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items() if k not in ("by_time_bin", "bars")})
        print("   bars", out[name]["bars"])
    (W2 / "dev-score.json").write_text(json.dumps(out, indent=1) + "\n")
    (W2 / "dev-rankings.json").write_text(json.dumps(rankings, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
