#!/usr/bin/env python3
"""score.py MEASURED_CSV: how well the model chooses, on layers it was not calibrated on.

MEASURED_CSV has the columns label, arm, measured_us: every timed arm of every test layer, the stock route as arm
"auto". Write the model's ranking down (predict.py) before timing, so the score is a blind one.

Per layer the model ranks stock and every form it can price. Reported:
  regret(k)   total measured time of [the fastest measured among the model's first k ranked arms] over the total of
              the fastest measured arm of each layer (1.000 = the model's shortlist always holds the best timed arm);
  slower      layers where the model's first pick is measured slower than stock;
  error       predicted / measured - 1 of every priced arm: median of the absolute value, and the share within 20 %.
Arms the model cannot price (uncalibrated family) count as candidates for the best time but cannot be picked.
"""
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402


def score(rows, ks=(1, 2, 3, 5)):
    state = predict.setup()
    layers = {}
    for r in rows:
        layers.setdefault(r["label"], {})[r["arm"]] = float(r["measured_us"])
    best = 0.0; chosen = dict.fromkeys(ks, 0.0); slower = 0; err = []
    for label, t in layers.items():
        rank = [(a, p["total"]) for a, p in predict.predict_layer(label, [a for a in t if a != "auto"], state) if a in t]
        if not rank:
            sys.exit(f"{label}: no arm of this layer can be priced (is the stock route, arm auto, in the file?)")
        best += min(t.values())
        for k in ks:
            chosen[k] += min(t[a] for a, _ in rank[:k])
        slower += "auto" in t and t[rank[0][0]] > t["auto"]
        err += [abs(p / t[a] - 1) for a, p in rank if a != "auto"]
    return {"layers": len(layers), "regret": {k: chosen[k] / best for k in ks}, "first_pick_slower_than_stock": slower,
            "priced_arms": len(err), "median_abs_error": statistics.median(err) if err else None,
            "within_20_percent": sum(e <= 0.2 for e in err) / len(err) if err else None}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = score(list(csv.DictReader(open(sys.argv[1]))))
    print(f"{s['layers']} layers, {s['priced_arms']} priced arms")
    for k, v in s["regret"].items():
        print(f"  regret, best of the first {k} ranked: {v:.3f}")
    print(f"  first pick slower than stock: {s['first_pick_slower_than_stock']} layers")
    if s["priced_arms"]:
        print(f"  prediction error of a form's time: median {100 * s['median_abs_error']:.1f} %, within 20 %: {100 * s['within_20_percent']:.0f} % of the arms")
