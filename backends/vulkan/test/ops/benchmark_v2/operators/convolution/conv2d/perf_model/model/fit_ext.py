#!/usr/bin/env python3
"""fit_ext.py: the extended fit (PM3) beside the kit's fit.py, and its leave-one-layer-out cross-validation on the calibration set.

    fit_ext.py cv [kit|all]            cross-validation table of the kit's model and of every combination of the extended terms
    fit_ext.py fit TERM[,TERM...]      write OUT/phase-params-<device>-ext.json with those terms (model_ext.py lists them)
    fit_ext.py kit                     refit the kit's laws from the same rows (checks that this module reproduces fit.py)
    fit_ext.py cvgather                cross-validation of the gather time alone for the three gather laws

TERM: rounds, gather=plane_line | gather=plane_pw, class_cost, counter, start.
Input: OUT/phase-params-<device>.json written by fit.py (its rows: one per admitted phase record), the validated plain timings of every pair
(OUT/phases/calib/raw/<tag>/plain), OUT/phases/calib/instrumentation-cost.json (PROF over PLAIN per pair), OUT/counters/counters.csv (counters
of the calibration pairs only). A held-out layer is never in a fit: its pairs leave the laws, kappa, class costs, gather, start and the counter
law together. A counter reaches a prediction only through the law of its share on static properties.
Error of a pair: predicted route time over the validated plain route time of the same pair, minus 1."""
import csv
import itertools
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import fit  # noqa: E402
import model as cm  # noqa: E402
import model2  # noqa: E402
import model_ext  # noqa: E402
import params as params_mod  # noqa: E402
import props as evaluate  # noqa: E402

OUT = data.OUT
SHARE = ("WAIT_INST_VALU", "WAVE_CYCLES")


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            M[i][i] = 1e-12
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def lstsq(X, y, ridge=1e-6):
    k = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (ridge if i == j and i > 0 else 0.0) for j in range(k)] for i in range(k)]
    return solve(A, [sum(x[i] * v for x, v in zip(X, y)) for i in range(k)])


class Ctx:
    def __init__(self):
        self.P = params_mod.default()
        self.cm = cm.Model(self.P)
        self.props = evaluate.load_props()
        self.kit = json.loads((OUT / f"phase-params-{data.DEVICE}.json").read_text())
        self.rows = {r["tag"]: r for r in self.kit["rows"]}
        self.caps = self.kit.get("capacity_by_form")
        self.pairs = {p["tag"]: p for p in json.loads((OUT / "calib/pairs.json").read_text())["pairs"]}
        D = OUT / "phases/calib"
        self.cost = {t: x for t, x in json.loads((D / "instrumentation-cost.json").read_text()).items()} if (D / "instrumentation-cost.json").exists() else {}
        self.share = {}
        cf = OUT / "counters/counters.csv"
        if cf.exists():
            for r in csv.DictReader(open(cf)):
                self.share[r["tag"]] = float(r[SHARE[0]]) / float(r[SHARE[1]])
        self.plain = {}
        for t, p in self.pairs.items():
            tm = fit.timed(D / f"raw/{t}/plain/result.json", True)
            if tm:
                s = data.parse_label(p["label"])
                form = self.props[p["arm"]]
                g = cm.geometry(s, form)
                self.plain[t] = {"route": tm["route_us"], "shaders": tm["shaders"], "G": g["G"], "shape": s, "form": form, "arm": p["arm"],
                                 "label": p["label"], "family": model2.family_of(p["arm"]), "dispatches": len(tm["shaders"]),
                                 "merge_us": sum(u for n, u in tm["shaders"] if "merge" in n), "merge_texels": g["merge_texels"],
                                 "gather_us": sum(u for n, u in tm["shaders"] if not fit.is_mult(n) and "merge" not in n),
                                 "gathered_texels": s["M"] * g["k_packed"] / 4.0 if form["route"] == "i2c" else 0.0}
        self.labels = sorted({x["label"] for x in self.plain.values()})


def fit_params(ctx, tags, terms):
    """Parameter dict (kit format plus an "ext" block) from the pairs `tags` only."""
    rows = [ctx.rows[t] for t in tags if t in ctx.rows]
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    out = {"families": {}, "capacity_by_form": ctx.caps, "residency_scale": ctx.kit.get("residency_scale"), "ext": {}}
    for f, rr in sorted(fams.items()):
        laws = {}
        groups = {"setup": rr, "matrix": rr, "store": rr, "loop": rr}
        for pat in sorted({r["pattern"] for r in rr}):
            groups[f"fetch.{pat}"] = [r for r in rr if r["pattern"] == pat]
        for dr in sorted({r["drain"] for r in rr}):
            groups[f"drain.{dr}"] = [r for r in rr if r["drain"] == dr]
        for k, sub in groups.items():
            ph = k.split(".")[0]
            xs = [r["R"] for r in sub]
            ys = [r["measured"][ph] for r in sub]
            a, b = fit.lsq(xs, ys)
            rel = [((a + b * x) - y) / y for x, y in zip(xs, ys) if y > 0]
            rms = math.sqrt(sum(e * e for e in rel) / len(rel)) if rel else None
            laws[k] = {"a": a, "b": b, "free_numbers": 2 if len(set(round(x, 9) for x in xs)) > 1 else 1, "pairs": len(sub), "residual_rms": rms,
                       "residual_max": max((abs(e) for e in rel), default=None), "established": rms is not None and rms <= fit.LAW_MAX,
                       "points": [{"tag": r["tag"], "R": r["R"], "q": r["q"], "value": r["measured"][ph]} for r in sub]}
        out["families"][f] = {"pairs": [r["tag"] for r in rr], "laws": laws}
    pl = [ctx.plain[t] for t in tags if t in ctx.plain]
    ext = out["ext"]
    # cost of a class: PROF over PLAIN minus 1, median over the training pairs of the (tile, small launch) class
    cost_of = {}
    if "class_cost" in terms:
        buckets = {}
        for t in tags:
            c = ctx.cost.get(t)
            if c and c.get("usable") and not c.get("split") and t in ctx.plain:
                x = ctx.plain[t]
                for key in (model_ext.tile_class(x["form"], x["G"] <= 8), model_ext.tile_class(x["form"], False)):
                    buckets.setdefault(key, []).append(c["cost"])
                cost_of[t] = c["cost"]
        table = {k: st.median(v) for k, v in buckets.items() if len(v) >= 2}
        table["all"] = st.median([c for v in buckets.values() for c in v]) if buckets else 0.0
        ext["class_cost"] = table
    ks = []
    for r in rows:
        if not r.get("kappa"):
            continue
        k = r["kappa"]
        if "rounds" in terms:
            k *= (r["G"] / r["resident"]) / math.ceil(r["G"] / r["resident"])
        if "class_cost" in terms:
            k *= 1.0 + cost_of.get(r["tag"], ext["class_cost"]["all"])
        ks.append(k)
    out["conversion"] = {"ns_per_cycle": st.median(ks), "pairs": len(ks)}
    mg = [x["merge_us"] * 1000 / x["merge_texels"] for x in pl if x["merge_us"] and x["merge_texels"]]
    ga = [(x["shape"]["M"], x["gather_us"] * 1000 / x["gathered_texels"]) for x in pl if x["gather_us"] and x["gathered_texels"]]
    out["merge"] = {"ns_per_texel": st.median(mg), "pairs": len(mg)} if mg else None
    out["gather"] = {"ns_per_texel": st.median([v for _, v in ga]), "pairs": len(ga)} if ga else None
    out["start_us_per_dispatch"] = ctx.P.v("P8.onewg.batch200")
    for t in terms:
        if t == "rounds":
            ext["rounds"] = True
        elif t.startswith("gather="):
            kind = t.split("=")[1]
            xs = sorted({round(math.log2(m), 9) for m, _ in ga})
            if len(xs) >= 3:
                if kind == "plane_line":
                    a, b = fit.lsq([math.log2(m) for m, _ in ga], [v for _, v in ga])
                    ext["gather"] = {"kind": kind, "a": a, "b": b}
                else:
                    byx = {}
                    for m, v in ga:
                        byx.setdefault(round(math.log2(m), 9), []).append(v)
                    ext["gather"] = {"kind": kind, "points": [[x, st.median(v)] for x, v in sorted(byx.items())]}
        elif t == "start":
            ov = [(x["route"] - sum(u for _, u in x["shaders"])) / x["dispatches"] for x in pl]
            ext["start"] = {"us_per_dispatch": max(0.0, st.median(ov))}
    if "counter" in terms:
        pre = model_ext.ModelExt({**out, "ext": {k: v for k, v in ext.items() if k != "counter"}}, ctx.cm, cm.geometry)
        X, S, res = [], [], []
        for t in tags:
            r = ctx.rows.get(t)
            if r is None or t not in ctx.share or t not in ctx.plain:
                continue
            x = ctx.plain[t]
            p = pre.predict(x["shape"], x["arm"], x["form"], evaluate.aco_for(ctx.props, x["arm"], x["label"]))
            if p["total"] is None:
                continue
            X.append(model_ext.counter_features(r["R"], r["q"], x["form"]))
            S.append(ctx.share[t])
            res.append(math.log(x["route"] / p["total"]))
        if len(X) >= 8:
            law = lstsq(X, S)
            sh = [sum(w * v for w, v in zip(law, f)) for f in X]
            mean = st.mean(sh)
            var = sum((s - mean) ** 2 for s in sh)
            beta = sum((s - mean) * r for s, r in zip(sh, res)) / var if var > 0 else 0.0
            ext["counter"] = {"share": "/".join(SHARE), "law": law, "mean": mean, "beta": beta, "pairs": len(X)}
    return out


def model_of(ctx, params):
    return model_ext.ModelExt(params, ctx.cm, cm.geometry)


def errors(ctx, params, tags):
    M = model_of(ctx, params)
    e = {}
    for t in tags:
        x = ctx.plain[t]
        if x["family"] not in params["families"]:
            continue
        p = M.predict(x["shape"], x["arm"], x["form"], evaluate.aco_for(ctx.props, x["arm"], x["label"]))
        if p["total"] is not None:
            e[t] = p["total"] / x["route"] - 1.0
    return e


def cv(ctx, terms):
    err, uncovered = {}, 0
    for L in ctx.labels:
        held = [t for t, x in ctx.plain.items() if x["label"] == L]
        train = [t for t in ctx.pairs if t not in held]
        e = errors(ctx, fit_params(ctx, train, terms), held)
        err.update(e)
        uncovered += len(held) - len(e)
    v = [abs(x) for x in err.values()]
    return {"terms": sorted(terms), "pairs": len(v), "uncovered": uncovered, "median_abs_error": st.median(v), "within_20": sum(x <= 0.2 for x in v) / len(v),
            "bias_median": st.median(err.values()), "errors": err}


def cv_gather(ctx):
    """Leave-one-layer-out error of the gather time (ns per texel x gathered texels) of the im2col pairs for each form of the gather law."""
    ip = [t for t, x in ctx.plain.items() if x["gathered_texels"] and x["gather_us"]]
    out = {}
    for kind in ("const", "gather=plane_line", "gather=plane_pw"):
        err = []
        for L in sorted({ctx.plain[t]["label"] for t in ip}):
            held = [t for t in ip if ctx.plain[t]["label"] == L]
            train = [t for t in ctx.pairs if t not in held]
            p = fit_params(ctx, train, [] if kind == "const" else [kind])
            ext = p["ext"].get("gather")
            for t in held:
                x = ctx.plain[t]
                if ext is None:
                    ns = p["gather"]["ns_per_texel"]
                else:
                    ns = model_ext.ModelExt(p, ctx.cm, cm.geometry).gather_ns(x["shape"]["M"])
                err.append(abs(ns * x["gathered_texels"] / 1000.0 / x["gather_us"] - 1.0))
        out[kind] = {"pairs": len(err), "median_abs_error": st.median(err), "within_20": sum(e <= 0.2 for e in err) / len(err), "max": max(err)}
    return out


def combos():
    gs = [None, "gather=plane_line", "gather=plane_pw"]
    for r, g, c, d, s in itertools.product((0, 1), gs, (0, 1), (0, 1), (0, 1)):
        yield [t for t, on in (("rounds", r), (g, g), ("class_cost", c), ("counter", d), ("start", s)) if on]


def main():
    ctx = Ctx()
    cmd = sys.argv[1]
    if cmd == "kit":
        p = fit_params(ctx, list(ctx.pairs), [])
        for f, x in ctx.kit["families"].items():
            for k, law in x["laws"].items():
                m = p["families"][f]["laws"][k]
                assert abs(m["a"] - law["a"]) <= 1e-9 * max(1, abs(law["a"])) and abs(m["b"] - law["b"]) <= 1e-9 * max(1, abs(law["b"])), (f, k)
        assert abs(p["conversion"]["ns_per_cycle"] - ctx.kit["conversion"]["ns_per_cycle"]) < 1e-12
        print("laws, kappa reproduce fit.py;", "gather", p["gather"], "vs", ctx.kit["gather"]["ns_per_texel"], "merge", p["merge"]["ns_per_texel"], "vs", ctx.kit["merge"]["ns_per_texel"])
    elif cmd == "cv":
        which = sys.argv[2] if len(sys.argv) > 2 else "all"
        res = [cv(ctx, [])] if which == "kit" else [cv(ctx, t) for t in combos()]
        res.sort(key=lambda r: (r["median_abs_error"], len(r["terms"])))
        for r in res:
            print(f"{100 * r['median_abs_error']:6.1f} %  within20 {100 * r['within_20']:3.0f} %  bias {100 * r['bias_median']:+6.1f} %  n {r['pairs']} unc {r['uncovered']}  {','.join(r['terms']) or '(kit terms)'}")
        (OUT / f"cv-ext-{which}.json").write_text(json.dumps(res, indent=1) + "\n")
    elif cmd == "cvgather":
        r = cv_gather(ctx)
        for k, v in r.items():
            print(f"{k:20s} n {v['pairs']}  median abs error {100 * v['median_abs_error']:5.1f} %  within 20 % {100 * v['within_20']:3.0f} %  max {100 * v['max']:.0f} %")
        (OUT / "cv-ext-gather.json").write_text(json.dumps(r, indent=1) + "\n")
    elif cmd == "fit":
        terms = [t for t in sys.argv[2].split(",") if t]
        p = fit_params(ctx, list(ctx.pairs), terms)
        p["source"] = "fit_ext.py: terms " + ",".join(terms)
        (OUT / f"phase-params-{data.DEVICE}-ext.json").write_text(json.dumps(p, indent=1) + "\n")
        e = errors(ctx, p, list(ctx.plain))
        v = [abs(x) for x in e.values()]
        print("written; in-sample median abs error", f"{100 * st.median(v):.1f} %", "pairs", len(v))


if __name__ == "__main__":
    main()
