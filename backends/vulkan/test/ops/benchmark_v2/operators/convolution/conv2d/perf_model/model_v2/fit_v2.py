#!/usr/bin/env python3
"""fit_v2.py: fit and cross-validate the v2 model.

Data (all local, none committed): the phase records of the calibration pairs (v1 calibration, v1 im2col add-on, calibration v2), the
validated plain route time of every runnable calibration pair, and the development set (v1 blind layers with their PM3 timings: the
confirm median where an arm was confirmed, else the screen round). Phase laws are fitted on the records only; the scale, the start, the
rounds mix, the merge and the gather laws on the route times of the training pairs; the bandwidth floor comes from the floor series.

    fit_v2.py cv     leave-one-layer-out, leave-one-network-out and leave-one-family-out error of every term combination
    fit_v2.py fit    write params/phase-params-<device>-v2.json with the chosen combination

A held-out group (layer, network or family) leaves every parameter: laws, family corrections, scale, start, merge, gather."""
import csv
import itertools
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import features_v2 as fx  # noqa: E402
import model2  # noqa: E402
import model_v2 as mv  # noqa: E402
import params as params_mod  # noqa: E402
import props as props_mod  # noqa: E402
import records_v2 as rv  # noqa: E402

V1 = Path(os.environ.get("V1WORK", data.OUT))
W2 = Path(os.environ.get("PERF_MODEL_WORK", data.OUT))


def load_plain_rounds(name, tag_of=lambda cn: cn.split(" ", 1)[0]):
    """{tag: median route p50 over the rounds} of a v2 device step (work-v2/dev-out/<name>/r*.json); {} if absent."""
    src = W2 / "dev-out" / name
    out = {}
    for f in sorted(src.glob("r?.json")) if src.exists() else []:
        try:
            for e in json.loads(f.read_text()):
                t = e.get("gpu_timestamp_route_us")
                if t and (e.get("validation") or {}).get("status") in ("PASS", None, "SKIP"):
                    out.setdefault(tag_of(e["case_name"]), []).append(t["p50"])
        except Exception:  # noqa: BLE001
            pass
    return {k: st.median(v) for k, v in out.items()}


class Data:
    def __init__(self, sets=tuple(os.environ.get("PERF_MODEL_SETS", "calib,addon,cal2").split(",")), dev=os.environ.get("PERF_MODEL_DEV", "1") == "1"):
        self.props = props_mod.load_props()
        self.caps = json.loads((data.HW / "capacity-by-form.json").read_text())
        self.cus = model2.residency_scale(params_mod.default())
        self.rows, self.excluded = [], []
        self.targets = []
        nets = {}
        for s in sets:
            try:
                r, e = rv.rows(s, self.props, self.caps, self.cus)
            except FileNotFoundError:
                continue
            self.rows += [x for x in r if not x.get("splitk_unchecked") and x["family"]]
            self.excluded += e
        rounds = {}
        skip = os.environ.get("PERF_MODEL_SKIP_ROUNDS", "").split(",")   # e.g. plain-v1: re-timed after the fit was frozen, kept out when reproducing it
        for name in ("plain-v1", "plain-v2", "plain-all"):
            if name not in skip:
                rounds.update(load_plain_rounds(name))
        rounds.update(self._cost_rounds())
        for s in sets:
            try:
                tbl = rv.plain_table(s)
            except FileNotFoundError:
                continue
            for p in rv.pairs_of(s):
                t = tbl.get(p["tag"])
                if t is None or p["arm"] not in self.props:
                    continue
                T = rounds.get(p["tag"], t["route_us"])
                shape = data.parse_label(p["label"])
                g = {"id": f"{s}:{p['tag']}", "set": s, "layer": p["label"], "net": ("+".join(p.get("networks", [])[:1]) or s), "arm": p["arm"],
                     "family": model2.family_of(p["arm"]), "T": T, "T_pm2": t["route_us"], "shape": shape,
                     "merge_us": sum(u for n, u in t["shaders"] if "merge" in n), "gather_us": sum(u for n, u in t["shaders"] if not rv.is_mult(n) and "merge" not in n),
                     "mult_us": sum(u for n, u in t["shaders"] if rv.is_mult(n))}
                self.targets.append(g)
        if dev:
            self._dev()
        self._series()
        for g in self.targets:
            g["geo"] = fx.layer_geometry(g["shape"], self.props[g["arm"]], self.caps[g["arm"]])
            g["vec"] = fx.form_vec(g["arm"], self.props[g["arm"]])

    def _cost_rounds(self):
        """Route times of the PLAIN processes of the PROF-vs-PLAIN rounds of calibration v2 (device step out/pm3_cost_cal2), when pulled;
        780M round 2: also of the second calibration set (out/pm3_cost_cal3), when present (its tags differ from cal2's)."""
        out = {}
        files = []
        for name in ("pm3_cost_cal2", "pm3_cost_cal3"):
            d = W2 / "dev-out" / name
            files += sorted(d.glob("r*/*_plain.json")) if d.exists() else []
        for f in files:
            try:
                e = json.loads(f.read_text())[0]
                t = e.get("gpu_timestamp_route_us")
                if t:
                    out.setdefault(f.name.split("_")[0], []).append(t["p50"])
            except Exception:  # noqa: BLE001
                pass
        return {k: st.median(v) for k, v in out.items()}

    def _series(self):
        """Coopmat arms of the start-up and floor series (work-v2/dev/<name>/table.csv, median over the rounds; validated in the series run)."""
        for name in ("startup", "floor"):
            f = W2 / "dev" / name / "table.csv"
            if not f.exists():
                continue
            by = {}
            for r in csv.DictReader(open(f)):
                if r["route_us"] and r["arm"] in self.props:
                    by.setdefault((r["label"], r["arm"]), []).append(float(r["route_us"]))
            for (lab, arm), ts in by.items():
                T = st.median(ts)
                self.targets.append({"id": f"{name}:{lab}:{arm}", "set": name, "layer": f"{name} {lab}", "net": name, "arm": arm, "family": model2.family_of(arm),
                                     "T": T, "T_pm2": T, "shape": data.parse_label(lab), "merge_us": 0.0, "gather_us": 0.0, "mult_us": 0.0, "train": False})

    def _dev(self):
        src = {x["label"]: x["source"] for x in json.loads((V1 / "blind/layers.json").read_text())["layers"]}
        conf = {}
        for r in csv.DictReader(open(V1 / "blind/measured.csv")):
            conf[(r["label"], r["arm"])] = float(r["measured_us"])
        for r in csv.DictReader(open(V1 / "blind/screen.csv")):
            if r["validation"] != "PASS" or r["arm"] not in self.props or not r["measured_us"]:
                continue
            T = conf.get((r["label"], r["arm"]), float(r["measured_us"]))
            self.targets.append({"id": f"dev:{r['label']}:{r['arm']}", "set": "dev", "layer": r["label"], "net": "dev-" + src[r["label"]], "arm": r["arm"],
                                 "family": model2.family_of(r["arm"]), "T": T, "T_pm2": T, "shape": data.parse_label(r["label"]),
                                 "merge_us": 0.0, "gather_us": 0.0, "mult_us": 0.0, "confirmed": (r["label"], r["arm"]) in conf})


# ----------------------------------------------------------------------------------------------------------------- fitting

FEATURE_SETS = {
    "min": {"matrix": [0, 1, 2], "fetch": [0, 1, 2], "store": [0, 1, 2], "loop": [0, 1], "setup": [0, 1], "drain": [0, 1, 2]},
    "full": None,
}


def fit_laws(rows, cfg):
    laws, delta = {}, {}
    for ph in fx.PHASES:
        X, y, fam = [], [], []
        for r in rows:
            v = r["measured"][ph]
            if v <= 0:
                continue
            X.append(fx.phase_features(ph, fx.form_vec(r["arm"], PROPS[r["arm"]]), r["R"], r["q"], cfg.get("qfeat", False), cfg.get("ldsfeat", False), cfg.get("skfeat", False)))
            y.append(math.log(v))
            fam.append(r["family"])
        X, y = np.array(X), np.array(y)
        sel = FEATURE_SETS[cfg["feat"]]
        cols = (sel[ph] if not cfg.get("qfeat") else [c for c in sel[ph]]) if sel else list(range(X.shape[1]))
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-9] = 0.0
        Z = np.where(scale > 0, (X - mean) / np.where(scale > 0, scale, 1.0), 0.0)
        Z[:, 0] = 1.0
        A = Z[:, cols]
        pen = np.eye(len(cols)) * cfg["ridge"]
        pen[0, 0] = 0.0
        w = np.linalg.solve(A.T @ A + pen, A.T @ y)
        full = np.zeros(X.shape[1])
        full[cols] = w
        res = y - A @ w
        laws[ph] = {"w": full.tolist(), "mean": mean.tolist(), "scale": scale.tolist(), "standardized": True, "cols": cols,
                    "rms_log": float(np.sqrt((res ** 2).mean()))}
        d = {}
        if cfg["fam"] is not None:
            by = {}
            for f_, e in zip(fam, res):
                by.setdefault(f_, []).append(e)
            d = {f_: sum(es) / (len(es) + cfg["fam"]) for f_, es in by.items()}
        delta[ph] = d
    return laws, delta


def gather_samples(targets):
    """{output pixels M: [gather ns per texel]} of the training pairs that have an im2col gather dispatch (no merge needed)."""
    ga = {}
    for t in targets:
        if t["gather_us"] > 0 and t["geo"]["gathered_texels"] > 0:
            ga.setdefault(t["shape"]["M"], []).append(t["gather_us"] * 1000 / t["geo"]["gathered_texels"])
    return ga


def fit_dispatch_laws(targets):
    mg = [t["merge_us"] * 1000 / t["geo"]["merge_texels"] for t in targets if t["merge_us"] > 0 and t["geo"]["merge_texels"] > 0]
    if not mg:
        raise ValueError("no split-K pair with a merge dispatch in the training data: the merge law cannot be fitted")
    return st.median(mg), gather_samples(targets)


def gather_law(ga, kind, pts=()):
    """ga: {M: [ns per texel]}; pts: [(texels, gather time)] for the affine law."""
    if kind == "affine" and len(pts) >= 3:
        X = np.array([[1.0, x / 1000.0] for x, _ in pts])
        y = np.array([u for _, u in pts])
        w = 1.0 / y
        (a, b), *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        return {"kind": "affine", "a_us": float(max(a, 0.0)), "b_ns": float(b)}
    if not ga:
        raise ValueError("no im2col pair with a gather dispatch in the training data: the gather law cannot be fitted")
    if kind == "const" or len(ga) < 2:
        allv = [v for vs in ga.values() for v in vs]
        return {"kind": "const", "ns": st.median(allv)}
    pts = sorted((math.log2(M), st.median(vs)) for M, vs in ga.items())
    return {"kind": "plane_pw", "points": pts}


SKOVH_W = (2, 4, 6, 8, 10, 15, 20, 30, 50, 80, 120)


def fit_splitk_overhead(targets):
    """Split-K route overhead law (780M) on the training pairs' PLAIN processes: y = route - shader times - one barrier, the barrier being
    the median route minus shaders of the plain and direct non-split-K pairs (their only time outside the shaders). Least squares of
    y = a + b x with x = scratch MB x min(1, W / multiply kernel us), W on a grid by mean absolute error. i2c split-K pairs are left out
    (their route also holds the gather boundary)."""
    one = [t for t in targets if t["mult_us"] > 0 and PROPS[t["arm"]]["k_slices"] == 1 and PROPS[t["arm"]]["route"] != "i2c"]
    sk = [t for t in targets if t["mult_us"] > 0 and t["merge_us"] > 0 and PROPS[t["arm"]]["k_slices"] > 1 and PROPS[t["arm"]]["route"] != "i2c"]
    if len(sk) < 3 or not one:
        raise ValueError("too few split-K pairs in the training data: the split-K overhead law cannot be fitted")
    b0 = st.median(t["T_pm2"] - t["mult_us"] for t in one)
    y = np.array([t["T_pm2"] - t["mult_us"] - t["merge_us"] - t["gather_us"] - b0 for t in sk])
    best = None
    for W in SKOVH_W:
        x = np.array([t["geo"]["merge_texels"] * 8e-6 * min(1.0, W / t["mult_us"]) for t in sk])
        (a, b), *_ = np.linalg.lstsq(np.stack([np.ones_like(x), x], axis=1), y, rcond=None)
        loss = float(np.mean(np.abs(a + b * x - y)))
        if best is None or loss < best[0]:
            best = (loss, {"kind": "backlog", "a_us": float(a), "us_per_MB": float(b), "W_us": float(W), "barrier_us": float(b0), "n": len(sk), "train_mae_us": loss})
    return best[1]


def fit_scalars(model, targets, cfg):
    """theta in a grid; per theta (start, scale) by a coarse-to-fine grid on the mean absolute log error of the route time (merge and gather
    taken from their laws). Returns (loss, theta, start, scale)."""
    best = None
    y = np.array([t["T"] for t in targets])
    n = np.array([sum(p["count"] for p in t["geo"]["parts"]) for t in targets], float)
    other = np.zeros(len(targets))
    ovh = model.p.get("skovh")
    sk_mb = np.zeros(len(targets))
    for i, t in enumerate(targets):
        f = model.props[t["arm"]]
        if f["k_slices"] > 1:
            other[i] += model.merge_us(t["geo"]["merge_texels"])
            if ovh:
                other[i] += ovh["a_us"]
                sk_mb[i] = t["geo"]["merge_texels"] * 8e-6
        if f["route"] == "i2c":
            other[i] += model.gather_us(t["shape"]["M"], t["geo"]["gathered_texels"])
    for theta in cfg["thetas"]:
        model.p["theta"] = theta
        Z = np.zeros(len(targets))
        for i, t in enumerate(targets):
            for part in t["geo"]["parts"]:
                C, _ = model.group_cycles(t["arm"], t["family"], part["conc"] / model.cus, t["geo"]["q"])
                Z[i] += part["count"] * model.rounds(part["G"], part["conc"]) * C / 1000.0
        starts = np.linspace(0.0, 8.0, 33) if cfg["start"] == "fit" else np.array([float(cfg.get("start_us", 0.0)) if cfg["start"] == "zero" else float(cfg["start_us"])])
        scales = np.exp(np.linspace(math.log(0.5), math.log(3.0), 61))
        for _ in range(3):
            P = starts[:, None, None] * n[None, None, :] + scales[None, :, None] * Z[None, None, :]
            if ovh:
                P = P + ovh["us_per_MB"] * sk_mb[None, None, :] * np.minimum(1.0, ovh["W_us"] / np.maximum(P, 1e-6))
            P = P + other[None, None, :]
            L = np.abs(np.log(np.maximum(P, 1e-3) / y[None, None, :])).mean(axis=2)
            i, j = np.unravel_index(np.argmin(L), L.shape)
            loss, start, scale = float(L[i, j]), float(starts[i]), float(scales[j])
            if cfg["start"] == "fit":
                ds = (starts[1] - starts[0]) if len(starts) > 1 else 0
                starts = np.clip(np.linspace(start - ds, start + ds, 17), 0.0, None)
            dj = math.log(scales[1] / scales[0])
            scales = np.exp(np.linspace(math.log(scale) - dj, math.log(scale) + dj, 17))
        if best is None or loss < best[0]:
            best = (loss, theta, start, scale)
    return best


PROPS = None
P8 = None


def fit(D, cfg, rows, targets, floor=None):
    laws, delta = fit_laws(rows, cfg)
    merge_ns, ga = fit_dispatch_laws(targets)
    pts = [(t["geo"]["gathered_texels"], t["gather_us"]) for t in targets if t["gather_us"] > 0 and t["geo"]["gathered_texels"] > 0]
    mpts = [(t["geo"]["merge_texels"], t["merge_us"]) for t in targets if t["merge_us"] > 0 and t["geo"]["merge_texels"] > 0]
    mg = {"kind": "const", "ns": merge_ns}
    if cfg.get("merge", "affine") == "affine" and len(mpts) >= 3:
        X = np.array([[1.0, x / 1000.0] for x, _ in mpts])
        y = np.array([u for _, u in mpts])
        (a, b), *_ = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)
        mg = {"kind": "affine", "a_us": float(max(a, 0.0)), "b_ns": float(b)}
    p = {"laws": laws, "delta": delta, "merge_ns": merge_ns, "merge": mg, "gather": gather_law(ga, cfg["gather"], pts), "theta": 0.0, "scale": 1.0, "start_us": 0.0, "floor": floor if cfg["floor"] else None,
         "qfeat": bool(cfg.get("qfeat")), "ldsfeat": bool(cfg.get("ldsfeat"))}
    if cfg.get("skfeat"):
        p["skfeat"] = True
    if cfg.get("skovh"):
        p["skovh"] = fit_splitk_overhead(targets)
    m = mv.ModelV2(p, D.props, D.caps, D.cus)
    loss, theta, start, scale = fit_scalars(m, targets, cfg)
    p.update({"theta": theta, "start_us": start, "scale": scale, "cfg": cfg, "train_loss": loss})
    if cfg.get("cscale"):
        ratios = {}
        for t in targets:
            f_ = D.props[t["arm"]]
            part = t["geo"]["parts"][0]
            pr = m.predict(t["shape"], t["arm"], t["family"], t["geo"])["total"]
            area = f_["m"] * f_["n"]
            key = ("S" if area <= 1024 else "M" if area <= 4096 else "L") + ("1" if part["G"] <= part["conc"] else "n")
            ratios.setdefault(key, []).append(t["T"] / pr)
        p["cscale"] = {k: math.exp(sum(math.log(x) for x in v) / len(v) * len(v) / (len(v) + 10.0)) for k, v in ratios.items()}
    return m


def evaluate(m, targets):
    out = []
    for t in targets:
        pr = m.predict(t["shape"], t["arm"], t["family"], t["geo"])["total"]
        out.append((t, pr / t["T"] - 1.0))
    return out


def summarize(errs):
    a = [abs(e) for _, e in errs]
    if not a:
        return {"n": 0}
    return {"n": len(a), "median": st.median(a), "within20": sum(x <= 0.2 for x in a) / len(a), "bias": st.median([e for _, e in errs])}


def cross_validate(D, cfg, scheme, floor=None, scope=lambda t: True):
    """scheme: layer | net | family. The held-out group's records and targets leave every fit; errors are collected on targets passing `scope`."""
    key = {"layer": lambda x: x["layer"] if "layer" in x else x["label"], "net": lambda x: x.get("net"), "family": lambda x: x["family"]}[scheme]
    rkey = {"layer": lambda r: r["label"], "net": lambda r: NETOF.get(r["label"]), "family": lambda r: r["family"]}[scheme]
    groups = sorted({key(t) for t in D.targets if scope(t) and t.get("train", True)})
    held = [t for t in D.targets if not t.get("train", True)]
    errs = []
    for g in groups:
        tr_t = [t for t in D.targets if key(t) != g and t.get("train", True)]
        tr_r = [r for r in D.rows if rkey(r) != g]
        m = fit(D, cfg, tr_r, tr_t, floor)
        errs += evaluate(m, [t for t in D.targets if key(t) == g and scope(t) and t.get("train", True)])
    if held:
        m = fit(D, cfg, D.rows, [t for t in D.targets if t.get("train", True)], floor)
        errs += evaluate(m, held)
    return errs


NETOF = {}


def setup_globals(D):
    global PROPS, P8
    P8 = params_mod.default().v("P8.onewg.batch200")
    PROPS = D.props
    for t in D.targets:
        NETOF[t["layer"]] = t["net"]


CONFIGS = {
    "base": {"feat": "full", "ridge": 1.0, "fam": None, "thetas": [0.0], "start": "fit", "gather": "affine", "merge": "affine", "floor": False},
}
TOGGLES = [("feat", {"feat": "min"}), ("ridge", {"ridge": 5.0}), ("fam", {"fam": 2.0}), ("rounds", {"thetas": [0.0, 0.5, 1.0]}), ("start0", {"start": "zero"}),
           ("start_p8", {"start": "p8"}), ("floor", {"floor": True}), ("qfeat", {"qfeat": True}), ("cscale", {"cscale": True}),
           ("ridge10", {"ridge": 10.0}), ("rounds5", {"thetas": [0.0, 0.25, 0.5, 0.75, 1.0]}), ("lds", {"ldsfeat": True})]
if os.environ.get("PERF_MODEL_SK_TOGGLES") == "1":
    # 780M part C: the split-K route overhead law and the split-K indicator in the setup, drain, store and loop laws, offered to the
    # stepwise choice only when asked, so the earlier choices (overnight, part A) reproduce unchanged
    TOGGLES = TOGGLES + [("skovh", {"skovh": True}), ("skfeat", {"skfeat": True})]
SCHEMES = ("layer", "net", "family")


def per_set(errs):
    """Median absolute error per target set: v1 calibration (calib + addon), calibration v2, development."""
    out = {}
    # 780M round 2: the second calibration set (cal3) joins the calibration-v2 group (absent unless PERF_MODEL_SETS names it)
    for name, sets in (("v1cal", ("calib", "addon")), ("cal2", ("cal2", "cal3")), ("dev", ("dev",)), ("startup", ("startup",)), ("floor", ("floor",))):
        e = [(t, x) for t, x in errs if t["set"] in sets]
        out[name] = summarize(e)
    return out


def criterion(errs_net, errs_fam):
    """Declared rule: mean over the two calibration sets (v1 calibration, calibration v2) of the mean of the leave-one-network-out and
    leave-one-family-out median absolute errors of the held-out predictions. The development set is not in it (checked, never chosen on)."""
    a, b = per_set(errs_net), per_set(errs_fam)
    vals = [(a[k]["median"] + b[k]["median"]) / 2 for k in ("v1cal", "cal2") if a[k]["n"]]
    return sum(vals) / len(vals)


def choose(D, floor=None, log=print):
    """Stepwise term choice (declared before the blind set): start from the base combination, try every toggle, keep the one that lowers the
    criterion by more than 0.3 percentage points, repeat; the dev set is evaluated on every run for the record and never enters the criterion.
    Returns (cfg, table of every run)."""
    cfg = dict(CONFIGS["base"])
    table = []

    three = data.DEVICE == "780m"   # 780M port: leave-one-layer-out joins the criterion (mean of the three schemes' medians)

    def run(c):
        en = cross_validate(D, c, "net", floor)
        ef = cross_validate(D, c, "family", floor)
        v = criterion(en, ef)
        row = {"cfg": c, "criterion": v, "net": per_set(en), "family": per_set(ef)}
        if three:
            el = cross_validate(D, c, "layer", floor)
            row["layer"] = per_set(el)
            vals = [per_set(e)[k]["median"] for e in (en, ef, el) for k in ("v1cal", "cal2") if per_set(e)[k]["n"]]
            v = row["criterion"] = sum(vals) / len(vals)
        table.append(row)
        log(f"  crit {v:.4f} dev(net) {per_set(en)['dev'].get('median')} {c}")
        return v
    cur = run(cfg)
    used = set()
    while True:
        best = None
        for k, upd in TOGGLES:
            if k in used or (k.startswith("start") and any(u.startswith("start") for u in used)):
                continue
            c = {**cfg, **upd}
            if c["start"] == "p8":
                c["start_us"] = P8
            val = run(c)
            if val < cur - 0.003 and (best is None or val < best[0]):
                best = (val, k, c)
        if best is None:
            break
        cur, cfg = best[0], best[2]
        used.add(best[1])
        log(f"keep {best[1]} -> {cur:.4f}")
    return cfg, table


def noise_table(errs, edges, min_n=20):
    """sigma of the log prediction error by (form class, bin of the predicted time) from cross-validated errors [(target, error)]."""
    import rank_v2 as rk
    cells = {}
    for t, e in errs:
        pred = t["T"] * (1.0 + e)
        b = sum(pred > x for x in edges)
        cls = rk.form_class(PROPS[t["arm"]])
        cells.setdefault(f"{cls}|{b}", []).append(abs(math.log(1.0 + e)))
        cells.setdefault(f"*|{b}", []).append(abs(math.log(1.0 + e)))
    sig = {k: 1.4826 * st.median(v) for k, v in cells.items() if len(v) >= min_n}
    allv = [abs(math.log(1.0 + e)) for _, e in errs]
    return {"bin_edges_us": edges, "sigma": sig, "default": 1.4826 * st.median(allv), "cells": {k: len(v) for k, v in cells.items()}}


def load_floor():
    p = W2 / f"params/floor-{data.DEVICE}.json"
    return json.loads(p.read_text())["floor"] if p.exists() else None


def gather_cv(D):
    """Leave-one-layer-out median absolute error of the gather dispatch time of the i2c pairs, for every gather law (the kit's EXT-CHOICE refinement:
    the gather is judged on its own time, since the route time hides it). Returns {kind: (median error, n)}."""
    tg = [t for t in D.targets if t["gather_us"] > 0 and t["geo"]["gathered_texels"] > 0]
    out = {}
    for kind in ("const", "plane_pw", "affine"):
        errs = []
        for lab in sorted({t["layer"] for t in tg}):
            tr = [t for t in tg if t["layer"] != lab]
            ga = gather_samples(tr)
            pts = [(t["geo"]["gathered_texels"], t["gather_us"]) for t in tr]
            g = gather_law(ga, kind, pts)
            m = mv.ModelV2({"gather": g}, D.props, D.caps, D.cus)
            for t in tg:
                if t["layer"] == lab:
                    errs.append(abs(m.gather_us(t["shape"]["M"], t["geo"]["gathered_texels"]) / t["gather_us"] - 1))
        out[kind] = (st.median(errs), len(errs))
    return out


def merge_cv(D):
    """Leave-one-layer-out median absolute error of the split-K merge dispatch time: constant ns per texel against fixed cost plus rate."""
    tg = [t for t in D.targets if t["merge_us"] > 0 and t["geo"]["merge_texels"] > 0]
    out = {}
    for kind in ("const", "affine"):
        errs = []
        for lab in sorted({t["layer"] for t in tg}):
            tr = [t for t in tg if t["layer"] != lab]
            if kind == "const":
                ns = st.median([t["merge_us"] * 1000 / t["geo"]["merge_texels"] for t in tr])
                f_ = lambda x, ns=ns: ns * x / 1000.0  # noqa: E731
            else:
                X = np.array([[1.0, t["geo"]["merge_texels"] / 1000.0] for t in tr])
                y = np.array([t["merge_us"] for t in tr])
                (a, b), *_ = np.linalg.lstsq(X / y[:, None], np.ones(len(y)), rcond=None)
                f_ = lambda x, a=a, b=b: max(a, 0.0) + b * x / 1000.0  # noqa: E731
            errs += [abs(f_(t["geo"]["merge_texels"]) / t["merge_us"] - 1) for t in tg if t["layer"] == lab]
        out[kind] = (st.median(errs), len(errs))
    return out


def final_params(D, cfg, floor, z=1.0, edges=None):
    """Fit on everything, add the noise table from the leave-one-network-out errors, write params/phase-params-<device>-v2.json."""
    errs = cross_validate(D, cfg, "net", floor)
    m = fit(D, cfg, D.rows, D.targets, floor)
    if edges is None:
        d = json.loads((W2 / "calib2/pairs.json").read_text())
        edges = [d["t_short_us"], d["t_long_us"]]
    m.p["noise"] = {**noise_table(errs, edges), "z": z}
    stock_sig = 0.25
    m.p["noise"]["stock_sigma"] = stock_sig
    m.p["noise"]["errors_from"] = "leave-one-network-out"
    out = W2 / "params" / f"phase-params-{data.DEVICE}-v2.json"
    out.write_text(json.dumps(m.p, indent=1) + "\n")
    return m, errs, out


Z_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
Z_COVER = 0.90


def choose_z(D, cfg, floor, edges):
    """780M port: the range parameter z by cross-validation, declared before the blind set is ranked. The noise table is built from
    the leave-one-network-out errors (as final_params does); its coverage is checked on the leave-one-layer-out and leave-one-family-out
    errors: a held-out pair is covered when its measured time lies in pred x exp(+-z sigma). z is the smallest grid value whose
    coverage, the lower of the two schemes, is at least 90 %."""
    import rank_v2 as rk
    nt = noise_table(cross_validate(D, cfg, "net", floor), edges)
    held = {sch: cross_validate(D, cfg, sch, floor) for sch in ("layer", "family")}
    table = []
    for z in Z_GRID:
        cov = {}
        for sch, errs in held.items():
            ok = [abs(math.log(1.0 + e)) <= z * rk.sigma_of(nt, t["T"] * (1.0 + e), rk.form_class(PROPS[t["arm"]])) for t, e in errs]
            cov[sch] = sum(ok) / len(ok)
        table.append({"z": z, "coverage": cov})
    pick = next((r["z"] for r in table if min(r["coverage"].values()) >= Z_COVER), Z_GRID[-1])
    return pick, table


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cv"
    D = Data()
    setup_globals(D)
    floor = load_floor()
    print(len(D.rows), "records,", len(D.targets), "targets, floor", "yes" if floor else "no")
    if cmd == "cv":
        for name, cfg in [("base", CONFIGS["base"])] + [(f"+{k}", {**CONFIGS["base"], **upd, **({"start_us": P8} if upd.get("start") == "p8" else {})}) for k, upd in TOGGLES]:
            for scheme in SCHEMES:
                errs = cross_validate(D, cfg, scheme, floor)
                print(name, scheme, {k: (round(v["median"], 4), round(v["within20"], 3), v["n"]) for k, v in per_set(errs).items() if v["n"]})
    elif cmd == "gather":
        print("gather", gather_cv(D))
        print("merge", merge_cv(D))
    elif cmd == "choose":
        cfg, table = choose(D, floor)
        (W2 / "choose.json").write_text(json.dumps({"cfg": cfg, "table": table}, indent=1, default=str) + "\n")
        print("chosen", cfg)
    elif cmd == "zcv":
        cfg = json.loads((W2 / "choose.json").read_text())["cfg"]
        d = json.loads((W2 / "calib2/pairs.json").read_text())
        z, table = choose_z(D, cfg, floor, [d["t_short_us"], d["t_long_us"]])
        (W2 / "zcv.json").write_text(json.dumps({"rule": choose_z.__doc__, "z": z, "table": table}, indent=1) + "\n")
        print("z", z, table)
    elif cmd == "fit":
        cfg = json.loads((W2 / "choose.json").read_text())["cfg"]
        m, errs, out = final_params(D, cfg, floor, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
        print("written", out, per_set(errs))
