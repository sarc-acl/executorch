"""rank_corr_v2.py: a small within-layer ranking correction on top of the v2 model (780M round 2; off unless a correction file is given).

v2 prices every form of a layer from shared phase laws; twin forms (`_sd`, `_tu` / `_ti`, `_bt`, `_dg`) differ only by flags in those laws.
The correction re-orders the forms of one layer:

    corrected log time(form, layer) = log v2 prediction + w . (phi(form, layer) - mean of phi over the features' training rows) / scale

Only differences between forms of the same layer matter for the order, so w is fitted on within-layer differences: for each training
layer the residuals r = log measured - log v2 prediction and the features are centred on the layer's (weighted) mean, then a weighted
ridge regression r ~ w . phi (standardized features, penalty `lam`). Weights favour the fast end of each layer, where the order is
decided: weight = exp(-(log t - log t_best) / tau) (tau None: equal weights). Training data: a rank set, layers on which every eligible
form was timed (screen, with confirm medians where they exist); never a phase record and never a blind layer.

Features (groups, chosen by cross-validation on the rank set, see the round-2 records):
  flags  the form's load-pattern flags of features_v2.form_vec (sd, tu, ti, bt, af, ps, dg, i2c, w16, bcm, unal, clamp) and split-K
  tile   log m, log n, log subgroups, log K slices
  phase  v2's own predicted shares of the route: start, the six phases of the group cycles (setup + drain, fetch, matrix, store, loop),
         merge + split-K overhead, gather
  occ    log R (resident groups per CU), log q (K steps per slice), the idle fraction of the last round (ceil(G/conc) - G/conc) / ceil(G/conc)
  inter  split-K x log M, split-K x log K, sd x log N, dg x log(KH KW), small plane (M <= 100) x split-K
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_v2 as fx  # noqa: E402

FLAGS = ("sd", "tu", "ti", "bt", "af", "ps", "dg", "i2c", "w16", "bcm", "unal", "clamp", "splitk")
GROUPS = {
    "flags": list(FLAGS),
    "tile": ["log_m", "log_n", "log_S", "log_ks"],
    "phase": ["sh_start", "sh_setdrain", "sh_fetch", "sh_matrix", "sh_store", "sh_loop", "sh_merge", "sh_gather"],
    "occ": ["log_R", "log_q", "idle"],
    "inter": ["sk_logM", "sk_logK", "sd_logN", "dg_logtaps", "small_sk"],
}


def features(model, shape, arm, family):
    """phi(form, layer) as a dict, from the form vector and v2's own prediction of this (form, layer)."""
    f = model.props[arm]
    v = model.vec(arm)
    geo = fx.layer_geometry(shape, f, model.caps[arm])
    pr = model.predict(shape, arm, family, geo)
    tot = pr["total"]
    t = pr["terms"]
    part = geo["parts"][0]
    R = part["conc"] / model.cus
    q = geo["q"]
    C, c = model.group_cycles(arm, family, R, q)
    cyc = t["cycles"]
    ph = {"setdrain": c["setup"] + c["drain"], "fetch": q * c["fetch"], "matrix": q * c["matrix"], "store": q * c["store"], "loop": q * c["loop"]}
    out = {fl: float(v[fl]) for fl in FLAGS}
    out.update({"log_m": math.log(f["m"]), "log_n": math.log(f["n"]), "log_S": math.log(f["subgroups"]), "log_ks": math.log(f["k_slices"])})
    out["sh_start"] = t["start"] / tot
    for k, x in ph.items():
        out[f"sh_{k}"] = cyc * x / C / tot
    out["sh_merge"] = (t.get("merge", 0.0) + t.get("skovh", 0.0)) / tot
    out["sh_gather"] = t.get("gather", 0.0) / tot
    rounds = math.ceil(part["G"] / part["conc"])
    out.update({"log_R": math.log(max(R, 1e-3)), "log_q": math.log(max(q, 1.0)), "idle": (rounds - part["G"] / part["conc"]) / rounds})
    sk = float(v["splitk"])
    out.update({"sk_logM": sk * math.log(shape["M"]), "sk_logK": sk * math.log(shape["K"]), "sd_logN": v["sd"] * math.log(shape["N"]),
                "dg_logtaps": v["dg"] * math.log(shape["kh"] * shape["kw"]), "small_sk": sk * float(shape["M"] <= 100)})
    return out, tot


def names_of(groups):
    return [n for g in groups for n in GROUPS[g]]


def fit(layers, groups, lam, tau):
    """layers: [[(phi dict, log v2 prediction, measured us)]] one list per training layer. -> correction dict (empty groups: zero)."""
    names = names_of(groups)
    if not names:
        return {"groups": [], "names": [], "w": [], "mean": [], "scale": [], "lam": lam, "tau": tau}
    X, y, wt = [], [], []
    for rows in layers:
        if len(rows) < 2:
            continue
        P = np.array([[phi[n] for n in names] for phi, _, _ in rows])
        r = np.array([math.log(t) - lp for _, lp, t in rows])
        lt = np.array([math.log(t) for _, _, t in rows])
        w = np.ones(len(rows)) if tau is None else np.exp(-(lt - lt.min()) / tau)
        w = w / w.sum()
        X.append(P - (w[:, None] * P).sum(0))
        y.append(r - (w * r).sum())
        wt.append(w)
    X, y, wt = np.vstack(X), np.concatenate(y), np.concatenate(wt)
    scale = np.sqrt((wt[:, None] * X ** 2).sum(0) / wt.sum())
    scale[scale < 1e-9] = 0.0
    Z = np.where(scale > 0, X / np.where(scale > 0, scale, 1.0), 0.0)
    A = Z * np.sqrt(wt)[:, None]
    b = y * np.sqrt(wt)
    w = np.linalg.solve(A.T @ A + lam * np.eye(len(names)), A.T @ b)
    return {"groups": list(groups), "names": names, "w": w.tolist(), "scale": scale.tolist(), "lam": lam, "tau": tau}


def delta(corr, phi):
    """log correction of one (form, layer); only its differences across the forms of a layer matter."""
    return sum(w * phi[n] / s for n, w, s in zip(corr["names"], corr["w"], corr["scale"]) if s)
