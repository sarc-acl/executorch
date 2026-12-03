"""Second (phase-measured) model of FP16 cooperative-matrix convolutions on the Radeon 780M (design D3, D4).

Every parameter is a phase cost measured inside the real kernels on the calibration pairs (OUT/phase-params-780m.json,
written by model2/fit.py from OUT/phases/calib); none is fitted to an end-to-end time.

Per form and layer (times in microseconds, cycles of one wave):

    family f   = the form without its split-K, _dg, _i2c, _sd and study _lp<bytes> (LDS padding) suffixes; pattern p = pw | dg | i2c; drain d = sd | plain
    G          = work groups of a multiply dispatch (CM model.geometry: ceil(M/m) ceil(N/n) slices)
    cap        = resident work groups of the plain form (CM Model.capacity: the measured P3 point, else the P11 rule,
                 from the form's VGPRs and shared memory of its compile statistics)
    R          = min(G, cap) / CUS, resident work groups per CU; CUS = the hardware parameter P11.cu_count_query, else 12 (the 780M)
    q          = mean K steps of a group (the slices' steps, the last slice clipped)
    law(R)     = a + b R  (a, b of the family; fetch per pattern, drain per drain type); a law marked not established
                 is replaced by the value of the nearest calibration pair of the same family and pattern (in log R, then
                 log q)

    cycles of a group  C = setup(R) + q [fetch_p(R) + matrix(R) + store(R) + loop(R)] + drain_d(R)
        fetch, matrix, store: the cycles per K step of the group's slowest wave (the others wait at the barrier;
        D4: a K step lasts as long as its slowest wave), loop: the loop control and timing of that wave per K step
    dispatch time      T_mult = kappa x G x C / min(G, cap) / 1000    (kappa: ns per cycle, the measured conversion)
    route time         T = sum over multiply dispatches T_mult + dispatches x P8 + T_merge + T_gather
        T_merge  = split-K: merge_ns_per_texel x partial texels / 1000 (measured merge dispatches of the calibration pairs)
        T_gather = im2col: gather_ns_per_texel x gathered texels / 1000 (measured im2col producer dispatches)

Per-phase output: the share of T of each term (setup, fetch, matrix, store, loop, drain, start, merge, gather), each
term = kappa x G x (its cycles) / min(G, cap) / 1000 for the in-kernel terms. A family, pattern or drain type without
calibration has no prediction (None).
"""
import json
import math
import re
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
CUS = 12   # fallback of residency_scale: the 780M's compute-unit count


def residency_scale(hw):
    """Scale of R: the compute-unit count the device parameters carry (id P11.cu_count_query), else the 780M's 12."""
    e = (getattr(hw, "e", None) or {}).get("P11.cu_count_query")
    return e["value"] if e else CUS


def family_of(arm):
    a = arm
    for _ in range(3):
        a = re.sub(r"_(sk\d|dg|i2c|ck|sd|lp\d+)(?=_|$)", "", a)
    return a


def pattern_of(form):
    return form["route"]


def drain_of(form):
    return "sd" if form["sg_drain"] else "plain"


def law_value(law, R, q):
    if law.get("established", True):
        return law["a"] + law["b"] * R
    pts = law["points"]   # nearest calibration pair: log R first, then log q
    best = min(pts, key=lambda p: (abs(math.log(max(p["R"], 1e-9) / max(R, 1e-9))), abs(math.log(max(p["q"], 1) / max(q, 1)))))
    return best["value"]


class Model2:
    def __init__(self, params, cm_model, geometry):
        """params: phase-params-780m.json; cm_model: CM model.Model (for capacity, P8); geometry: CM model.geometry."""
        self.p = params
        self.cm = cm_model
        self.geometry = geometry
        self.kappa = params["conversion"]["ns_per_cycle"]
        self.p8 = params["start_us_per_dispatch"]
        self.cus = residency_scale(getattr(cm_model, "P", None))

    def covered(self, arm, form):
        f = self.p["families"].get(family_of(arm))
        if f is None:
            return False, f"family {family_of(arm)} not calibrated"
        L = f["laws"]
        for k in (f"fetch.{pattern_of(form)}", "matrix", "store", "loop", "setup", f"drain.{drain_of(form)}"):
            if k not in L:
                return False, f"law {k} of {family_of(arm)} not calibrated"
        if form["k_slices"] > 1 and self.p.get("merge") is None:
            return False, "no merge law"
        if form["route"] == "i2c" and self.p.get("gather") is None:
            return False, "no gather law"
        return True, None

    def group_cycles(self, arm, form, R, q):
        L = self.p["families"][family_of(arm)]["laws"]
        v = {"setup": law_value(L["setup"], R, q),
             "fetch": q * law_value(L[f"fetch.{pattern_of(form)}"], R, q),
             "matrix": q * law_value(L["matrix"], R, q),
             "store": q * law_value(L["store"], R, q),
             "loop": q * law_value(L["loop"], R, q),
             "drain": law_value(L[f"drain.{drain_of(form)}"], R, q)}
        return {k: max(0.0, x) for k, x in v.items()}

    def predict(self, shape, arm, form, aco):
        ok, why = self.covered(arm, form)
        if not ok:
            return {"total": None, "why": why}
        g = self.geometry(shape, form)
        # A device without compile statistics (no RADV): the measured peak of resident work groups of each form
        # (residency probe) goes into the parameter file as "capacity_by_form": {form: groups} and is used as is.
        measured = (self.p.get("capacity_by_form") or {}).get(arm)
        cap, cap_src = (measured, "capacity_by_form") if measured else self.cm.capacity(form, aco["vgprs"], aco["lds"])
        if cap <= 0:
            return {"total": None, "why": "capacity 0"}
        s = form["k_slices"]
        q = sum(g["slice_steps"]) / s
        terms = dict.fromkeys(("setup", "fetch", "matrix", "store", "loop", "drain"), 0.0)
        parts = []
        for part in g["parts"]:
            G = part["G"]
            conc = min(G, cap)
            R = conc / self.cus
            c = self.group_cycles(arm, form, R, q)
            for k, x in c.items():
                terms[k] += part["count"] * self.kappa * G * x / conc / 1000.0
            parts.append({"G": G, "count": part["count"], "resident": conc, "R_per_cu": R, "q": q,
                          "group_cycles": c, "group_cycles_total": sum(c.values())})
        terms["start"] = g["dispatches"] * self.p8
        terms["merge"] = self.p["merge"]["ns_per_texel"] * g["merge_texels"] / 1000.0 if s > 1 else 0.0
        gather = 0.0
        if form["route"] == "i2c":
            gather = self.p["gather"]["ns_per_texel"] * shape["M"] * g["k_packed"] / 4.0 * g["im2col_plan"]["chunks"] / 1000.0
        terms["gather"] = gather
        total = sum(terms.values())
        return {"total": total, "terms": terms, "shares": {k: v / total for k, v in terms.items()},
                "capacity": cap, "capacity_source": cap_src, "parts": parts, "G": g["G"], "dispatches": g["dispatches"]}


def load_params(path=None):
    import data
    return json.loads(Path(path or KIT / "params" / f"phase-params-{data.DEVICE}.json").read_text())
