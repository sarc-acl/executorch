"""Extended phase-measured model (PM3): model2.Model2 with optional terms, each switched by the parameter file's "ext" block.

The kit's model2.py stays as it is. A term is active only if its entry is in params["ext"]:

    rounds        T_mult uses ceil(G / conc) rounds of a group's cycles in place of G / conc
    gather        gather ns per texel from the plane size (output pixels M): "plane_line" a + b log2 M, "plane_pw" piecewise linear in log2 M
    class_cost    cycles of the instrumented kernel divided by (1 + cost of the form's tile class), cost = PROF over PLAIN of the calibration
    counter       group cycles times exp(beta (share_hat - mean)), share_hat = a counter share (hardware counter over wave cycles) predicted from the
                  static properties (log R, log q, log tile area) by a law fitted on calibration data; the layer's own counters are never read
    start         dispatch start-up fitted from the route interval minus the sum of its dispatches' shader times, in place of the hardware parameter P8

The parameter file is written by fit_ext.py; it holds the families' laws in the kit's format.
"""
import math

import model2


def interp(points, x):
    """Piecewise linear through sorted (x, y) points, flat outside."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return points[-1][1]


def tile_class(form, small):
    return f"t{form['m']}x{form['n']}" + (":small" if small else "")


def class_cost(table, form, small):
    """Cost (instrumented over plain, minus 1) of the form's class; the tile alone when the (tile, small launch) class is empty; else 0."""
    for key in (tile_class(form, small), tile_class(form, False)):
        if key in table:
            return table[key]
    return table.get("all", 0.0)


def counter_features(R, q, form):
    return (1.0, math.log(max(R, 1e-9)), math.log(max(q, 1.0)), math.log(form["m"] * form["n"]))


class ModelExt(model2.Model2):
    def __init__(self, params, cm_model, geometry):
        super().__init__(params, cm_model, geometry)
        self.ext = params.get("ext", {})
        if "start" in self.ext:
            self.p8 = self.ext["start"]["us_per_dispatch"]

    def gather_ns(self, M):
        g = self.ext["gather"]
        x = math.log2(max(M, 1))
        if g["kind"] == "plane_line":
            return max(g["a"] + g["b"] * x, 0.0)
        return max(interp([tuple(p) for p in g["points"]], x), 0.0)

    def predict(self, shape, arm, form, aco):
        ok, why = self.covered(arm, form)
        if not ok:
            return {"total": None, "why": why}
        g = self.geometry(shape, form)
        measured = (self.p.get("capacity_by_form") or {}).get(arm)
        cap, cap_src = (measured, "capacity_by_form") if measured else self.cm.capacity(form, aco["vgprs"], aco["lds"])
        if cap <= 0:
            return {"total": None, "why": "capacity 0"}
        s = form["k_slices"]
        q = sum(g["slice_steps"]) / s
        ext = self.ext
        small = g["G"] <= 8
        cls = 1.0 / (1.0 + class_cost(ext["class_cost"], form, small)) if "class_cost" in ext else 1.0
        terms: dict = dict.fromkeys(("setup", "fetch", "matrix", "store", "loop", "drain"), 0.0)
        parts = []
        for part in g["parts"]:
            G = part["G"]
            conc = min(G, cap)
            R = conc / self.cus
            c = self.group_cycles(arm, form, R, q)
            fac = cls
            if "counter" in ext:
                ct = ext["counter"]
                share = sum(w * x for w, x in zip(ct["law"], counter_features(R, q, form)))
                fac *= math.exp(ct["beta"] * (share - ct["mean"]))
            mult = math.ceil(G / conc) if "rounds" in ext else G / conc
            for k, x in c.items():
                terms[k] += part["count"] * self.kappa * mult * x * fac / 1000.0
            parts.append({"G": G, "count": part["count"], "resident": conc, "R_per_cu": R, "q": q,
                          "group_cycles": c, "group_cycles_total": sum(c.values())})
        terms["start"] = g["dispatches"] * self.p8
        terms["merge"] = self.p["merge"]["ns_per_texel"] * g["merge_texels"] / 1000.0 if s > 1 else 0.0
        gather = 0.0
        if form["route"] == "i2c":
            ns = self.gather_ns(shape["M"]) if "gather" in ext else self.p["gather"]["ns_per_texel"]
            gather = ns * shape["M"] * g["k_packed"] / 4.0 * g["im2col_plan"]["chunks"] / 1000.0
        terms["gather"] = gather
        total = sum(terms.values())
        return {"total": total, "terms": terms, "shares": {k: v / total for k, v in terms.items()},
                "capacity": cap, "capacity_source": cap_src, "parts": parts, "G": g["G"], "dispatches": g["dispatches"]}
