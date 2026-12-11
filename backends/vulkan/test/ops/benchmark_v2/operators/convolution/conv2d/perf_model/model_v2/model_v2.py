"""model_v2.py: the v2 phase model of the FP16 cooperative-matrix convolutions (SPEC-v2).

Time of one (form, layer) route, in microseconds:

    T = sum over multiply dispatches [ start + scale x X x C(R, q) ]  +  merge (split-K)  +  gather (im2col)      then  max(T, floor)

    R        = min(G, capacity) / CUS                 resident work groups per compute unit (the measured capacity of the form)
    X        = G / conc + theta (ceil(G / conc) - G / conc)      work-group rounds: theta 0 fractional, 1 whole rounds
    C(R, q)  = setup + drain + q (fetch + matrix + store + loop)   cycles of one work group; every phase is a law
               log value = w . phi(form properties, R, q) + delta[family]         (shared across families; delta only where fitted)
    start    = the dispatch start-up, fitted from the route interval against the cycles (never added twice: the kit's group setup
               and drain cycles already hold the time a one-group launch takes)
    gather   = ns per gathered texel, piecewise linear in log2 of the output pixels
    merge    = ns per split-K partial texel
    skovh    = split-K route overhead (780M, optional): a + b x the scratch MB written in the last W us of the multiply at its mean rate
               (the writes still draining after the multiply's waves end, before the merge can start)
    floor    = bytes read and written over a bandwidth, plus the start

`predict(shape, arm)` returns the total and its terms. Parameters come from a dict written by fit_v2.py; nothing is typed here."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_v2 as fx  # noqa: E402


def interp(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return points[-1][1]


class ModelV2:
    def __init__(self, params, props, caps, cus):
        self.p, self.props, self.caps, self.cus = params, props, caps, cus
        self._vec = {}

    def vec(self, arm):
        if arm not in self._vec:
            self._vec[arm] = fx.form_vec(arm, self.props[arm])
        return self._vec[arm]

    def phase_cycles(self, arm, family, R, q):
        v = self.vec(arm)
        out = {}
        for ph in fx.PHASES:
            law = self.p["laws"][ph]
            phi = fx.phase_features(ph, v, R, q, self.p.get("qfeat", False), self.p.get("ldsfeat", False), self.p.get("skfeat", False))
            x = law["w"][0] + sum(w * (f - m) / s for w, f, m, s in zip(law["w"][1:], phi[1:], law["mean"][1:], law["scale"][1:]) if s)
            x += self.p["delta"].get(ph, {}).get(family, 0.0)
            out[ph] = math.exp(x)
        return out

    def group_cycles(self, arm, family, R, q):
        c = self.phase_cycles(arm, family, R, q)
        return c["setup"] + c["drain"] + q * (c["fetch"] + c["matrix"] + c["store"] + c["loop"]), c

    def rounds(self, G, conc):
        x = G / conc
        return x + self.p["theta"] * (math.ceil(G / conc) - x)

    def class_scale(self, f, part):
        """Correction of the time scale by tile-area class and by launch (one round or several), fitted on the training pairs; 1 when off."""
        cs = self.p.get("cscale")
        if not cs:
            return 1.0
        area = f["m"] * f["n"]
        cls = "S" if area <= 1024 else "M" if area <= 4096 else "L"
        return cs.get(f"{cls}{'1' if part['G'] <= part['conc'] else 'n'}", 1.0)

    def gather_ns(self, M):
        g = self.p["gather"]
        if g["kind"] == "const":
            return g["ns"]
        return max(interp([tuple(pt) for pt in g["points"]], math.log2(max(M, 1))), 0.0)

    def merge_us(self, texels):
        """Split-K merge dispatch: a fixed cost and a rate per partial texel (kind affine), or ns per texel alone."""
        mg = self.p.get("merge")
        if mg and mg["kind"] == "affine":
            return mg["a_us"] + mg["b_ns"] * texels / 1000.0
        return (mg["ns"] if mg else self.p["merge_ns"]) * texels / 1000.0

    def splitk_overhead_us(self, merge_texels, mult_us):
        """Split-K route overhead: the multiply's scratch writes (merge_texels x 8 bytes) still draining when its waves end, priced as
        a + b x the megabytes written in the last W us at the kernel's mean rate; 0 when the parameters have no `skovh` law."""
        o = self.p.get("skovh")
        if not o:
            return 0.0
        return o["a_us"] + o["us_per_MB"] * merge_texels * 8e-6 * min(1.0, o["W_us"] / max(mult_us, 1e-6))

    def gather_us(self, M, texels):
        """Time of the im2col gather dispatch(es): constant or piecewise ns per texel, or affine in the gathered texels (a fixed cost and a rate)."""
        g = self.p["gather"]
        if g["kind"] == "affine":
            return g["a_us"] + g["b_ns"] * texels / 1000.0
        return self.gather_ns(M) * texels / 1000.0

    def predict(self, shape, arm, family, geo=None):
        f = self.props[arm]
        cap = self.caps[arm]
        geo = geo or fx.layer_geometry(shape, f, cap)
        q = geo["q"]
        terms = {"start": 0.0, "cycles": 0.0, "merge": 0.0, "gather": 0.0}
        for part in geo["parts"]:
            R = part["conc"] / self.cus
            C, _ = self.group_cycles(arm, family, R, q)
            terms["cycles"] += part["count"] * self.p["scale"] * self.class_scale(f, part) * self.rounds(part["G"], part["conc"]) * C / 1000.0
            terms["start"] += part["count"] * self.p["start_us"]
        if f["k_slices"] > 1:
            terms["merge"] = self.merge_us(geo["merge_texels"])
            if self.p.get("skovh"):
                terms["skovh"] = self.splitk_overhead_us(geo["merge_texels"], terms["start"] + terms["cycles"])
        if f["route"] == "i2c":
            terms["gather"] = self.gather_us(shape["M"], geo["gathered_texels"])
        total = sum(terms.values())
        fl = self.p.get("floor")
        if fl:
            floor = fl["start_us"] + (shape["M"] * (shape["cin"] + shape["cout"]) * 2.0) / (fl["bytes_per_us"])
            if floor > total:
                terms["floor_extra"] = floor - total
                total = floor
        return {"total": total, "terms": terms, "R": [p["conc"] / self.cus for p in geo["parts"]], "G": geo["G"]}
