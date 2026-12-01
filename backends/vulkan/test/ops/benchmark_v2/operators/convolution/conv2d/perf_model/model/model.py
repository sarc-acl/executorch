"""Analytic GPU-time model of FP16 convolutions on the Radeon 780M (OpenSpec change conv2d-coopmat-780m-cost-model).

Times in microseconds. A prediction is a dict of named terms whose sum is the time (`total`).

Cooperative-matrix form c on a layer, all three variants (REPORT.md "Formula" states the same in words):

    T(c) = T_start + T_matrix + T_occupancy + T_barrier [+ T_fetch + T_stage + T_store]

    T_start     = dispatches(c) x P8.onewg.batch200                       (once per dispatch, not divided by O);
                  dispatches: the multiply (im2col route: one gather and one multiply per output-height tile and
                  channel chunk of conv2d_im2col_coopmat_plan), +1 merge for split-K or channel chunks
    T_matrix    = padded FLOP / R(reuse, acc)                             (P2, device-wide: not divided by O)
    T_occupancy = sum over the multiply dispatches and their rounds of the time a round loses against R
                  rounds: ceil(G / O_cap) rounds of O_cap groups, the last one holding the rest;
                  all three variants: a round of g groups runs at R x g / O_cap (rate proportional to resident
                  groups up to the capacity, design D1's example assumption), so every round costs one full round.
                  (Diagnostic "strict_p4ext", not a variant: a round runs at R x f(w), w = g x waves per group / SIMDs,
                  f from the P4 residency series extrapolated beyond its one measured pair.)
    T_barrier   = barriers of the dispatch x P7(wg); barriers = sum over groups of the K steps of the group's
                  slice (the last split-K slice is clipped) + 2 per drain pass (none for _sd)
                  (P7 device-wide: not divided by O); 32 invocations: 0 (static fact P7.w32.compiler_elided);
                  256: no parameter, absent in every variant
    T_fetch, T_stage, T_store: strict: absent (P5, P6, P9 unavailable); observation-based: staging = units x the
                  composite P6 observations (labelled not isolated), fetch and store absent (blocked by the P5 and
                  P9 handoff notes); calibrated: units x fitted constant.

Stock route: T = 2 M N K / rate_stock(shape), rate_stock from P10 (stock.py), used alone (P10 handoff).

O_cap = P3 of the form: the measured P3 point of (invocations, VGPRs, LDS bytes) when there is one, otherwise the
P11 rule that reproduces all 30 P3 points (P11.shared_per_cu): CUs x min(floor(LDS per CU / LDS), floor(2 x
min(waves per SIMD max, floor(VGPRs per SIMD / VGPRs)) / waves per group)).
"""
import math

VARIANTS = ("strict", "obs", "cal")
TERMS = ("start", "matrix", "occupancy", "barrier", "fetch", "stage", "store")


def ceil_div(a, b):
    return -(-a // b)


def live_taps(n_in, n_out, k, s, p, d):
    """conv2d_live_taps of Conv2dGemm.cpp: count of kernel taps (first to last live) that read the input."""
    first = last = -1
    for t in range(k):
        lo = t * d - p
        o0 = 0 if lo >= 0 else ceil_div(-lo, s)
        if o0 < n_out and lo + o0 * s < n_in:
            first = t if first < 0 else first
            last = t
    return 0 if first < 0 else last - first + 1


MAX_TEXTURE3D = 8192  # maxImageDimension3D (data/vulkaninfo-780m.txt): decides support only, never a predicted number                  # maxImageDimension3D of the 780M (vulkaninfo, data/vulkaninfo-780m.txt)
IM2COL_SCRATCH_BUDGET = 16 * 1024 * 1024  # kIm2colScratchBudgetBytes (Conv2dGemm.cpp)
FP16 = 2


def align_up(v, a):
    return ceil_div(v, a) * a


def im2col_plan(shape, form, taps):
    """conv2d_im2col_coopmat_plan (Conv2dGemm.cpp at 3ea94688a7): channel chunks when the gathered K4 exceeds the
    3-D image limit, then output-height row tiles of the im2col scratch (16 MiB budget). Returns the K of one
    chunk, the chunk count, oh_tile and the row counts of the tiles (the last one clipped)."""
    cin = shape["cin"]
    chunks, chunk_channels = 1, cin
    if taps > 0 and taps * align_up(cin, 4) // 4 > MAX_TEXTURE3D:
        g = 4
        if form["aligned"] and form["clamp_n"]:
            qk = form["k"] // math.gcd(form["k"], taps)
            g = math.lcm(4, qk)
        max_channels = (MAX_TEXTURE3D * 4 // taps) // g * g
        chunks = ceil_div(cin, max_channels) if max_channels else 0
        chunk_channels = align_up(ceil_div(cin, chunks), g) if max_channels else 0
    k_chunk = taps * align_up(chunk_channels, 4)
    h_out, w_out = shape["oh"], shape["ow"]
    oh_tile = h_out if k_chunk == 0 else IM2COL_SCRATCH_BUDGET // (w_out * k_chunk * FP16)
    oh_tile = min(max(oh_tile, 1), h_out)
    n_tiles = ceil_div(h_out, oh_tile)
    rows = [oh_tile] * (n_tiles - 1) + [h_out - oh_tile * (n_tiles - 1)]
    return {"k_chunk": k_chunk, "chunks": chunks, "oh_tile": oh_tile, "tile_rows": rows}


def geometry(shape, form):
    """Work of form `form` (static properties) on layer `shape`, summed over the multiply dispatches of its route:
    groups, K steps, padded FLOP, barriers, data units and dispatch count. `parts` lists each distinct multiply
    dispatch (pixels M of the dispatch, how many such dispatches, its groups) for the per-dispatch occupancy."""
    M, N, cin = shape["M"], shape["N"], shape["cin"]
    m, n, k, s = form["m"], form["n"], form["k"], form["k_slices"]
    route = form["route"]
    c4 = ceil_div(cin, 4)
    if route == "pw":
        taps = 1
    else:
        taps = (live_taps(shape["h"], shape["oh"], shape["kh"], shape["sh"], shape["ph"], shape["dh"])
                * live_taps(shape["w"], shape["ow"], shape["kw"], shape["sw"], shape["pw"], shape["dw"]))
    plan = None
    if route == "i2c":
        plan = im2col_plan(shape, form, taps)
        k_packed = plan["k_chunk"]                 # K of one chunk's multiply
        pix = {}
        for r in plan["tile_rows"]:
            pix[r * shape["ow"]] = pix.get(r * shape["ow"], 0) + plan["chunks"]
        mults = sorted(pix.items(), reverse=True)  # [(pixels of the dispatch, count)]
    else:
        k_packed = 4 * c4 * taps                   # K of the packed weights (dg: DG_K4_PACKED before rounding)
        mults = [(M, 1)]
    steps = ceil_div(k_packed, k)                  # K steps of one multiply dispatch
    q = ceil_div(steps, s)                         # K steps per slice (largest)
    # Slice j runs K steps [j q, min((j + 1) q, steps)) (conv2d_pw_coopmat_body.glslh, SPLIT_K): the last is clipped.
    slice_steps = [max(0, min(q, steps - j * q)) for j in range(s)]
    tn = ceil_div(N, n)
    a, b = form["mma_per_sg"]
    sgs = form["subgroups"]
    drain_barriers = 0 if form["sg_drain"] else 2 * form["drain_passes"]
    tot = dict.fromkeys(("G", "tiles_m", "padded", "a_texels", "b_texels", "stage_store", "loada", "loadb", "drain",
                         "barrier_total"), 0)
    parts = []
    for mp, cnt in mults:
        tm = ceil_div(mp, m)
        Gp = tm * tn * s
        parts.append({"pixels": mp, "count": cnt, "G": Gp, "padded_flop": 2.0 * tm * m * tn * n * steps * k,
                      "barriers": cnt * (tm * tn * sum(slice_steps) + Gp * drain_barriers)})
        tot["G"] += cnt * Gp
        tot["tiles_m"] += cnt * tm
        tot["padded"] += cnt * 2.0 * tm * m * tn * n * steps * k
        # Data units. Texels are 4 fp16 values (8 B); the sums over K steps run over every slice.
        tot["a_texels"] += cnt * tm * m * tn * steps * k / 4.0
        tot["b_texels"] += cnt * tm * tn * n * steps * k / 4.0
        tot["stage_store"] += cnt * tm * tn * steps * (m * k + k * n) * 2.0
        tot["loada"] += cnt * tm * tn * steps * sgs * a * (k // 16) * 512.0
        tot["loadb"] += cnt * tm * tn * steps * sgs * b * (k // 16) * 512.0
        tot["drain"] += cnt * Gp * m * n * form["acc_bytes"]
        # Work-group barriers: one per K step of the group's own slice, and the drain's.
        tot["barrier_total"] += cnt * (tm * tn * sum(slice_steps) + Gp * drain_barriers)
    real = 2.0 * M * N * cin * shape["kh"] * shape["kw"]
    out_texels = M * ceil_div(N, 4)                # stores bounded to m < M, n4 < N4
    store_texels = out_texels
    merge_texels = 0.0
    n_mult = sum(c for _, c in mults)
    merges = 1 if (s > 1 or (plan and plan["chunks"] > 1)) else 0
    if s > 1:
        # store_scratch writes only texels inside the output, one uvec2 (fp16) or two (fp32) per texel: in 8 B
        # units slices x M x N4 x acc_bytes / 2 (per chunk); the merge reads them all and writes the output.
        partial = s * out_texels * form["acc_bytes"] / 2.0 * (plan["chunks"] if plan else 1)
        store_texels = partial + out_texels
        merge_texels = partial
    if route == "i2c":
        store_texels += M * k_packed / 4.0 * plan["chunks"]   # the im2col producer writes the gathered matrix
    # Dispatches: per multiply its im2col gather (route i2c), then one merge for split-K or channel chunks.
    dispatches = n_mult * (2 if route == "i2c" else 1) + merges
    return {"M": M, "N": N, "K": cin * shape["kh"] * shape["kw"], "taps": taps, "k_packed": k_packed,
            "im2col_plan": plan, "parts": parts, "steps": steps, "steps_per_group": q, "slice_steps": slice_steps,
            "tiles_m": tot["tiles_m"], "tiles_n": tn, "G": tot["G"], "padded_flop": tot["padded"], "real_flop": real,
            "padding_ratio": tot["padded"] / real if real else float("nan"),
            "a_texels": tot["a_texels"], "b_texels": tot["b_texels"], "merge_texels": merge_texels,
            "stage_store_bytes": tot["stage_store"], "loada_bytes": tot["loada"] + tot["drain"],
            "loadb_bytes": tot["loadb"], "drain_bytes": tot["drain"],
            "stage_bytes": tot["stage_store"] + tot["drain"] + tot["loada"] + tot["drain"] + tot["loadb"],
            "store_texels": store_texels, "dispatches": dispatches, "barrier_total": tot["barrier_total"]}


class Model:
    def __init__(self, params, constants=None, p7_extrapolate=False):
        self.P = params
        self.constants = constants  # calibrated: {"fetch": ns/texel, "stage": ns/byte, "store": ns/texel}
        # P7 scope (review round 5, LOG R5-1): charged only on multiply dispatches whose resident groups equal the
        # probe's R; p7_extrapolate=True is the earlier formula (every residency), kept for the frozen hold-out and
        # spot-check plans and as the sensitivity diagnostic "strict, P7 extrapolated".
        self.p7_extrapolate = p7_extrapolate
        P = params
        self.p3 = P.p3_points()
        self.simds = P.p11("compute_units") * P.p11("simds_per_cu")
        self.t_start = P.v("P8.onewg.batch200")
        # P4 series (waves per SIMD -> rate relative to 8 waves per SIMD) of the 1-wave kernel, 32 invocations.
        # Only a diagnostic of this first model uses it; a parameter file made for the second model alone has no P4.
        if P.has("P4.k1w.l4096"):
            ref_groups = P.e["P4.k1w.l4096"]["resident_work_groups"]
            pts = {ref_groups: P.v("P4.k1w.l4096"), P.e["P4.k1w.l5120"]["resident_work_groups"]: P.v("P4.k1w.l5120")}
            for oid, x in P.obs.items():
                if oid.startswith("P4.k1w."):
                    pts[x["resident_work_groups"]] = P.o(oid)
            self.p4_curve = sorted((g * 1 / self.simds, f / pts[ref_groups]) for g, f in pts.items())
            self.p4_ref_w = ref_groups / self.simds

    # Residency.
    def capacity(self, form, vgprs, lds):
        key = (form["wg"], vgprs, lds)
        if key in self.p3:
            return self.p3[key][0], self.p3[key][1]
        P = self.P
        waves = ceil_div(form["wg"], P.p11("subgroup_size_coopmat"))
        by_vgpr = math.floor(P.p11("simds_per_cu") * min(P.p11("waves_per_simd_max"),
                                                         math.floor(P.p11("vgprs_per_simd_wave32") / vgprs)) / waves)
        by_lds = math.floor(P.p11("shared_per_cu") / lds) if lds else by_vgpr
        return P.p11("compute_units") * min(by_lds, by_vgpr), "P11 rule"

    def matrix_rate(self, form):
        """P2 at the form's operand reuse, TFLOP/s, linear between the measured reuse points, clamped."""
        pts = self.P.p2_points("fp32" if form["acc"] == "f32" else "fp16")
        r = form["reuse"]
        if r <= pts[0][0]:
            return pts[0][1]
        for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
            if r <= r1:
                return v0 + (v1 - v0) * (r - r0) / (r1 - r0)
        return pts[-1][1]

    def f_res(self, w):
        """Observation-based residency factor at w waves per SIMD (1 at w >= 8)."""
        c = self.p4_curve
        if w >= self.p4_ref_w:
            return 1.0
        if w <= c[0][0]:
            return c[0][1] * w / c[0][0]
        for (w0, f0), (w1, f1) in zip(c, c[1:]):
            if w <= w1:
                return f0 + (f1 - f0) * (w - w0) / (w1 - w0)
        return 1.0

    def barrier_ns(self, wg):
        if wg == 32:
            return 0.0, "P7.w32.compiler_elided (static fact)"
        if self.P.has(f"P7.w{wg}"):
            return self.P.v(f"P7.w{wg}"), f"P7.w{wg}"
        return None, f"P7.w{wg} unavailable"

    def obs_units(self, form):
        """Composite P6 observations used as approximate staging costs by the observation-based variant (ns per
        logical byte); not isolated: each slope also contains the payload generation or the consuming adds."""
        geo = "g32" if form["wg"] <= 64 else "g256"
        return {"store_lds": (self.P.o(f"P6.{geo}.store"), f"P6.{geo}.store"),
                "loada": (self.P.o(f"P6.{geo}.loada"), f"P6.{geo}.loada"),
                "loadb": (self.P.o(f"P6.{geo}.loadb"), f"P6.{geo}.loadb")}

    def predict(self, shape, form, aco, variant):
        assert variant in VARIANTS or variant == "strict_p4ext", variant
        """Terms (us) of form `form` with compile statistics `aco` (VGPRs, LDS) on `shape` in `variant`."""
        g = geometry(shape, form)
        if g["im2col_plan"] and g["im2col_plan"]["chunks"] != 1:
            # Review round 23: a chunked im2col plan depends on maxImageDimension3D, which is not a parameter.
            raise ValueError(f"unsupported: chunked im2col plan for {shape.get('label')} on {form.get('arm')}")
        cap, cap_src = self.capacity(form, aco["vgprs"], aco["lds"])
        R = self.matrix_rate(form) * 1e6  # FLOP per us
        G = g["G"]
        t = dict.fromkeys(TERMS, 0.0)
        missing, notes = [], []
        t["start"] = g["dispatches"] * self.t_start
        t["matrix"] = g["padded_flop"] / R
        occ = 0.0
        resident = []   # resident groups per multiply dispatch, min(G, O_cap), for the P7 residency note
        idle = 0
        for part in g["parts"]:
            # Occupancy per multiply dispatch: its own rounds of O_cap groups.
            Gp = part["G"]
            per_group = part["padded_flop"] / Gp / R  # device-wide time of one group's work at the full rate
            full, rest = divmod(Gp, cap)
            rounds = [(cap, full)] + ([(rest, 1)] if rest else [])
            resident.append(min(Gp, cap))
            idle += part["count"] * ((cap - rest) if rest else 0)
            if variant == "strict_p4ext":
                # Sensitivity diagnostic only (review round 1, R5): the P4 series extrapolated to every form.
                waves = form["subgroups"]
                occ += part["count"] * sum(n * gr * per_group / self.f_res(gr * waves / self.simds) for gr, n in rounds)
            else:
                occ += part["count"] * sum(n * cap * per_group for gr, n in rounds)  # every round costs a full round
        if variant == "strict_p4ext":
            notes.append("occupancy: P4 series (obs P4.k1w.*) extrapolated over waves per SIMD (diagnostic)")
        t["occupancy"] = occ - t["matrix"]
        if variant != "strict_p4ext":
            notes.append(f"occupancy: ceil(G/O_cap) full rounds per multiply dispatch; {idle} idle group slots in "
                         f"the last rounds (O_cap {cap}, {cap_src}), each charged one group's work at the P2 rate")
        bns, bsrc = self.barrier_ns(form["wg"])
        if bns is None:
            missing.append("barrier (" + bsrc + ")")
        elif bsrc not in self.P.e or self.p7_extrapolate:
            # 32 invocations (0 by the static fact), or the earlier formula: every dispatch at the probe's price.
            t["barrier"] = g["barrier_total"] * bns / 1000.0
            if bsrc in self.P.e:
                R0 = self.P.e[bsrc]["resident_work_groups"]
                off = sorted({r for r in resident if r != R0})
                if off:
                    notes.append(f"barrier: {bsrc} is device-wide at {R0:g} resident groups (its probe); applied "
                                 f"unchanged to dispatches with {', '.join(map(str, off))} resident groups "
                                 f"(extrapolation{', fewer than the probe' if min(off) < R0 else ''})")
        else:
            R0 = self.P.e[bsrc]["resident_work_groups"]
            inside = [part["barriers"] for part, r in zip(g["parts"], resident) if r == R0]
            t["barrier"] = sum(inside) * bns / 1000.0
            off = sorted({r for r in resident if r != R0})
            if off:
                missing.append(f"barrier ({bsrc} measured at {R0:g} resident groups only; "
                               f"{len(resident) - len(inside)} of {len(resident)} multiply dispatch kinds have "
                               f"{', '.join(map(str, off))})")
        if variant in ("strict", "strict_p4ext"):
            missing += ["fetch (P5 unavailable)", "stage (P6 unavailable)", "store (P9 unavailable)"]
        elif variant == "obs":
            u = self.obs_units(form)
            t["stage"] = ((g["stage_store_bytes"] + g["drain_bytes"]) * u["store_lds"][0]
                          + g["loada_bytes"] * u["loada"][0] + g["loadb_bytes"] * u["loadb"][0]) / 1000.0
            missing += ["fetch (blocked: the P5 handoff forbids its observations as a fetch cost)",
                        "store (blocked: the P9 handoff forbids its observations as a store cost)"]
            notes.append("stage not isolated: " + "; ".join(
                f"{oid} ({self.P.obs[oid]['observation']})" for oid in sorted({v[1] for v in u.values()})))
        elif variant == "cal":
            c = self.constants or {"fetch": 0.0, "stage": 0.0, "store": 0.0}
            t["fetch"] = (g["a_texels"] + g["b_texels"] + g["merge_texels"]) * c["fetch"] / 1000.0
            t["stage"] = g["stage_bytes"] * c["stage"] / 1000.0
            t["store"] = g["store_texels"] * c["store"] / 1000.0
        total = sum(t.values())
        return {"total": total, "terms": t, "geometry": g, "capacity": cap, "capacity_source": cap_src,
                "aco_source": aco.get("source", "given"),
                "rate_tflops": R / 1e6, "missing": missing, "notes": notes}

    def cal_units(self, shape, form):
        """Units the three calibrated constants multiply: fetch texels, staged bytes, stored texels."""
        g = geometry(shape, form)
        return (g["a_texels"] + g["b_texels"] + g["merge_texels"], g["stage_bytes"], g["store_texels"])
