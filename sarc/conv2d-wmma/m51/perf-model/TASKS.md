# M51 conv2d coopmat performance model: tasks

Each task lists how it is verified. Raw data stays in the local record; committed files carry percentages and ratios
only (`SPEC.md`, "Publication of model results"). Kit paths are relative to
`backends/vulkan/test/ops/benchmark_v2/operators/convolution/conv2d/perf_model/`.

## PM1. Capability, builds, capacity, frozen sets (one board session)
- [x] 1.1 Step 0 on the canonical driver: extension and both features; `timestampPeriod`. Verify: recorded in
  `RESULTS.md` as yes/no only; stop rule evaluated.
- [x] 1.2 Port `instrument/prof_apply.py` (`profnr`, `prof`) to this branch's `conv2d_pw_coopmat_body.glslh`; `dump`,
  `res` and `postval.patch` already apply. Verify: all four modes apply to a fresh copy; the port is a committed tool;
  the patched copy is not.
- [x] 1.3 Four Android builds of `etvk_ops_bench` from copies: DUMP, PROF (`postval.patch` + `profnr`), PLAIN, and an
  inspection build. Verify: checksums in the local record; PLAIN matches the unpatched build's dispatch outputs.
- [x] 1.4 Clock check: `clockRealtime2x32EXT` counts in `timestampPeriod` (one known-length dispatch, device clock
  against the GPU timestamp). Verify: ratio within 1 % in the local record.
- [x] 1.5 Forms: the M51 rows and candidates in `conv2d_pw_coopmat.yaml`; `params/form-props-m51.json` from
  `static_props.derived()` plus pipeline statistics. Verify: every form compiles and passes the correctness gate.
- [x] 1.6 Residency probe of every form (five processes); `capacity-by-form.json`; statistics rule fitted to it.
  Verify: per-form spread of the five processes recorded; rule disagreements listed.
- [x] 1.7 Calibration pairs (~120, `design/calib_design.py` edited for the M51 families) and the 30-layer blind set.
  Verify: disjoint by label; both frozen in the local record before PM2.

## PM2. Phase records, device parameters, counters, traces (one board session)
- [ ] 2.1 Phase records of the calibration pairs (timed runs, warm-up 20). Verify: ≥ 100 records pass the output check
  and the 1 % phase sum; split-K records excluded per the kit.
- [ ] 2.2 Instrumentation cost: PROF against PLAIN per pair. Verify: distribution recorded; pairs outside the band
  flagged.
- [ ] 2.3 Stock rates of the blind layers and a grid around them; per-dispatch start-up. Verify:
  `hw-params-m51.json` in the local record.
- [ ] 2.4 Profiling session: hardware counters on PLAIN for every pair; thread traces on about 10 pairs. Verify: driver,
  clocks and profiler configuration restored and checked afterwards.

## PM3. Fit, blind test, verdict (one board session)
- [ ] 3.1 Kit fit and extended fit (counter term, gather per plane size). Verify: residuals per family; laws above
  15 % error marked not established.
- [ ] 3.2 Save both rankings for every blind layer before timing. Verify: file timestamps precede the timing session.
- [ ] 3.3 Time stock and the candidates of every blind layer, one session per layer, five interleaved runs, validated
  runs only. Verify: `label,arm,measured_us` in the local record.
- [ ] 3.4 Score both fits and the simple rules (`model/score.py`). Verify: `RESULTS.md` reports errors and regrets
  against the success bars, and the verdict (selector or shortlist).

## PM4 and later. Kernel speed (part A)
- [ ] 4.1 Per stock shader, time the model's first three forms on the main layers; change rows only by the existing
  rule; model check last. Verify: per stock shader the median ratio to stock in `RESULTS.md`.
