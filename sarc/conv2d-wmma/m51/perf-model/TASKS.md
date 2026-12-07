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
- [x] 2.1 Phase records of the calibration pairs (timed runs, warm-up 20). Verify: ≥ 100 records pass the output check
  and the 1 % phase sum; split-K records excluded per the kit.
- [x] 2.2 Instrumentation cost: PROF against PLAIN per pair. Verify: distribution recorded; pairs outside the band
  flagged.
- [x] 2.3 Stock rates of the blind layers and a grid around them; per-dispatch start-up. Verify:
  `hw-params-m51.json` in the local record.
- [x] 2.4 Profiling session: hardware counters on PLAIN for every pair; thread traces on about 10 pairs. Verify: driver,
  clocks and profiler configuration restored and checked afterwards. (Done: counters on every runnable pair, 12 raw traces, board restored and checked; PM3: RGP capture on 12 pairs, canonical driver restored and checked. Closed 2026-12-06 (PM4d) as not possible on this host: the comparison of trace phase shares with the clock records needs a decoder for the thread-trace payload, and none exists here. A 20-minute search of the local tool trees found only the workspace's container parser, which reads the file header, the chunk list, the ASIC and trace descriptors and the chunk sizes but does not decode the trace data; the capture notes record that the driver tree has no trace decoder and that the profiler GUI is needed; no profiler viewer or command-line reader is installed. Nothing was installed.)

## PM3. Fit, blind test, verdict (one board session)
- [x] 3.1 Kit fit and extended fit (counter term, gather per plane size). Verify: residuals per family; laws above
  15 % error marked not established.
- [x] 3.2 Save both rankings for every blind layer before timing. Verify: file timestamps precede the timing session.
- [x] 3.3 Time stock and the candidates of every blind layer, one session per layer, five interleaved runs, validated
  runs only. Verify: `label,arm,measured_us` in the local record.
- [x] 3.4 Score both fits and the simple rules (`model/score.py`). Verify: `RESULTS.md` reports errors and regrets
  against the success bars, and the verdict (selector or shortlist).

## PM4 and later. Kernel speed (part A)
- [x] 4.1 Per stock shader, time the model's first three forms on the main layers; change rows only by the existing
  rule; model check last. Verify: per stock shader the median ratio to stock in `RESULTS.md`.

## MV. Performance model v2 (one board session; `SPEC-v2.md`)
- [x] MV0.1 Board: qualification (transfer check against the PM2 values), per-dispatch start-up by shrinking work, bandwidth floor. Verify: recorded as ratios in `RESULTS.md`.
- [x] MV0.2 New blind set (30 layers of 8 networks, seeded stratified draw), frozen before any v2 measurement. Verify: sha256 and time in the local record; tool committed.
- [x] MV0.3 Eligibility from the kernel's refusal rules. Verify: the unit test reproduces PM3's 117 refusals and admits every validated form.
- [x] MV0.4 Calibration v2 (about 100 pairs, short kernels, real-network shapes, every unpriced family >= 3 pairs), frozen before the first record. Verify: disjoint by label; admitted by `eligible_v2.py`.
- [x] MV1.1 Phase records of the calibration-v2 pairs. Verify: pass rate by the PM2 rule.
- [x] MV1.2 Uninstrumented timings (three rounds) of the calibration-v2 pairs. Verify: spread recorded.
- [x] MV1.3 Stock rates of the new blind layers (stock arms only, five rounds, validated). Verify: no coopmat arm of a blind layer timed before the ranking was frozen.
- [x] MV1.4 Unpinned-clock check on about 10 development layers. Verify: pins released and restored, state checked after.
- [x] MV2.1 `model_v2/`: shared phase laws, whole rounds, start-up, floor, time scale, gather, merge. Verify: unit tests; held-out error by leave-one-layer, network and family.
- [x] MV2.2 Confidence range and adaptive shortlist. Verify: coverage of the range on held-out predictions.
- [x] MV2.3 Term choice by leave-one-network-out and leave-one-family-out. Verify: `V2-CHOICE.md` (local) lists every combination tried.
- [x] MV2.4 Score on the development set. Verify: not the verdict.
- [x] MV2.5 Freeze v2 and the rankings of the new blind layers before any coopmat timing of them. Verify: file times precede the first screen.
- [x] MV3.1 Blind test: screen and five-round confirm per layer. Verify: `label,arm,measured_us` in the local record.
- [x] MV3.2 Score against the SPEC-v2 bars, v2 and the v1 kit; verdict. Verify: `RESULTS.md` section 16 (shortlist maker: four of the five bars met, first pick never slower than stock missed by one layer).

## PM4. Routing rows from model v2 (one board session; `SPEC-PM4.md`)
- [x] PM4.0 History clean-up (the two leaked literals out of the v2 history, backup ref kept local), the synthetic dispatch-law test, SPEC-PM4 committed unchanged. Verify: `git diff backup/m51-v2-pre-rewrite 6a617c375b` is empty (the test fix and the spec follow it).
- [x] PM4.1 Board qualification by v2's transfer protocol and the `_dg` fused-residual re-check. Verify: `RESULTS.md` section 17.
- [x] PM4.2 Layer set and v2 shortlists frozen before any coopmat timing (priority A: 61 timed layers; priority B frozen, not timed). Verify: sha256 and time in the local record.
- [x] PM4.3 Confirm sessions (stock arms, frozen shortlist, existing row arm, five interleaved validated rounds). Verify: `label,arm,measured_us` in the local record.
- [x] PM4.4 Row selection by the SPEC-PM4 rule, gate (bias and fused residual, full and reduced grid, 10 of 10). Verify: section 17 (25 new rows, 13 changed rows, 38 of 38 gated).
- [x] PM4.5 Table, routing check, whole-network prediction before the model check, model check of mv2, mv3, resnet50, resnet18. Verify: section 17 (38 rows, routing 38 of 38, every model faster beyond its band).
- [x] PM4.6 History clean-up before the push (H.1), board qualification, 29 layers of the three v2 networks not in the set frozen with v2 shortlists. Verify: `RESULTS.md` section 18.
- [x] PM4.7 Priority-B confirm sessions (79 PM4 priority-B layers, 74 valid, 5 invalid for an unpinned clock), row selection, gate, final table, routing check, whole-network predictions before the model check, model check of eight networks. Verify: section 18 (69 new rows, 1 changed row, 70 of 70 gated, routing 70 of 70, every model faster beyond its band).
- [x] PM4.8 Priority-B layers not reached, part done (PM4c: 80 of the 133 labels timed, 76 valid and 4 invalid; all 29 layers of efficientnet_b0, regnet_y_400mf and shufflenet_v2, all 16 Inception-v4 layers and 30 DenseNet-161 layers; 62 new rows, 62 of 62 gated, routing 62 of 62, model check of eleven networks: ten faster beyond their band, ShuffleNetV2 a tie, no row withdrawn). Verify: `RESULTS.md` section 19.
- [x] PM4.9 Closed by PM4E (RESULTS 21): the four heavy DeepLab-v3 28x28 1x1 layers, timed by the owner-approved
  split-session protocol (a session holds all stock arms plus at most 8 variant arms; five interleaved rotated rounds;
  the thermal early abort kept). A stock-only diagnostic session and 16 split sessions, all valid, no abort, so the
  halving rule was never needed. One new row (1024 to 512), two changed rows (512 to 2048, 1024 to 2048); 2048 to 512
  keeps its row on a tie. Gate 3 of 3 pairs 10 of 10; routing clean; model check DeepLab-v3 first, every network faster
  beyond its band. The section 19 abort cause stays UNVERIFIED; EDSR stays out.
- [x] PM4.10 PM4d: 53 DenseNet-161 layers through timing, row rule, gate, build, routing check and model check (RESULTS 20);
  output check made informative on three of the four degenerate networks; Inception-v4: rule F1 tripped, finding open
  for the owner (RESULTS 20.1). Verify: 52 of 52 gate pairs pass 10 of 10; all eleven models faster with the switch on.
