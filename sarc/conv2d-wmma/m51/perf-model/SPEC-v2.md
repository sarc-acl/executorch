# Performance model v2 on the M51: specification delta

Extends `SPEC.md`. Every requirement there still applies unless this file changes it. Decisions were taken with the
device owner on 2026-12-02. Part A (kernel speed, PM4) is postponed until v2 is scored.

## Purpose
Model v1 (RESULTS §15) is a shortlist maker. Its gaps, in order of visible loss:
- it prices only the 13 calibrated families, 35.5 % of the eligible forms;
- it admits `_al` forms that the kernel refuses;
- it over-predicts short kernels, with about 50 % error;
- its extended terms improved cross-validation on the calibration layers but made no difference on unseen layers.

v2 aims to be **general**: to predict any M51 FP16 conv layer the coopmat kernels can run, without being tuned to one
test set.

## Requirements

### Requirement: New blind set
- About 30 layers, drawn from networks not used in v1: inception_v3, inception_v4, deeplab_v3, edsr, yolo12,
  densenet161, efficientnet_b0, regnet_y_400mf, shufflenet_v2.
- Drawn at random, stratified into short, medium and long by stock time.
- 1×1 and k×k (im2col) layers only, FP16.
- No label shared with v1's calibration set or blind set.
- Frozen (sha256 and time) before any v2 measurement.

The v1 blind layers become the **development set**: allowed for tuning, never for the verdict.

### Requirement: Coverage
- v2 SHALL price every coopmat form that the stage-4 table can route: split-K, im2col, and the `_tu`, `_ti`, `_bt` and
  `_sd` forms. Only fp32 accumulation, and shared memory ≤ 64 KiB.
- Eligibility SHALL follow the kernel's own refusal rules, with a unit test against v1's 117 refusals.

### Requirement: Calibration v2
About 100 new pairs, disjoint from both blind sets:
- at least a third with short kernels;
- at least half with shapes taken from real networks other than those of the new blind set;
- every family that v1 left unpriced covered by at least a few pairs.

The set is frozen before its first record.

### Requirement: Model structure
- Phase laws are functions of form properties (tile M×N, K step, shared bytes, subgroups, load pattern), shared across
  families, with a per-family correction only where the data needs it.
- Whole work-group rounds.
- A measured dispatch start-up.
- A memory-bandwidth floor.
- The time scale fitted on uninstrumented timings.
- The im2col gather per plane size.
- A confidence range per prediction, which gives an adaptive shortlist.
- Terms are chosen by leave-one-network-out and leave-one-family-out cross-validation on the calibration and
  development sets only.
- v2 and its rankings are frozen before blind timing.
- v2 lives in `perf_model/model_v2/`. Kit v1 is unchanged. No M51 number is committed.

### Requirement: Success bars (fixed before data, new blind set)
- Median time error of a (form, layer) prediction ≤ 15 %.
- First pick within 5 % of the layer's fastest on ≥ 70 % of layers.
- Fastest of the first three within 5 % on ≥ 85 % of layers.
- First pick never slower than stock.
- Unpinned clocks: the first pick is unchanged on ≥ 80 % of about 10 layers.

All met: v2 may be proposed as a selector. Otherwise it is a shortlist maker.

Pick quality is primary and time error secondary; both are reported, per layer (median, geometric mean), in total, and
by time bin.

### Requirement: Board and session
- Measurements run on one board (owner: the boards are identical; no cross-board test).
- One board session of at most 8 hours, in this order:
  1. MV1: measurements;
  2. MV2: fit, on the host, while the board takes the blind set's stock timings and runs the unpinned-clock check;
  3. MV3: blind test.
- Whatever does not fit goes into a resume file for the next reservation.
- The publication rules of `SPEC.md` apply unchanged.
