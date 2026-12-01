# Performance model of the conv2d cooperative-matrix kernels on Samsung M51 (Xclipse): Specification delta

## Purpose

Repeats on the M51 the per-layer performance model the desktop side built on the Radeon 780M
(`backends/vulkan/test/ops/benchmark_v2/operators/convolution/conv2d/perf_model/`, its `README.md`), and tests whether
the model can choose a kernel form on this device. Afterwards the model's shortlist is used to make the FP16 kernels
faster on the M51. Every requirement of `../SPEC.md` (fixed environment, timing protocol, publication) still applies.
Decisions were taken with the device owner on 2026-12-01.

The model predicts the GPU time of one convolution layer with one kernel form, from phase costs measured inside the
kernel with `VK_KHR_shader_clock`. It does not predict a whole network.

Reference results on the 780M (kit `README.md` §2):

| Test | 780M |
|---|---|
| Time error on layers not used in the fit, median | 18–28 % |
| Blind test, 30 unseen layers: first pick, total time over the fastest timed form | +61 % |
| Fastest of the first three picks | +3.4 % |
| Simple rules on the same layers (threshold chain, tile count, largest tile) | +12 %, +39 %, +42 % |

Known weaknesses of the 780M model that this campaign addresses with M51 tools:
- Work-group capacity came from a compiler-statistics rule or a residency probe. The M51 has both pipeline statistics
  (registers, shared memory) and the probe; both are taken, and the rule is checked against the probe.
- The store and setup laws mostly failed (3 of 12 each). The M51 hardware counters (memory-wait, barrier-wait,
  instruction counts per dispatch) are added as a second regressor.
- Instrumentation changed kernel time (median +4.8 %, range −8 % to +24 %). Thread traces of the uninstrumented kernel
  check the measured phase shares on a subset.
- The im2col gather was under-predicted 1.9–3.3× on three large layers. The gather law is fitted per plane size.
- The `_tu`, `_ti` and `_bt` forms were not covered. They are included.

## ADDED Requirements

### Requirement: Shader clock gates the campaign
Before any other work the device's `VK_KHR_shader_clock` support with both `shaderSubgroupClock` and
`shaderDeviceClock` SHALL be read on the session's canonical driver, and the device clock SHALL be checked to count
in `timestampPeriod`.

#### Scenario: Extension or a feature missing
- **WHEN** either feature is absent
- **THEN** the campaign stops and the absence is reported; no other step runs

### Requirement: Instrumented trees are copies
The phase, dump and residency patches SHALL be applied only to a copy of the source tree, never to a worktree, and SHALL
never be committed. The port of the patch tool to this branch is committed as a tool.

#### Scenario: Patched kernel still computes the layer
- **WHEN** a phase record is accepted
- **THEN** the output outside the record slots equals the unmodified kernel's output, and every subgroup's phases sum
  to its total within 1 %

### Requirement: Capacity per form by measurement
The resident work-group count of every modelled form SHALL be measured with the residency probe (five processes per
form). A rule from the pipeline statistics SHALL be fitted to the probe and its disagreements recorded; the probe value
is used where it exists.

### Requirement: Calibration and blind sets are disjoint and frozen
About 120 calibration pairs (form, layer) SHALL be chosen per the kit's design (one property changed at a time per
family). The blind set SHALL be 30 layers: 15 from MobileNetV2, MobileNetV3 and ResNet-50 and 15 from the stage-4
60-shape set, none in the calibration. Both sets are frozen before the first phase record.

### Requirement: Profiling sessions separate from timing sessions
Hardware counters and thread traces SHALL be taken only in profiling sessions. Every timing session SHALL start from
the canonical driver with pinned clocks and the vendor profiler configuration off, checked at its start and end.

### Requirement: Two fits, both reported
The kit's fit SHALL be run unchanged, and an extended fit with the counter-derived term. Both SHALL be scored on the
same blind test.

### Requirement: Blind test protocol
For each blind layer the model's ranking SHALL be saved before any timing of that layer. Stock and the candidates
SHALL be timed in one session per layer, validated runs only, five interleaved runs. Regret SHALL be reported for the
first pick and the fastest of the first three, next to the simple rules on the same layers.

### Requirement: Success bars, fixed before data
- The model is better than the 780M reference only if all hold: median time error on unseen layers ≤ 15 %; fastest of
  the first three picks ≤ +3.4 %; first pick < +61 %.
- The model may be proposed as a selector only if its first pick is ≤ +5 % and never slower than stock. Otherwise it
  is a shortlist maker, and the measured table stays the selector.

### Requirement: Kernel speed (part A) by the existing selection rule
After the model verdict, candidate rows SHALL come from the model's first three forms per layer, and a row is changed
only by the existing rule: fastest stock run over slowest new-kernel run ≥ 1.05, five interleaved runs, validated runs
only, model check last. The result is reported per stock shader as the median ratio to stock.

### Requirement: Publication of model results
Fitted parameter files, phase records, counters and traces of the M51 contain absolute cycles, times and rates and SHALL
stay in the local record. Committed and pushed: error and regret percentages, ratios, and the tools.

### Requirement: Staged by board session
The work SHALL run in stages of one board session (at most 8 hours) each: PM1 capability, builds, capacity, frozen
sets; PM2 phase records, stock rates, counters, traces; PM3 fit, blind test, verdict; PM4 and later kernel speed.
