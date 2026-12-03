# Phase timer and performance model of the cooperative-matrix conv2d kernels

Reference kit from the Radeon 780M (RADV, Mesa 26.1.1). It holds the tools that timed the phases of
`conv2d_pw_coopmat` inside the shader, the model fitted to those timings, and the 780M's fitted parameters. It is
written so that the same study can be repeated on another GPU (the Xclipse of the M51 first).

Nothing here is used by the runtime. Kernel selection in the branch is still the measured table
(`Conv2dCoopmatTable.h`). FP16 only.

## 1. What the model is

- **Level:** one convolution layer with one kernel form. It predicts the GPU time of that layer's dispatches, in
  microseconds. It does not predict a whole network's time.
- **Use:** rank the forms of a layer, then time the first three and keep the fastest. It is a shortlist maker, not a
  selector.
- **Inputs it needs per device:** phase timings of about 120 (form, layer) pairs, the number of work groups the GPU
  keeps resident per form, and stock timings of the layers to compare against.

Terms (a layer as a matrix product: M output pixels, N output channels, K = Cin x KH x KW):

| Name | Meaning |
|---|---|
| form | one shader variant of `conv2d_pw_coopmat.yaml`, named without the `conv2d_pw_coopmat_` prefix and `_half` suffix |
| family | the form without its `_sk<n>`, `_dg`, `_i2c`, `_sd` suffixes; laws are fitted per family |
| pattern | how the kernel reads its input: `pw` (1x1), `dg` (direct gather, k x k), `i2c` (im2col, k x k) |
| drain | `sd` (each subgroup stores its own results) or `plain` |
| G | work groups of one multiply dispatch: ceil(M / m) x ceil(N / n) x slices, for a tile of m x n |
| capacity | work groups of this form the GPU runs at the same time |
| q | K steps of a work group |

The formula (`model/model2.py`):

```
R        = min(G, capacity) / CUS
law(R)   = a + b R                         two numbers per law, fitted per family
C        = setup(R) + q x [fetch(R) + matrix(R) + store(R) + loop(R)] + drain(R)      cycles of one work group
T_mult   = kappa x G x C / min(G, capacity)                                          kappa: ns per cycle
T        = sum of T_mult + dispatches x start + merge (split-K) + gather (im2col)
```

- fetch has one law per pattern, drain one per drain type; the others one per family.
- fetch, matrix and store are those of the work group's slowest subgroup; the others wait for it at the barrier, so
  the barrier is not a separate term.
- A law whose fit error is above 15 % is not used; the value of the nearest calibration point is used instead.
- CUS is the device parameter `P11.cu_count_query` (compute units read from the driver's query) when `hw-params-<device>.json`
  carries it, else 12, the 780M's compute-unit count. It is only a scale of R; `model2.py` and `fit.py` read it from the same file.
- The stock route is not modelled. Its time comes from measured stock rates of similar layers (`model/stock.py`).

## 2. What it reached on the 780M

Calibration: 120 pairs on 44 layers, 12 families; 117 records validated; 62 of 87 laws within 15 %;
kappa 0.4122 ns per cycle.

| Test | Result |
|---|---|
| Time of one form on one layer, layers the model was not fitted on | median error 18 % to 28 %; 43 % to 54 % of the predictions within 20 % |
| Blind test, 30 unseen layers, first pick | 61 % slower in total than the fastest timed form; never slower than stock |
| Same test, fastest of the first two picks | 5.2 % slower |
| Same test, fastest of the first three picks | 3.4 % slower |
| Same test, simple rules (threshold chain, tile count, largest tile) | 12 %, 39 %, 42 % slower |
| Same test, stock everywhere | 3.26 times the fastest |

- Three large layers carry most of the first-pick loss: the model picked an im2col form whose measured time was 1.87
  to 3.28 times the prediction.
- In the blind test 879 admitted candidates were not timed, so "fastest" means fastest of the timed ones.
- The store and setup laws mostly fail (3 of 12 each). The phase is real but R does not describe it.
- Not covered: the `_tu`, `_ti`, `_bt` forms (added after the calibration), INT8, any other GPU.

## 3. Files

| Path | What |
|---|---|
| `instrument/prof_apply.py` | patches a copy of the source tree: `dump` (output dump), `profnr` / `prof` (phase clocks), `res` (residency probe) |
| `instrument/postval.patch` | lets a timed run copy out the output of its last timed invocation |
| `instrument/phase_cases.py` | benchmark cases of the calibration pairs |
| `instrument/phase_run.sh`, `res_run.sh` | the processes to run on the device |
| `instrument/phase_decode.py`, `res_decode.py` | read the clock records back out of the dumped output and check them |
| `design/calib_design.py` | how the 780M's calibration pairs were chosen |
| `design/calib-pairs-780m.json` | the 120 pairs |
| `model/fit.py` | phase records to laws (`phase-params-<device>.json`) |
| `model/model2.py` | the model |
| `model/predict.py` | ranking of one layer |
| `model/score.py` | score of a blind test from a file of measured times |
| `model/test_model2.py` | unit tests on hand-computed cases |
| `model/model.py` | geometry of a form on a layer, the residency rule, and the first model (kept; it chose worse than the simple rules) |
| `model/static_props.py`, `aco_classes.py` | form properties from the yaml; compile statistics from RADV dumps |
| `model/stock.py`, `eligible.py`, `cases.py`, `params.py`, `props.py`, `data.py` | stock predictor, static eligibility, case builder, readers, paths |
| `params/phase-params-780m.json` | the fitted laws, kappa, merge and gather costs |
| `params/hw-params-780m.json` | stock rates per layer (P10), dispatch start-up (P8), residency points and rule (P3, P11) |
| `params/form-props-780m.json` | properties and compile statistics of the 77 forms |

Names in code comments: CM is the first model's study, HW the study that measured the device parameters (ids P1 to
P11), R2 the second 780M tuning round, MR the study that fitted this model; D1 to D8 are design decisions of those
studies.

Per-run measurement records are not in the repository. The tools read and write them under `PERF_MODEL_WORK`
(default `perf_model/work/`). `PERF_MODEL_DEVICE` (default `780m`) picks the parameter files.

## 4. Check the kit

No GPU needed. Python 3; `numpy` and `pyyaml` only for the decoders.

```
cd backends/vulkan/test/ops/benchmark_v2/operators/convolution/conv2d/perf_model/model
python3 test_model2.py                                   # FAILS 0
python3 predict.py "3x3 s1x1 p1x1 d1x1 256-256 28x28"    # first line: amd_t64x128_f32_alc_af_sd_dg 120.84
```

Before the commit these were checked against the 780M records, which are not published:

- `predict.py` reproduces all 4,966 saved predictions (to 0.0001 us).
- `fit.py` on the saved calibration records reproduces `phase-params-780m.json` exactly, both from RADV compile
  captures and from measured capacities (`capacity-by-form.json`).
- `phase_decode.py` reproduces four saved decodes; `phase_cases.py` reproduces the saved cases.
- `prof_apply.py` (all four modes) and `postval.patch` apply to the files of `98ac48bb03`. Phase records were taken
  only at `3ea94688a7`; at `98ac48bb03` the patched tree was not built or run.

## 5. Repeating it on another GPU

Work in a copy of the source tree. Never commit the patches. One measuring process on the GPU at a time.

**Step 0. Can the device do it?**

- `VK_KHR_shader_clock` with both features (`shaderSubgroupClock`, `shaderDeviceClock`). Without it this method does
  not apply; stop and say so.
- `VkPhysicalDeviceLimits::timestampPeriod`: set `PERF_MODEL_TICK_NS` to it. Check that `clockRealtime2x32EXT`
  counts in that period (on the 780M it does: 99.8 MHz against 10.019 ns).
- The patch writes the records into output texels of the layer. A work group is decoded only where its N tile has at
  least 20 channels and the output has enough pixels for one row per subgroup.

**Step 1. Forms.** List the forms the device can run (its rows and candidates in `conv2d_pw_coopmat.yaml`).
`static_props.derived()` gives each form's properties. Write `params/form-props-<device>.json` as
`{"props": {form: {...derived, "arm": form, "aco": null}}}`.

**Step 2. Capacity per form.** Build with `prof_apply.py TREE res`. Run `res_run.sh` on a layer with many more work
groups than the GPU can hold, five processes per form; `res_decode.py` prints the peak of resident work groups.
Its cases are the `<tag>-arm.json` files of `phase_cases.py`, copied to `WORK/residency/<name>/cases/`.
Write `WORK/capacity-by-form.json` as `{form: groups}`.
On RADV the 780M used a rule on the form's VGPRs and shared memory instead (`model.Model.capacity`); a driver
without such statistics needs the measured value.

**Step 3. Calibration pairs.** Per family a small grid around one base layer, one property changed at a time: K x4,
N x2, small output (fewer groups than the capacity), large output, a partly filled N tile, the k x k patterns, the
`_sd` twin, split-K on a deep-K layer (`design/calib_design.py`; edit its `FAM` and `SPLIT` tables). Keep every
layer you will later test on out of the calibration (`WORK/calib/exclude-labels.txt`).

**Step 4. Phase records.** Three builds of `etvk_ops_bench`:

```
DUMP_BIN    prof_apply.py TREE dump
PROF_BIN    patch -p1 < postval.patch, then prof_apply.py TREE profnr
PLAIN_BIN   unmodified
```

```
python3 instrument/phase_cases.py WORK/calib/pairs.json calib
WORK=... DUMP_BIN=... PROF_BIN=... PLAIN_BIN=... instrument/phase_run.sh calib c000 c001 ...
python3 instrument/phase_decode.py calib
```

- Use `profnr`, not `prof`. `prof` also records single K steps in shared memory, which changed how many work groups
  fit on the 780M.
- A record passes when the output outside the record slots equals the unmodified kernel's and every subgroup's
  phases sum to its total within 1 %.
- Split-K records cannot be checked (the patch disables the merge) and are left out; their plain timings still
  give the merge cost.
- The phase record must come from a timed run (warm-up 20). Records from validation-only runs were taken at a
  lower clock on the 780M.

**Step 5. Device parameters.** `params/hw-params-<device>.json`, `{"entries": [...]}` with:

| id | value |
|---|---|
| `P8.onewg.batch200` | GPU time per dispatch of a near-empty dispatch, us |
| `P11.compute_units`, `P11.simds_per_cu` | any positive numbers if unknown (only the first model uses them) |
| `P10.<set>.<label with _ for spaces>` | stock rate of that layer, GFLOP/s = 2 M N K / route time; plus `"kernel": "1x1"` or `"kxk"` and `"shader_family"` |

Measure stock on the layers you will test and on a grid around them. The 780M file has 281.

**Step 6. Fit.** `PERF_MODEL_DEVICE=<device> PERF_MODEL_WORK=... python3 model/fit.py`, then copy
`WORK/phase-params-<device>.json` to `params/`. Read its residuals: a family whose matrix or fetch law is not
established should not be trusted.

**Step 7. Blind test.** Choose 30 layers the calibration never saw. Save `predict.py`'s ranking for each before
timing. Time stock and the candidates, every arm of a layer in one session, validated runs only. Write
`label,arm,measured_us` and run `score.py`.

**Step 8. Decide.** On the 780M the answer was: keep the measured table, use the model to name three forms to time.
Compare against the simple rules on the same layers before claiming more.

## 6. Cautions from the 780M

- The compiler can remove work whose result is unused. Check the instrumented kernel still does the multiply (output
  check in `phase_decode.py`).
- Instrumentation cost: the instrumented kernel ran a median 4.8 % slower (range -8 % to +24 %).
- A form that wins alone can lose inside a network. The model does not see that; the model check stays the last gate.
- Timings from before and after a driver or kernel update were only mixed after a drift check (one roof, one
  residency point, three layers, all within 3 %).
