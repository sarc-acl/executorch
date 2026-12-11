# Performance model v2 (cooperative-matrix conv2d, M51)

Beside the kit's model (`../model/`, unchanged). Campaign: `sarc/conv2d-wmma/m51/perf-model/SPEC-v2.md`. The tools need the local record
(phase records, plain timings, device parameter files): fitted M51 parameters, rankings and timings are never committed.

## What v2 changes against the kit's model

| Kit (v1) | v2 |
|---|---|
| laws per family, `a + b R`, 13 families priced | one law per phase, a function of form properties (tile, K step, subgroups, shared bytes, load flags) and of `R`, `q`; all 38 families priced; a per-family correction only if cross-validation supports it (`fam`) |
| `G / conc` rounds | `X = G/conc + theta (ceil(G/conc) - G/conc)`, `theta` fitted (0 fractional, 1 whole rounds) |
| start-up term = the one-work-group stock time (an upper bound, added to cycles that already hold the group's setup and drain) | start-up fitted on the route interval; the start-up series (shrinking work) and the model's own fixed group cost give an independent measurement of it |
| time scale from the instrumented cycles | scale fitted on uninstrumented route times |
| gather per texel, constant | gather per texel, piecewise linear in log2 of the output pixels |
| eligibility from static rules | `eligible_v2.py`, from the kernel's own refusal rules (the `_al` forms refuse layers whose channels are not tile multiples; the im2col route refuses every `_al` form) |
| no range | cross-validated spread by (predicted-time bin, form class); the adaptive shortlist is the smallest set that the first pick's upper bound cannot clear |

`T = sum over multiply dispatches [ start + scale x X x C(R, q) ] + merge + gather`, `C = setup + drain + q (fetch + matrix + store + loop)`,
every phase `exp(w . phi + delta[family])`. See `model_v2.py`.

## Files

| File | What |
|---|---|
| `eligible_v2.py`, `test_eligible_v2.py` | refusal rules of the pw and im2col routes; the test reproduces every refusal and admission of the screened blind set |
| `blind_design_v2.py` | extraction of the conv layers of the blind-set networks, filters, stratified random draw with a recorded seed |
| `calib_design_v2.py` | calibration design: quota per family, short kernels by the lower third of v1's blind times, real-network shapes first |
| `device_cases_v2.py` | benchmark cases of the start-up and bandwidth-floor series, stock series, plain rounds, unpinned-clock check |
| `records_v2.py`, `features_v2.py` | records of a pair set, form and layer features |
| `model_v2.py`, `fit_v2.py` | the model; fit and leave-one-layer / network / family cross-validation, stepwise term choice (`fit_v2.py choose`, `cv`, `fit`) |
| `rank_v2.py`, `make_rankings_v2.py` | ranking with ranges, adaptive shortlist, v1 kit ranking for comparison |
| `score_v2.py`, `dev_score_v2.py` | the SPEC-v2 metrics; scoring on the development set |
| `test_model_v2.py` | unit tests (hand-computed cases and synthetic law recovery) |

Run from a copy of the kit whose `params/` links to the local record (`PERF_MODEL_DEVICE=m51`, `PERF_MODEL_WORK`, `V1WORK`).

## Reproducing the frozen fit

`fit_v2.Data` also reads re-timed plain rounds of the v1 pairs (`dev-out/plain-v1`) when they exist; the frozen fit was made before they did. Set
`PERF_MODEL_SKIP_ROUNDS=plain-v1` to reproduce it (without it the development-side figures move by a few tenths of a point). The frozen fit also took the
start-up and floor series targets, which the cross-validation treats as evaluation-only (RESULTS section 16, "A deviation found while reproducing the frozen fit").

## Radeon 780M port (`PERF_MODEL_DEVICE=780m`)

Parameter files are local (`PERF_MODEL_PARAMS=<record>/params`: `form-props-780m.json`, `capacity-by-form.json`, `hw-params-780m.json`,
`phase-params-780m-v2.json`); the kit's own `params/*-780m.json` stay the v1 (MR) model and are read without `PERF_MODEL_PARAMS`.

- Forms: the AMD fp32-accumulation forms of `conv2d_pw_coopmat.yaml` that a route can request: pw, im2col (`_i2c`) and, new here,
  direct gather (`_dg` with `_tu`, `_ti`, `_bt`), 143 forms in 37 families; `props_v2.py` builds their properties from the yaml, the
  RADV compile statistics and the residency probe. Not modelled: fp16 accumulation (SPEC-v2), `_ck` (only substituted by the im2col
  route), `_epi0` (refused with a bias), diagnostics and controls.
- `eligible_v2.py`: the direct route's refusal rules and per-axis work-group limits (the 780M's x limit is 2^32 - 1).
- `features_v2.py`: flags `dg`, `tu`, `ti` in the fetch, store and setup laws.
- `records_v2.py`: a record is accepted when its phases sum to the kernel cycles within 0.1 % and, when every group is decoded, its
  peak of resident groups equals min(G, probe capacity).
- `fit_v2.py`: `PERF_MODEL_SETS=cal2 PERF_MODEL_DEV=0` (no record of another commit or host in the fit); `zcv` chooses the range
  parameter z by cross-validation; the floor file is `params/floor-<device>.json`.
- `make_rankings_v2.py --v2 | --kit`: the two rankings in separate processes (the kit reads its own parameter files); stock `auto` is
  priced by its measured time in both.
- `score_v2.py`: `ref="confirmed"` (a layer's reference is its fastest confirmed arm) and results by the reference arm's class.
- `../model/cases.py`: `_dg_tu`, `_dg_ti` forms are routed to `direct_coopmat` (the suffix test sent them to `pw_coopmat`).
- `device_cases_v2.py`: start-up and floor series on AMD forms.
