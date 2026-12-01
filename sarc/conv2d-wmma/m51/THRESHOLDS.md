# M51 conv2d-pw-coopmat: thresholds fixed before data

Fixed 2026-11-19 with the device owner, before any M51 measurement. All values are relative.

| Decision | Rule |
|---|---|
| A/A acceptance | geometric mean of the A/A ratios within 1% of 1, and every cell within ±2% |
| Noise band | the larger of 2% and the cell's A/A spread |
| Shape win | the best passing variant is faster than `pw_tiled_4x8` by more than the noise band |
| Campaign success | geometric mean over the timed shape set ≥ 1.15× (`pw_tiled_4x8` time / best variant time) |
| Candidate adoption | passes the correctness gate, and every cell it changes gains beyond the noise band |
| Stop rule | two consecutive gated candidates each gain < 2% geometric mean |
| Correctness gate | 10 of 10 repetitions pass (full grid and reduced grid) |
| Runs per cell | median of 5 valid runs, arms interleaved |
| Shared memory | ≤ 64 KiB per workgroup, never exceeded |

## k×k convolution through im2col (TASKS 9)

Fixed 2026-11-19 with the device owner, before any M51 k×k measurement. They are the 1×1 rules above applied to k×k.

| Decision | Rule |
|---|---|
| Baseline | today's automatic route for the convolution, whole convolution timed (gather included) |
| A/A, noise band, runs per cell, correctness gate, shared memory, stop rule, candidate adoption | as for 1×1 above |
| Shape win | the best passing variant is faster than the baseline by more than the noise band |
| k×k success | geometric mean over the timed k×k shape set ≥ 1.15× (baseline time / best variant time) |
| End to end (TASKS 10) | not fixed; set with the device owner before the first measured model run |

## Stage 3: kernel efficiency (TASKS 11)

Fixed on 2026-11-20, before any stage-3 measurement. All values are relative.

| Decision | Rule |
|---|---|
| Kernel-level goal | on every shape of the 1×1 (31) and k×k (14) timed sets, the best gated coopmat route is faster than the best stock route (min of `auto`, `pw_tiled_4x8`, `direct`, `im2col`) beyond the noise band |
| Efficiency metric | useful FLOP/s (2·M·N·K / route time) as a % of the shape's roofline bound, min(fp16 WMMA peak, ideal AI × DRAM roof), from `m51-LOCAL-ONLY/ROOFLINE.md` |
| Candidate adoption | as for 1×1 above, and the candidate's argus capture moves the metric it targets (for example LDS ops per WMMA, LDS Busy) in the predicted direction |
| A/A, noise band, runs per cell, correctness gate, shared memory | as for 1×1 above |
| Stop rule | per candidate family: two consecutive gated candidates each gain < 2% geometric mean on the shapes they target |

## Stage 4: merged tree, 780M-form port, table landing (TASKS 12)

The contract was fixed by the stage-4 TASK before any stage-4 measurement; this section restates it and was
written up afterwards. All values are relative.

| Decision | Rule |
|---|---|
| Merged-tree gate | 10 of 10 repetitions on every timed arm; the re-baseline must reproduce s119's per-family geomeans against best stock within the noise band |
| Session validity | 10 min of full-board idle before the session, GPU temperature recorded; A/A open, 5 rounds with the arm order rotated, A/A close; both A/A geomeans within 1% of 1; cells outside ±2% have their band widened to their measured spread and are listed; one re-run of a failing session |
| Adoption | per shape, beyond the noise band against the stage-3 after state; fp32 accumulation only; an argus before/after whose targeted metric moved in the predicted direction |
| Table rows | every model with the switch on is no slower than with the switch off beyond its noise band; a row that slows a model is withdrawn |
| Row evidence (a stage-4 addition, stricter than the TASK contract) | every landed (shape, variant) pair has a 10/10 correctness gate on the timing binary, both grids, bias and fused-residual epilogues |
| A/A, noise band, runs per cell, correctness gate, shared memory | as stage 3 |
| Stop rule | as stage 3, per family |
