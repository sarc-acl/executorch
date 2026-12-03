# PM4 on the M51: routing rows from model v2's shortlist (specification delta)

Extends `SPEC.md` and `SPEC-v2.md`. Decisions were taken with the device owner on 2026-12-02: the owner accepted the
coordinator's defaults without a grill round, and every default is listed below so it can be vetoed.

## Purpose
Model v2 (RESULTS §16) is a shortlist maker: on unseen layers its adaptive shortlist (median 3 forms) holds a form
within 5 % of the fastest on 28 of 30 layers. PM4 uses that shortlist to do what the model is for: choose the
cooperative-matrix variant for real network layers, land the winners as routing rows by the existing rule, and
measure the whole-network effect.

## Requirements

### Requirement: Layer set
- Priority A: every distinct FP16 1×1 and k×k convolution configuration of MobileNetV2, MobileNetV3, ResNet-50 and
  ResNet-18 that a coopmat route accepts (no groups, no dilation unless the route accepts it).
- Priority B, if time allows: the same for the eight v2 blind networks, in descending order of predicted saving
  (stock time minus v2's first-pick time).
- A configuration that already has an M51 row keeps it. Its row variant is timed as an extra arm.

### Requirement: Frozen shortlist
- v2 is used as frozen in RESULTS §16. It is not refitted.
- Its adaptive shortlist (z 0.75), plus its first three forms, is written for every layer of the set, with sha256 and
  time, before any coopmat arm of that layer is timed.

### Requirement: Table-reachable arms only
- A row can only route what the runtime's table path dispatches. Stage 4 found that the k×k table path runs im2col
  without the fast gather, while the timed `_i2c` arms used it (RESULTS §12).
- Before timing any k×k layer, the run establishes which k×k arm the table path reproduces, from the code plus the
  dispatched shader names. Only that arm can become a k×k row.
- If no timed k×k arm is table-reachable, k×k wins are reported at kernel level only, and no k×k row lands.

### Requirement: Row rule (unchanged)
- A row lands when the arm's slowest run beats every stock run of its session: switch-off `auto` and the explicit
  stock routes, five interleaved validated rounds.
- A configuration with an existing row changes its row only if the new arm's slowest run also beats every run of
  the row arm.
- **Tie rule** (new, for every PM4 bar): a ratio within the session's own A/A spread, with a floor of 2 %, counts
  as a tie. A tie never lands a row, and a tie never counts as "slower than stock".

### Requirement: Correctness before landing
- Every new row arm passes the stage-4 gate on its own configuration: bias and fused residual, full and reduced
  grids, 10 of 10 repetitions.
- No `_dg` row lands; the table carries no epilogue key.
- The PM1 `_dg` fused-residual failure is re-checked once on the canonical driver, and the result is recorded only.

### Requirement: Model check (last gate)
- On the binary with the new rows, run `ETVK_CONV2D_COOPMAT=1` against `0` by the RESULTS §12.8 protocol, on
  MobileNetV2, MobileNetV3 and ResNet-50, plus ResNet-18 if its program exists in the local record.
- Report GPU time and execute-call ratios. Verify routing by the dispatched shader names. Compare the outputs as in
  §12.8.
- A model slower beyond its band withdraws the rows it uses.

### Requirement: Whole-network prediction check
Before the model check, predict each model's switch-on/switch-off GPU-time ratio in two ways:
1. from the measured per-layer ratios of the landed rows, weighted by that model's per-layer times in the local
   ETDump record;
2. from v2's predicted first-pick times in place of the measured row times.

Report both against the measured ratio. This is the first check of whole-network prediction.

### Requirement: Board, session and publication
- One board and one session of at most 8 hours. No cross-board test.
- Order of cuts when short of time: priority B layers first, then ResNet-18, then the ResNet-50 model check. The model
  check of MobileNetV2 and MobileNetV3 is never cut while rows are landed. Without it, no row is committed.
- The publication rules of `SPEC.md` apply unchanged. Rows carry shapes, variants and ratios only.

## Bars (fixed before data)
- Every landed row passes the gate and the row rule.
- No model in the model check is slower beyond its band.
- Reported, not pass/fail: rows landed per model; per-layer ratio to the best stock run (median, geometric mean); the
  share of layers where v2's first pick was the landed arm; the error of both whole-network predictions.
