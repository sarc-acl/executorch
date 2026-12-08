# W2 re-gate record: the M51 fp16 conv2d coopmat rows against the post-W1 stock baseline

Stage W2 of SPEC-W2-REGATE.md (this file travels with that spec). W1 merged upstream/main
into the topic branch, which changed the stock baseline the routing table was originally
gated against; this run set out to re-gate the M51 rows of `Conv2dCoopmatTable.h`
(vendor/device 0x144d/0x05600200, precision fp16) on the qualified board against the
post-W1 stock route; 198 of the 236 rows were measured
before the owner cut (below). Rows of the other devices in the table are not part of
this re-gate.

## Setup facts

- Tree the board ran: `49ff724e10`, the W1 tip (the build and the pushed binary predate
  everything after it). The branch tip moved once during the run, to `de9863fa14` -- an
  owner doc-only commit touching two files under `sarc/conv2d-wmma/`, zero code diff, so
  the code the board ran is exactly the W1 tip's. Three-dot surface vs `upstream/main`:
  169 files -- 145 under `backends/vulkan/` and 24 under `sarc/conv2d-wmma/`, nothing
  else (re-verified for this record; identical to the W1 merge record's surface).
- No routing-table edit during the measurement run: the table file was untouched while rows
  were being timed; a failing row is recorded below. **Owner decision 2026-12-08: that row is
  reverted** — removed from `Conv2dCoopmatTable.h` in the same commit series as this note
  (the shape falls back to stock routing); no measured row other than it changed.
- Board sessions: 21 of the planned 39 ran, each qualifying the session start
  (canonical driver, clock pins held, no PAL cfg, no Vulkan debug-layer property) and each
  run gated by `--validation_mode=all --time_validated_only` before its time counts.
- Protocol per configuration: three arms in one session -- `auto`, `A'` (the auto replicate)
  and the row's own coopmat variant -- 5 interleaved rounds with rotated arm order, warmups
  before timing, per-round processes. Gate rule (the generator's own): stock_best is the
  fastest run of the auto/A' pair, the arm's worst is its slowest run, and the row qualifies
  only if it passed validation in every run and stock_best / worst >= 1.05. Session
  acceptance: A/A' geomean within 1% of 1 (cells outside +/-2% are listed as deviations,
  not invalidating). Verdicts come from the generator's nominate step over the emitted
  sessions, cross-checked against the driver's per-configuration summaries; the A/A band
  is enforced by the analyzer, not the tool.
- Cool-down pauses between heavy sessions: 0.

## Outcome

- **Still qualifies: 197 of the 198 measured rows** (236 total; re-gate ratio 1.08x to 22.77x).
- **Fails: 1 row** (below the 1.05 gate or a validation miss; revert list below).
- **Not re-run: 38 rows** (owner cut; reasons below).
- Tool/driver verdict disagreements: 0.

**Cut short by owner decision at 16:58 (board handed to the meta-models-study stage):** the
sweep stopped after the in-flight session completed validly on its own; the remaining
sessions were never started and their rows are listed as not re-run with that reason.

Every row below is behind one or more of the eleven attribution networks of the
parked-state record (mv2, mv3, effnet, ic3, rn18, rn50, ic4, densenet, dl3, regnet,
shufflenet). Rows were ordered light to heavy, so the not-re-run rows are the heaviest
geometries; networks with at least one measured row: densenet, dl3, effnet, ic3, ic4, mv2, mv3, regnet, rn18, rn50, shufflenet.

## Per-row outcomes

| # | configuration | table variant | session | re-gate | at adoption | outcome |
|---|---|---|---|---|---|---|
| 0 | 1x1 s1x1 p0x0 d1x1 96-40 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_half` | t0s000 | 1.71x | 1.56x | still-qualifies |
| 1 | 1x1 s1x1 p0x0 d1x1 144-48 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | t0s000 | 1.78x | 1.69x | still-qualifies |
| 2 | 1x1 s1x1 p0x0 d1x1 288-96 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | t0s000 | 2.85x | 2.40x | still-qualifies |
| 3 | 1x1 s1x1 p0x0 d1x1 48-144 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | t0s000 | 1.29x | 1.12x | still-qualifies |
| 4 | 1x1 s1x1 p0x0 d1x1 240-40 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | t0s000 | 2.06x | 2.01x | still-qualifies |
| 5 | 1x1 s1x1 p0x0 d1x1 192-64 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | t0s000 | 2.39x | 2.01x | still-qualifies |
| 6 | 1x1 s1x1 p0x0 d1x1 232-232 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_sk4_half` | t0s000 | 1.12x | 1.04x | still-qualifies |
| 7 | 1x1 s1x1 p0x0 d1x1 576-96 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | t0s000 | 3.44x | 3.41x | still-qualifies |
| 8 | 1x1 s1x1 p0x0 d1x1 96-576 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | t0s000 | 1.55x | 1.28x | still-qualifies |
| 9 | 1x1 s1x1 p0x0 d1x1 144-32 28x28 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | t0s000 | 1.81x | 1.73x | still-qualifies |
| 10 | 1x1 s1x1 p0x0 d1x1 16-72 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms001 | 1.61x | 1.67x | still-qualifies |
| 11 | 1x1 s1x1 p0x0 d1x1 240-80 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms001 | 2.04x | 1.98x | still-qualifies |
| 12 | 1x1 s1x1 p0x0 d1x1 192-32 25x25 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | ms001 | 2.18x | 1.86x | still-qualifies |
| 13 | 3x3 s1x1 p1x1 d1x1 192-48 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_i2c_half` | ms001 | 3.36x | 3.61x | still-qualifies |
| 14 | 1x1 s1x1 p0x0 d1x1 256-21 28x28 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms001 | 2.08x | 1.99x | still-qualifies |
| 15 | 1x1 s1x1 p0x0 d1x1 24-58 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_half` | ms001 | 1.18x | 1.29x | still-qualifies |
| 16 | 1x1 s1x1 p0x0 d1x1 144-40 28x28 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms001 | 1.58x | 1.36x | still-qualifies |
| 17 | 1x1 s1x1 p0x0 d1x1 576-160 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms001 | 3.08x | 2.96x | still-qualifies |
| 18 | 1x1 s1x1 p0x0 d1x1 192-32 28x28 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | ms001 | 2.22x | 1.82x | still-qualifies |
| 19 | 1x1 s1x1 p0x0 d1x1 32-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms001 | 2.09x | 2.30x | still-qualifies |
| 20 | 1x1 s1x1 p0x0 d1x1 384-64 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | ms002 | 3.00x | 2.45x | still-qualifies |
| 21 | 1x1 s1x1 p0x0 d1x1 64-384 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms002 | 1.30x | 1.36x | still-qualifies |
| 22 | 1x1 s1x1 p0x0 d1x1 192-48 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms002 | 1.83x | 1.64x | still-qualifies |
| 23 | 1x1 s1x1 p0x0 d1x1 1280-192 5x5 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms002 | 6.04x | 5.70x | still-qualifies |
| 24 | 1x1 s1x1 p0x0 d1x1 672-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms002 | 3.29x | 3.15x | still-qualifies |
| 25 | 1x1 s1x1 p0x0 d1x1 384-96 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | ms002 | 2.86x | 2.34x | still-qualifies |
| 26 | 1x1 s1x1 p0x0 d1x1 48-48 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms002 | 1.44x | 1.47x | still-qualifies |
| 27 | 1x1 s1x1 p0x0 d1x1 96-24 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms002 | 1.20x | 1.32x | still-qualifies |
| 28 | 1x1 s1x1 p0x0 d1x1 160-960 7x7 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half` | ms002 | 1.56x | 1.42x | still-qualifies |
| 29 | 1x1 s1x1 p0x0 d1x1 240-40 28x28 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms002 | 1.83x | 1.45x | still-qualifies |
| 30 | 1x1 s1x1 p0x0 d1x1 40-240 28x28 | `conv2d_pw_coopmat_nvidia_t64x64_f32_half` | ms003 | 1.20x | 1.28x | still-qualifies |
| 31 | 1x1 s1x1 p0x0 d1x1 480-80 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_half` | ms003 | 2.91x | 2.37x | still-qualifies |
| 32 | 1x1 s1x1 p0x0 d1x1 80-480 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms003 | 1.29x | 1.34x | still-qualifies |
| 33 | 1x1 s1x1 p0x0 d1x1 960-160 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms003 | 4.44x | 5.56x | still-qualifies |
| 34 | 1x1 s1x1 p0x0 d1x1 192-64 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms003 | 1.88x | 1.62x | still-qualifies |
| 35 | 1x1 s1x1 p0x0 d1x1 256-48 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms003 | 2.00x | 1.71x | still-qualifies |
| 36 | 3x3 s2x2 p0x0 d1x1 192-192 12x12 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_i2c_half` | ms003 | 19.17x | 4.39x | still-qualifies |
| 37 | 1x1 s1x1 p0x0 d1x1 208-208 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms003 | 1.82x | 1.56x | still-qualifies |
| 38 | 1x1 s1x1 p0x0 d1x1 288-48 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms003 | 2.07x | 1.82x | still-qualifies |
| 39 | 1x1 s1x1 p0x0 d1x1 440-440 7x7 | `conv2d_pw_coopmat_nvidia_t128x128_f32_sk4_half` | ms003 | 1.28x | 1.16x | still-qualifies |
| 40 | 1x1 s1x1 p0x0 d1x1 2048-192 5x5 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms004 | 8.12x | 7.10x | still-qualifies |
| 41 | 1x1 s1x1 p0x0 d1x1 1056-192 7x7 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms004 | 4.23x | 4.65x | still-qualifies |
| 42 | 1x1 s1x1 p0x0 d1x1 1280-320 5x5 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms004 | 5.36x | 4.89x | still-qualifies |
| 43 | 1x1 s1x1 p0x0 d1x1 256-64 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms004 | 2.07x | 1.80x | still-qualifies |
| 44 | 1x1 s1x1 p0x0 d1x1 1104-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms004 | 4.48x | 4.78x | still-qualifies |
| 45 | 1x1 s1x1 p0x0 d1x1 480-112 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_half` | ms004 | 2.86x | 2.33x | still-qualifies |
| 46 | 1x1 s1x1 p0x0 d1x1 1152-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms004 | 4.55x | 4.60x | still-qualifies |
| 47 | 1x1 s1x1 p0x0 d1x1 144-24 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms004 | 1.28x | 1.34x | still-qualifies |
| 48 | 1x1 s1x1 p0x0 d1x1 192-1152 7x7 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms004 | 1.60x | 1.38x | still-qualifies |
| 49 | 1x1 s1x1 p0x0 d1x1 24-144 56x56 | `conv2d_pw_coopmat_nvidia_t16x16_f32_half` | ms004 | 1.37x | 1.45x | still-qualifies |
| 50 | 1x1 s1x1 p0x0 d1x1 576-96 14x14 | `conv2d_pw_coopmat_amd_t16x32_f32_al_half` | ms005 | 3.15x | 2.58x | still-qualifies |
| 51 | 1x1 s1x1 p0x0 d1x1 96-576 14x14 | `conv2d_pw_coopmat_amd_t32x64_f32_alc_af_sd_bt_half` | ms005 | 1.60x | 1.68x | still-qualifies |
| 52 | 1x3 s1x1 p0x1 d1x1 384-384 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms005 | 12.83x | 2.90x | still-qualifies |
| 53 | 3x1 s1x1 p1x0 d1x1 384-384 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms005 | 12.77x | 2.92x | still-qualifies |
| 54 | 1x1 s1x1 p0x0 d1x1 1200-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms005 | 4.68x | 4.42x | still-qualifies |
| 55 | 1x1 s1x1 p0x0 d1x1 288-64 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms005 | 2.12x | 1.80x | still-qualifies |
| 56 | 1x1 s1x1 p0x0 d1x1 1248-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms005 | 4.74x | 4.56x | still-qualifies |
| 57 | 3x3 s2x2 p0x0 d1x1 96-96 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms005 | 2.14x | 1.97x | still-qualifies |
| 58 | 1x1 s1x1 p0x0 d1x1 1296-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms005 | 4.83x | 4.46x | still-qualifies |
| 59 | 1x1 s1x1 p0x0 d1x1 1280-384 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms005 | 4.82x | 4.28x | still-qualifies |
| 60 | 1x1 s1x1 p0x0 d1x1 1344-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms006 | 4.89x | 4.66x | still-qualifies |
| 61 | 1x1 s1x1 p0x0 d1x1 64-64 56x56 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sd_bt_half` | ms006 | 1.76x | 1.97x | still-qualifies |
| 62 | 1x1 s1x1 p0x0 d1x1 1392-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms006 | 5.00x | 4.81x | still-qualifies |
| 63 | 1x1 s1x1 p0x0 d1x1 1440-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms006 | 4.98x | 4.63x | still-qualifies |
| 64 | 3x3 s2x2 p0x0 d1x1 192-320 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms006 | 16.91x | 3.89x | still-qualifies |
| 65 | 1x1 s1x1 p0x0 d1x1 1488-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms006 | 5.09x | 4.68x | still-qualifies |
| 66 | 1x1 s1x1 p0x0 d1x1 768-128 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms006 | 2.88x | 2.81x | still-qualifies |
| 67 | 1x1 s1x1 p0x0 d1x1 1280-448 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms006 | 4.68x | 4.18x | still-qualifies |
| 68 | 1x1 s1x1 p0x0 d1x1 1536-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms006 | 5.29x | 4.96x | still-qualifies |
| 69 | 1x1 s1x1 p0x0 d1x1 384-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms006 | 2.23x | 1.99x | still-qualifies |
| 70 | 1x1 s1x1 p0x0 d1x1 112-672 14x14 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms007 | 1.76x | 1.65x | still-qualifies |
| 71 | 1x1 s1x1 p0x0 d1x1 672-112 14x14 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms007 | 2.45x | 2.45x | still-qualifies |
| 72 | 1x1 s1x1 p0x0 d1x1 1584-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms007 | 5.31x | 4.94x | still-qualifies |
| 73 | 1x1 s1x1 p0x0 d1x1 64-80 54x54 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms007 | 1.63x | 1.70x | still-qualifies |
| 74 | 1x1 s1x1 p0x0 d1x1 960-320 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms007 | 3.20x | 3.69x | still-qualifies |
| 75 | 1x1 s1x1 p0x0 d1x1 1632-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_half` | ms007 | 5.40x | 4.93x | still-qualifies |
| 76 | 1x1 s1x1 p0x0 d1x1 48-104 56x56 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms007 | 1.54x | 1.58x | still-qualifies |
| 77 | 1x1 s1x1 p0x0 d1x1 1680-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms007 | 5.46x | 4.90x | still-qualifies |
| 78 | 1x1 s1x1 p0x0 d1x1 1728-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_half` | ms007 | 5.47x | 5.14x | still-qualifies |
| 79 | 1x1 s1x1 p0x0 d1x1 432-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms007 | 2.28x | 2.02x | still-qualifies |
| 80 | 3x3 s1x1 p1x1 d1x1 192-48 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms008 | 2.29x | 2.36x | still-qualifies |
| 81 | 1x1 s1x1 p0x0 d1x1 2048-320 5x5 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_half` | ms008 | 6.83x | 6.02x | still-qualifies |
| 82 | 1x7 s1x1 p0x3 d1x1 128-128 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms008 | 8.46x | 1.69x | still-qualifies |
| 83 | 7x1 s1x1 p3x0 d1x1 128-128 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms008 | 8.43x | 1.75x | still-qualifies |
| 84 | 1x1 s1x1 p0x0 d1x1 1776-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms008 | 5.58x | 4.97x | still-qualifies |
| 85 | 1x1 s1x1 p0x0 d1x1 104-208 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_half` | ms008 | 1.08x | 1.14x | still-qualifies |
| 86 | 1x1 s1x1 p0x0 d1x1 1824-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms008 | 5.62x | 5.08x | still-qualifies |
| 87 | 1x1 s1x1 p0x0 d1x1 1872-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms008 | 5.67x | 5.10x | still-qualifies |
| 88 | 1x1 s1x1 p0x0 d1x1 768-160 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms008 | 2.64x | 2.47x | still-qualifies |
| 89 | 1x1 s1x1 p0x0 d1x1 208-440 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms008 | 1.37x | 1.38x | still-qualifies |
| 90 | 1x1 s1x1 p0x0 d1x1 1152-320 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms009 | 3.56x | 3.67x | still-qualifies |
| 91 | 1x1 s1x1 p0x0 d1x1 1920-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_half` | ms009 | 5.83x | 5.48x | still-qualifies |
| 92 | 1x1 s1x1 p0x0 d1x1 480-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms009 | 2.33x | 2.04x | still-qualifies |
| 93 | 1x1 s1x1 p0x0 d1x1 1968-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms009 | 5.81x | 5.31x | still-qualifies |
| 94 | 1x3 s1x1 p0x1 d1x1 384-256 8x8 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk2_i2c_half` | ms009 | 11.58x | 2.37x | still-qualifies |
| 95 | 3x1 s1x1 p1x0 d1x1 384-256 8x8 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk2_i2c_half` | ms009 | 11.54x | 2.72x | still-qualifies |
| 96 | 1x1 s1x1 p0x0 d1x1 2016-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms009 | 5.96x | 5.38x | still-qualifies |
| 97 | 1x1 s1x1 p0x0 d1x1 16-96 112x112 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms009 | 2.20x | 2.25x | still-qualifies |
| 98 | 1x1 s1x1 p0x0 d1x1 32-48 112x112 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms009 | 1.69x | 1.77x | still-qualifies |
| 99 | 1x1 s1x1 p0x0 d1x1 2064-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms009 | 5.88x | 5.09x | still-qualifies |
| 100 | 1x1 s1x1 p0x0 d1x1 2048-384 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms010 | 6.00x | 5.24x | still-qualifies |
| 101 | 1x1 s1x1 p0x0 d1x1 2112-192 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms010 | 6.02x | 5.42x | still-qualifies |
| 102 | 1x1 s1x1 p0x0 d1x1 528-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms010 | 2.40x | 2.09x | still-qualifies |
| 103 | 1x1 s1x1 p0x0 d1x1 320-1280 7x7 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half` | ms010 | 1.76x | 1.65x | still-qualifies |
| 104 | 1x1 s1x1 p0x0 d1x1 2160-192 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms010 | 6.07x | 5.49x | still-qualifies |
| 105 | 1x1 s1x1 p0x0 d1x1 768-192 12x12 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms010 | 2.44x | 2.37x | still-qualifies |
| 106 | 3x3 s2x2 p0x0 d1x1 192-192 17x17 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_i2c_half` | ms010 | 14.85x | 3.18x | still-qualifies |
| 107 | 1x1 s1x1 p0x0 d1x1 576-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms010 | 2.43x | 2.12x | still-qualifies |
| 108 | 1x1 s1x1 p0x0 d1x1 2048-448 5x5 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms010 | 5.85x | 5.08x | still-qualifies |
| 109 | 1x1 s1x1 p0x0 d1x1 464-1024 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms010 | 1.88x | 1.45x | still-qualifies |
| 110 | 1x1 s1x1 p0x0 d1x1 624-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms011 | 2.46x | 2.14x | still-qualifies |
| 111 | 1x7 s1x1 p0x3 d1x1 128-192 12x12 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_i2c_half` | ms011 | 7.27x | 1.59x | still-qualifies |
| 112 | 7x1 s1x1 p3x0 d1x1 128-192 12x12 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_i2c_half` | ms011 | 7.44x | 1.54x | still-qualifies |
| 113 | 1x1 s1x1 p0x0 d1x1 1536-256 8x8 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_half` | ms011 | 5.00x | 4.60x | still-qualifies |
| 114 | 1x3 s1x1 p0x1 d1x1 512-256 8x8 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms011 | 12.71x | 2.63x | still-qualifies |
| 115 | 3x1 s1x1 p1x0 d1x1 512-256 8x8 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk2_i2c_half` | ms011 | 13.32x | 2.64x | still-qualifies |
| 116 | 1x1 s1x1 p0x0 d1x1 672-192 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms011 | 2.23x | 2.11x | still-qualifies |
| 117 | 1x7 s1x1 p0x3 d1x1 160-160 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms011 | 7.23x | 1.74x | still-qualifies |
| 118 | 7x1 s1x1 p3x0 d1x1 160-160 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms011 | 7.35x | 1.74x | still-qualifies |
| 119 | 1x1 s1x1 p0x0 d1x1 720-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms011 | 2.52x | 2.18x | still-qualifies |
| 120 | 1x1 s1x1 p0x0 d1x1 192-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms012 | 2.19x | 2.20x | still-qualifies |
| 121 | 1x1 s1x1 p0x0 d1x1 768-192 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms012 | 2.38x | 2.21x | still-qualifies |
| 122 | 1x1 s1x1 p0x0 d1x1 384-64 35x35 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms012 | 1.91x | 2.04x | still-qualifies |
| 123 | 1x1 s1x1 p0x0 d1x1 816-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_half` | ms012 | 2.58x | 2.56x | still-qualifies |
| 124 | 1x7 s1x1 p0x3 d1x1 160-192 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk2_i2c_half` | ms012 | 7.08x | 1.63x | still-qualifies |
| 125 | 7x1 s1x1 p3x0 d1x1 160-192 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk2_i2c_half` | ms012 | 7.18x | 1.62x | still-qualifies |
| 126 | 1x1 s1x1 p0x0 d1x1 864-192 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms012 | 2.49x | 2.85x | still-qualifies |
| 127 | 3x1 s1x1 p1x0 d1x1 384-448 8x8 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk2_i2c_half` | ms012 | 8.80x | 1.84x | still-qualifies |
| 128 | 1x1 s1x1 p0x0 d1x1 912-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms012 | 2.02x | 2.34x | still-qualifies |
| 129 | 3x3 s1x1 p1x1 d1x1 64-96 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_i2c_half` | ms012 | 1.65x | 1.47x | still-qualifies |
| 130 | 1x1 s1x1 p0x0 d1x1 240-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms013 | 1.70x | 1.65x | still-qualifies |
| 131 | 1x1 s1x1 p0x0 d1x1 960-192 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms013 | 2.62x | 3.01x | still-qualifies |
| 132 | 1x7 s1x1 p0x3 d1x1 192-192 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms013 | 7.24x | 1.71x | still-qualifies |
| 133 | 7x1 s1x1 p3x0 d1x1 192-192 12x12 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk2_i2c_half` | ms013 | 7.61x | 1.73x | still-qualifies |
| 134 | 1x1 s1x1 p0x0 d1x1 1536-384 8x8 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms013 | 3.93x | 3.71x | still-qualifies |
| 135 | 1x1 s1x1 p0x0 d1x1 1024-128 17x17 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms013 | 2.73x | 2.57x | still-qualifies |
| 136 | 1x1 s1x1 p0x0 d1x1 1008-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms013 | 2.09x | 2.28x | still-qualifies |
| 137 | 3x3 s1x1 p1x1 d1x1 448-384 5x5 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_i2c_half` | ms013 | 22.77x | 4.41x | still-qualifies |
| 138 | 1x1 s1x1 p0x0 d1x1 1056-192 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms013 | 2.70x | 2.92x | still-qualifies |
| 139 | 1x1 s1x1 p0x0 d1x1 1104-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms013 | 2.16x | 2.16x | still-qualifies |
| 140 | 1x1 s1x1 p0x0 d1x1 1152-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms014 | 2.73x | 2.87x | still-qualifies |
| 141 | 1x1 s1x1 p0x0 d1x1 288-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms014 | 2.21x | 2.17x | still-qualifies |
| 142 | 1x3 s1x1 p0x1 d1x1 448-512 8x8 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | ms014 | 8.87x | 3.66x | still-qualifies |
| 143 | 1x1 s1x1 p0x0 d1x1 1200-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms014 | 2.24x | 2.10x | still-qualifies |
| 144 | 1x1 s1x1 p0x0 d1x1 384-96 35x35 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms014 | 2.04x | 1.97x | still-qualifies |
| 145 | 1x1 s1x1 p0x0 d1x1 1248-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms014 | 2.81x | 2.80x | still-qualifies |
| 146 | 5x5 s1x1 p2x2 d1x1 48-64 25x25 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_i2c_half` | ms014 | 1.97x | 1.75x | still-qualifies |
| 147 | 1x1 s1x1 p0x0 d1x1 1296-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms014 | 2.28x | 2.05x | still-qualifies |
| 148 | 1x1 s1x1 p0x0 d1x1 1344-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms014 | 2.92x | 2.75x | still-qualifies |
| 149 | 1x1 s1x1 p0x0 d1x1 336-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms014 | 1.68x | 1.63x | still-qualifies |
| 150 | 1x1 s1x1 p0x0 d1x1 1024-256 14x14 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms015 | 2.20x | 2.56x | still-qualifies |
| 151 | 1x1 s1x1 p0x0 d1x1 128-512 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms015 | 1.80x | 1.89x | still-qualifies |
| 152 | 1x1 s1x1 p0x0 d1x1 2048-512 7x7 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_sk4_bt_half` | ms015 | 4.51x | 3.96x | still-qualifies |
| 153 | 1x1 s1x1 p0x0 d1x1 256-1024 14x14 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | ms015 | 1.70x | 1.68x | still-qualifies |
| 154 | 1x1 s1x1 p0x0 d1x1 256-64 56x56 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sd_bt_half` | ms015 | 1.68x | 1.77x | still-qualifies |
| 155 | 1x1 s1x1 p0x0 d1x1 512-128 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms015 | 2.14x | 2.33x | still-qualifies |
| 156 | 1x1 s1x1 p0x0 d1x1 512-2048 7x7 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms015 | 2.14x | 2.16x | still-qualifies |
| 157 | 1x1 s1x1 p0x0 d1x1 64-256 56x56 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | ms015 | 2.11x | 2.14x | still-qualifies |
| 158 | 3x3 s1x1 p1x1 d1x1 96-96 25x25 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_i2c_half` | ms016 | 1.67x | 1.48x | still-qualifies |
| 159 | 1x1 s1x1 p0x0 d1x1 1392-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms016 | 2.34x | 2.06x | still-qualifies |
| 160 | 1x1 s1x1 p0x0 d1x1 1440-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms016 | 2.95x | 2.77x | still-qualifies |
| 161 | 1x1 s1x1 p0x0 d1x1 160-64 73x73 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms016 | 1.99x | 2.17x | still-qualifies |
| 162 | 1x1 s1x1 p0x0 d1x1 1488-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms016 | 2.36x | 2.06x | still-qualifies |
| 163 | 1x1 s1x1 p0x0 d1x1 1024-192 17x17 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms016 | 2.46x | 2.11x | still-qualifies |
| 164 | 1x1 s1x1 p0x0 d1x1 1536-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms016 | 3.08x | 2.90x | still-qualifies |
| 165 | 1x1 s1x1 p0x0 d1x1 384-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms016 | 2.21x | 2.16x | still-qualifies |
| 166 | 1x1 s1x1 p0x0 d1x1 96-192 56x56 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms017 | 1.88x | 2.01x | still-qualifies |
| 167 | 3x3 s2x2 p1x1 d1x1 128-256 28x28 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | ms017 | 5.74x | 2.48x | still-qualifies |
| 168 | 3x3 s2x2 p1x1 d1x1 256-512 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk2_i2c_half` | ms017 | 10.99x | 2.26x | still-qualifies |
| 169 | 3x3 s2x2 p1x1 d1x1 64-128 56x56 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk2_i2c_half` | ms017 | 3.23x | 1.56x | still-qualifies |
| 170 | 3x3 s2x2 p0x0 d1x1 320-320 17x17 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk2_i2c_half` | ms017 | 15.03x | 2.92x | still-qualifies |
| 171 | 1x1 s1x1 p0x0 d1x1 1584-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms017 | 2.42x | 2.16x | still-qualifies |
| 172 | 1x1 s1x1 p0x0 d1x1 1632-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms017 | 3.17x | 2.94x | still-qualifies |
| 173 | 1x1 s1x1 p0x0 d1x1 1680-192 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_half` | ms017 | 2.45x | 2.09x | still-qualifies |
| 174 | 1x1 s1x1 p0x0 d1x1 1728-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms018 | 3.23x | 2.95x | still-qualifies |
| 175 | 1x1 s1x1 p0x0 d1x1 432-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms018 | 1.68x | 1.60x | still-qualifies |
| 176 | 3x3 s1x1 p1x1 d1x1 192-48 28x28 | `conv2d_pw_coopmat_amd_t16x32_f32_alc_sk4_i2c_half` | ms018 | 1.75x | 1.65x | still-qualifies |
| 177 | 1x1 s1x1 p0x0 d1x1 1776-192 14x14 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_half` | ms018 | 2.52x | 2.13x | still-qualifies |
| 178 | 3x3 s1x1 p1x1 d1x1 64-96 35x35 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_i2c_half` | ms018 | 1.03x | 1.04x | fails |
| 179 | 1x1 s1x1 p0x0 d1x1 1824-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms018 | 3.27x | 2.95x | still-qualifies |
| 180 | 1x1 s1x1 p0x0 d1x1 1872-192 14x14 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_half` | ms018 | 2.52x | 2.12x | still-qualifies |
| 181 | 1x1 s1x1 p0x0 d1x1 1920-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms018 | 3.39x | 3.05x | still-qualifies |
| 182 | 1x1 s1x1 p0x0 d1x1 480-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms019 | 2.23x | 2.16x | still-qualifies |
| 183 | 1x1 s1x1 p0x0 d1x1 1968-192 14x14 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_half` | ms019 | 2.59x | 2.22x | still-qualifies |
| 184 | 7x1 s1x1 p3x0 d1x1 192-192 17x17 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_i2c_half` | ms019 | 5.02x | 2.10x | still-qualifies |
| 185 | 1x1 s1x1 p0x0 d1x1 1024-256 17x17 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | ms019 | 2.04x | 2.26x | still-qualifies |
| 186 | 1x1 s1x1 p0x0 d1x1 2016-192 14x14 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sk4_bt_half` | ms019 | 3.43x | 3.08x | still-qualifies |
| 187 | 1x1 s1x1 p0x0 d1x1 2064-192 14x14 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_half` | ms019 | 2.59x | 2.17x | still-qualifies |
| 188 | 1x1 s1x1 p0x0 d1x1 528-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms019 | 1.67x | 1.57x | still-qualifies |
| 189 | 1x1 s1x1 p0x0 d1x1 144-192 56x56 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms019 | 1.43x | 1.51x | still-qualifies |
| 190 | 1x1 s1x1 p0x0 d1x1 576-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms020 | 2.22x | 2.17x | still-qualifies |
| 191 | 1x7 s1x1 p0x3 d1x1 192-224 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | ms020 | 4.65x | 2.07x | still-qualifies |
| 192 | 1x1 s1x1 p0x0 d1x1 384-192 35x35 | `conv2d_pw_coopmat_amd_t128x64_f32_alc_af_sd_bt_half` | ms020 | 2.01x | 2.02x | still-qualifies |
| 193 | 1x1 s1x1 p0x0 d1x1 624-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | ms020 | 1.66x | 1.75x | still-qualifies |
| 194 | 1x1 s1x1 p0x0 d1x1 672-192 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms020 | 2.22x | 2.29x | still-qualifies |
| 195 | 7x1 s1x1 p3x0 d1x1 224-224 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | ms020 | 4.82x | 2.19x | still-qualifies |
| 196 | 1x1 s1x1 p0x0 d1x1 1024-512 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms020 | 2.22x | 2.25x | still-qualifies |
| 197 | 1x1 s1x1 p0x0 d1x1 256-128 56x56 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | ms020 | 1.63x | 1.67x | still-qualifies |
| 198 | 1x1 s1x1 p0x0 d1x1 512-256 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.69x | not-re-run |
| 199 | 1x1 s1x1 p0x0 d1x1 720-192 28x28 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | - | - | 1.59x | not-re-run |
| 200 | 1x1 s1x1 p0x0 d1x1 1024-384 17x17 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 2.16x | not-re-run |
| 201 | 1x1 s1x1 p0x0 d1x1 192-192 56x56 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.84x | not-re-run |
| 202 | 3x3 s1x1 p1x1 d1x1 128-128 28x28 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half` | - | - | 1.41x | not-re-run |
| 203 | 3x3 s1x1 p1x1 d1x1 256-256 14x14 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 3.22x | not-re-run |
| 204 | 3x3 s1x1 p1x1 d1x1 512-512 7x7 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | - | - | 5.86x | not-re-run |
| 205 | 3x3 s2x2 p1x1 d1x1 128-128 56x56 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.09x | not-re-run |
| 206 | 3x3 s2x2 p1x1 d1x1 256-256 28x28 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 3.07x | not-re-run |
| 207 | 3x3 s2x2 p1x1 d1x1 512-512 14x14 | `conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half` | - | - | 3.44x | not-re-run |
| 208 | 1x7 s1x1 p0x3 d1x1 224-256 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.17x | not-re-run |
| 209 | 7x1 s1x1 p3x0 d1x1 224-256 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.21x | not-re-run |
| 210 | 1x7 s1x1 p0x3 d1x1 256-256 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.34x | not-re-run |
| 211 | 3x3 s2x2 p0x0 d1x1 288-384 25x25 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.00x | not-re-run |
| 212 | 1x1 s1x1 p0x0 d1x1 240-192 56x56 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | - | - | 1.40x | not-re-run |
| 213 | 3x3 s2x2 p0x0 d1x1 224-256 35x35 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.65x | not-re-run |
| 214 | 7x1 s1x1 p3x0 d1x1 256-320 17x17 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 2.03x | not-re-run |
| 215 | 1x1 s1x1 p0x0 d1x1 288-192 56x56 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.77x | not-re-run |
| 216 | 7x7 s2x2 p3x3 d1x1 3-96 224x224 | `conv2d_pw_coopmat_nvidia_t128x128_f32_i2c_half` | - | - | 1.44x | not-re-run |
| 217 | 1x1 s1x1 p0x0 d1x1 336-192 56x56 | `conv2d_pw_coopmat_nvidia_t32x32_f32_al_half` | - | - | 1.35x | not-re-run |
| 218 | 1x1 s1x1 p0x0 d1x1 1024-256 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half` | - | - | 1.63x | not-re-run |
| 219 | 1x1 s1x1 p0x0 d1x1 256-1024 28x28 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | - | - | 1.71x | not-re-run |
| 220 | 1x1 s1x1 p0x0 d1x1 384-192 56x56 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.72x | not-re-run |
| 221 | 1x1 s1x1 p0x0 d1x1 768-384 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.56x | not-re-run |
| 222 | 1x1 s1x1 p0x0 d1x1 1280-256 28x28 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | - | - | 1.52x | not-re-run |
| 223 | 3x3 s1x1 p0x0 d1x1 64-96 73x73 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half` | - | - | 1.07x | not-re-run |
| 224 | 3x3 s2x2 p0x0 d1x1 64-96 147x147 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half` | - | - | 2.03x | not-re-run |
| 225 | 3x3 s1x1 p0x0 d1x1 80-192 54x54 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half` | - | - | 1.32x | not-re-run |
| 226 | 3x3 s2x2 p0x0 d1x1 384-384 35x35 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half` | - | - | 4.18x | not-re-run |
| 227 | 3x3 s2x2 p0x0 d1x1 192-192 71x71 | `conv2d_pw_coopmat_amd_t128x128_f32_alc_sk2_i2c_half` | - | - | 2.41x | not-re-run |
| 228 | 1x1 s1x1 p0x0 d1x1 1024-512 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.40x | not-re-run |
| 229 | 1x1 s1x1 p0x0 d1x1 2048-256 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half` | - | - | 1.64x | not-re-run |
| 230 | 1x1 s1x1 p0x0 d1x1 2112-1056 14x14 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half` | - | - | 1.33x | not-re-run |
| 231 | 3x3 s1x1 p1x1 d1x1 256-256 28x28 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half` | - | - | 1.37x | not-re-run |
| 232 | 1x1 s1x1 p0x0 d1x1 2048-512 28x28 | `conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half` | - | - | 1.33x | not-re-run |
| 233 | 1x1 s1x1 p0x0 d1x1 512-2048 28x28 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | - | - | 1.50x | not-re-run |
| 234 | 1x1 s1x1 p0x0 d1x1 1024-2048 28x28 | `conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half` | - | - | 1.47x | not-re-run |
| 235 | 3x3 s1x1 p1x1 d1x1 1024-256 28x28 | `conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half` | - | - | 1.51x | not-re-run |

## Revert list (owner decision 2026-12-08: APPLIED)

- 3x3 s1x1 p1x1 d1x1 64-96 35x35 (`conv2d_pw_coopmat_nvidia_t16x32_f32_alc_i2c_half`, re-gate 1.03x vs 1.04x at adoption; passed validation in every run, the miss is the ratio alone, already below the 1.05 margin at adoption, hand-appended under the stage-4 slowest-run-beats-every-stock-run rule). Row deleted from `Conv2dCoopmatTable.h`; the shape now dispatches stock.

## Not re-run

- 1x1 s1x1 p0x0 d1x1 512-256 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 720-192 28x28 (`conv2d_pw_coopmat_nvidia_t32x32_f32_al_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 1024-384 17x17 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 192-192 56x56 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p1x1 d1x1 128-128 28x28 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p1x1 d1x1 256-256 14x14 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p1x1 d1x1 512-512 7x7 (`conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p1x1 d1x1 128-128 56x56 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p1x1 d1x1 256-256 28x28 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p1x1 d1x1 512-512 14x14 (`conv2d_pw_coopmat_nvidia_t16x32_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x7 s1x1 p0x3 d1x1 224-256 17x17 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 7x1 s1x1 p3x0 d1x1 224-256 17x17 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x7 s1x1 p0x3 d1x1 256-256 17x17 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p0x0 d1x1 288-384 25x25 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 240-192 56x56 (`conv2d_pw_coopmat_nvidia_t32x32_f32_al_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p0x0 d1x1 224-256 35x35 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 7x1 s1x1 p3x0 d1x1 256-320 17x17 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 288-192 56x56 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 7x7 s2x2 p3x3 d1x1 3-96 224x224 (`conv2d_pw_coopmat_nvidia_t128x128_f32_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 336-192 56x56 (`conv2d_pw_coopmat_nvidia_t32x32_f32_al_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 1024-256 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 256-1024 28x28 (`conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 384-192 56x56 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 768-384 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 1280-256 28x28 (`conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p0x0 d1x1 64-96 73x73 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p0x0 d1x1 64-96 147x147 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p0x0 d1x1 80-192 54x54 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p0x0 d1x1 384-384 35x35 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s2x2 p0x0 d1x1 192-192 71x71 (`conv2d_pw_coopmat_amd_t128x128_f32_alc_sk2_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 1024-512 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 2048-256 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sk2_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 2112-1056 14x14 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p1x1 d1x1 256-256 28x28 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 2048-512 28x28 (`conv2d_pw_coopmat_amd_t64x64_f32_alc_af_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 512-2048 28x28 (`conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 1x1 s1x1 p0x0 d1x1 1024-2048 28x28 (`conv2d_pw_coopmat_amd_t64x128_f32_alc_af_sd_bt_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)
- 3x3 s1x1 p1x1 d1x1 1024-256 28x28 (`conv2d_pw_coopmat_nvidia_t128x128_f32_alc_sk4_i2c_half`): cut short by owner decision 2026-12-07 16:58 (board handed to meta stage)

## Deviations

- 2026-12-07 14:05 host driver process died silently ~2 min into ms001 (after board round c0, while c1 was executing on the board): no traceback in driver.out, no BLOCKED.txt, exit not by the driver's own logic. Board unaffected (driver md5, pins, temps verified good afterwards; the orphaned board-side c1 bench finished under its own timeout 900 and no results were fetched). ms001 has no DONE marker, so the relaunched driver re-runs it from scratch; no partial round data from the dead attempt is used. Relaunch uses setsid so the driver is detached from any harness process group.

- 2026-12-07 16:58 owner decision (STOP-ORDER/OWNER-CUT-ORDER.txt): the re-gate was cut short and the board handed to the meta-models-study stage ahead of the full 236-row sweep. The in-flight session ms020 was left to finish; it completed validly on its own at 17:04 (so its rows are measured), after which the driver skipped the owner-marked remaining sessions and exited cleanly. Rows of the unstarted sessions are recorded as not re-run with the owner-cut reason.

- Session s000 of the plan was not re-run: it is the dry-run session t0s000, executed and validated immediately before the main launch as the driver's own end-to-end check, with content identical to the planned session (same configurations, same protocol). Its record is reused as ms000 with a NOTE.txt marking the reuse; the report's session column keeps the original name t0s000.

- The published spec's Board section drops the board's host, serial, driver-image and clock-pin identifiers (they stay in the local record; the authored text is preserved verbatim in the local artifacts beside this run record). Sanitized so the spec can travel through the publication greps, as its own session-discipline section requires.

- A/A cells outside +/-2% in session ms001 (geomean 1.003): 13:1.039.

- Session A/A geomeans (acceptance band 0.99 to 1.01):

| session | configs | valid | A/A geomean |
|---|---|---|---|
| t0s000 | 10 | yes | 1.002 |
| ms001 | 10 | yes | 1.003 |
| ms002 | 10 | yes | 0.999 |
| ms003 | 10 | yes | 1.002 |
| ms004 | 10 | yes | 0.999 |
| ms005 | 10 | yes | 1.000 |
| ms006 | 10 | yes | 1.001 |
| ms007 | 10 | yes | 1.000 |
| ms008 | 10 | yes | 1.000 |
| ms009 | 10 | yes | 1.000 |
| ms010 | 10 | yes | 1.000 |
| ms011 | 10 | yes | 0.998 |
| ms012 | 10 | yes | 1.001 |
| ms013 | 10 | yes | 0.999 |
| ms014 | 10 | yes | 1.002 |
| ms015 | 8 | yes | 1.001 |
| ms016 | 8 | yes | 1.000 |
| ms017 | 8 | yes | 0.999 |
| ms018 | 8 | yes | 0.999 |
| ms019 | 8 | yes | 1.001 |
| ms020 | 8 | yes | 0.998 |

