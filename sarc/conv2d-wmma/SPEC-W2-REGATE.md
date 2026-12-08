# conv2d-wmma W2: re-gate the 236 M51 rows against the new stock baseline

Owner decision 2026-12-07 (fresh-start plan, stage W2; owner ordered spec + hmz implementation
same day). Companion spec to SPEC-FRESHSTART.md (W1, done: merge `8252895380`, tip `49ff724e10`,
host-verified, push pending owner's hand).

## The question

Every one of the 236 M51 routing-table rows was proven against the OLD stock conv2d baseline.
The W1 merge brings upstream changes that moved both sides of that comparison:

- stock changed: `ad017ada9b` stopped forced full-grid dispatch for tiled conv2d; `f5a1f3cf61`
  pruned padding taps from the tiled kernels;
- benchmark timing changed: `945838a161`, `899768f04d` (full barriers, shader time separated
  from barrier time).

So "row X beats stock" is no longer established for any row. W2 answers, per row: does it still
qualify under the campaign's gate rule when re-measured against today's stock on the post-W1
build?

## Scope

In:
- Build the post-W1 tip (`49ff724e10`) for android-arm64 (vulkan backend) and deploy to the
  reserved board.
- Re-run the campaign gate protocol (the rule in
  `backends/vulkan/test/ops/benchmark_v2/operators/convolution/conv2d/cases/gen_conv2d_coopmat_table.py`
  — within one session stock_best is the fastest auto/A' run, an arm qualifies if it passed
  validation in every run and stock_best / arm_worst ≥ MIN_RATIO, unchanged thresholds) for the
  236 M51 row configurations (780M/Intel/NVIDIA rows excluded), on the new build, both arms
  from the same session.
- Per-row outcome: still-qualifies / fails-with-numbers / not-re-run-this-window (with reason),
  recorded per configuration with full run data LOCAL-ONLY.
- A W2 record (report + RESULTS.md new section, ratios only) committed through the gcommit gate.

Out:
- **No routing-table edits in this run.** A row that fails is recorded, not reverted — the
  revert (or re-tuning) list is prepared for the owner to decide. The tree the board runs is
  exactly `49ff724e10`.
- 780M: out of scope per owner ("dont care 780m", 2026-12-07). No re-run, no mention as
  follow-up; the 780M rows in the table are simply not part of this re-gate.
- Meta-models-study board stage (separate change, tasks 3–4): shares this board window AFTER
  W2's re-gate work, but only once its host stage delivers the frozen predictions; its own TASK
  will say when. This spec does not cover it.
- Intel/NVIDIA rows: no devices; the W3 PR states them as unverified, per the fresh-start plan.

## Board

The qualified M51 board of the campaign, reserved by the owner for the day (8-hour window from
13:12). Qualified this afternoon (the day's board qualification record is LOCAL-ONLY): canonical
driver image, clocks pinned, foreign debug state cleared and backed up, Vulkan sanity consistent
with the 2026-12-01 baseline. Re-verify driver, clock pins and foreign props at session start
(the flash bounce and any crash recovery drop pins). Known quirk: 8B tiled e2e can crash this
board to fastboot — the conv2d workloads here are not that; if a crash happens anyway, recover per
instruction-for-ai/m51.md and re-verify before continuing.

## Session discipline

Same as the campaign: warmups, interleaved rounds, A/A band for acceptance of the session
itself, clock pins verified per session, thermal pacing per the campaign's cool-limit
precedent, correctness (validation) gate before any arm counts. Raw run data, times, device
figures stay LOCAL-ONLY; committed text carries ratios and pass/fail only (the standing
publication greps gate every commit).

## Priority ordering

If the window runs short, cover in this order: (1) the rows behind the eleven attribution
networks of the parked-state record (mv2, mv3, effnet, ic3, rn18, rn50, ic4, densenet, dl3,
regnet, shufflenet), (2) remaining rows by nomination order. Every untested row is listed as
not-re-run with a reason — none silently dropped.

## Report

`REGATE-W2` record: per-row outcomes with session references, the still-qualifies / fails
split, the prepared revert list (owner decision, not applied), deviations (thermal aborts,
crashes, A/A rejections), and the three-dot surface confirmation that the tree the board ran
equals the W1 tip. Committed via the gcommit gate with the AI trailer; this spec file travels
with it.
