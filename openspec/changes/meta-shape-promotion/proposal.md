# Proposal

## Why

The Meta/Stephen proxy-model whole-network stage (2026-12-08, `board-stage/WN-RESULTS.md`)
measured ≈1.00× on/off ratios on all nine units — and proved why: the production switch
is an exact-shape table lookup, and a host-side cross-check found **0 of the 405 frozen
in-scope layer configurations (0 of 420 conv layers including the FP32 control's 15)
matching any of the 235 rows** in `Conv2dCoopmatTable.h`. No cooperative-matrix kernel
dispatch occurred in any on-arm trace. The per-layer stage's forced-arm record stands
independently — cooperative-matrix won in direction on **25 of 27 coopmat-favored shapes**
(32/32 measured; the frozen v2 predictions passed the standing bars at 78.1% first-pick /
93.8% best-of-three / 14.2% median error) — so the kernel performance is real; the
deployment artifact cannot express it. Every new architecture arrives with zero matching
rows: promotion into the table requires measured verify-stage evidence per shape, and no
meta-architecture shape has ever been through it.

The owner reviewed this on 2026-12-08 and ordered the fix **specified now, implemented
later** ("现在立 spec、以后打"). This change freezes the promotion plan so the next board
window is pure execution: the expensive part (per-shape board measurements, predictions,
forced-arm comparisons) is already on file from the per-layer stage; what is missing is
the row-rule-conformant evidence assembly (stock-price provenance, gate, A/A, variant
confirmation per shape) and the table edit.

This is the cross-architecture counterpart of `coverage-gap-families` (the F1–F5
within-architecture gaps): that change fixes families the machinery covers but the
routing refuses; this change fixes the promotion loop itself so a new architecture's
shapes can earn rows.

## What Changes

- A promotion pass over the **32 per-layer-measured Meta shapes** (the 2026-12-07 record;
  sources below), assembling for each the row-rule evidence the per-layer stage's
  scoring format did not produce: stock-price provenance, validation-gate result,
  A/A band, and variant confirmation against the frozen v2 shortlists
  (`predictions-frozen-2`, set sha256 `bd1a921a…`).
- New rows in `Conv2dCoopmatTable.h` for the shapes that pass, under the standing row
  rule ("timing alone never adopts"; every adopted arm needs gate + A/A + mechanism
  evidence). Expected row count: bounded by the 27 coopmat-favored shapes minus whatever
  the rule rejects.
- A re-run of the whole-network on/off measurement (same protocol as `WN-RESULTS.md`:
  gates both arms, three interleaved arm-alternated rounds, A/A replicate, traced
  binaries) on the units whose shapes gained rows, scored against the **already-frozen**
  conv-weighted bound intervals (per-unit values on file in `predictions-frozen-2`,
  LOCAL-ONLY) — the prediction is already frozen; this pass converts the
  "unvalidated-as-stated, mechanism-attributed" whole-network categories into measured
  outcomes, in either direction.
- A documented answer to the promotion-policy question this exposes: per-shape exact
  matching (the current design, chosen for verified safety) means every new architecture
  needs its own promotion pass. The spec records the trade-off and the candidate escape
  hatches (predictive routing by v2 confidence, family-level predicates) as
  **decision-required items for the owner**, not as committed design.

## Impact

- Affected specs: `conv2d-coopmat-routing` (table contents; promotion loop definition).
- Affected code: `backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2dCoopmatTable.h`
  (row additions only — no kernel, no routing-logic change), plus the campaign harness
  for the evidence assembly and wn re-run.
- Pure addition to the current PR's theme (matrix-instruction-bearing rows); no conflict
  with the parked depthwise b1x1 policy.
- Board budget estimate: one session for evidence-assembly confirm runs + one wn re-run
  session (the per-layer stage's 32-shape board measurements are NOT re-run; they are
  the source record).

## Sources (frozen basis of record)

- Per-layer record: `.artifacts/2026-12-07/stephen-toy-models-LOCAL-ONLY/board-stage/`
  (`PREDICTION-VALIDATION.md`, `perlayer/`, `RESULTS-section.draft.md`) — 32/32 shapes,
  forced-arm comparisons, three-bars verdict.
- Frozen predictions: `session-kit/predictions-frozen-2/` (set 2, sha256 `bd1a921a…`,
  byte-untouched, verified after the wn run) — per-shape shortlists and stock prices.
- Whole-network record: `board-stage/WN-RESULTS.md` (2026-12-08) — 0/405 routing
  evidence, per-unit ratios, protocol to re-run.
- Measured conv share: `.artifacts/2026-12-08-conv-share/CONV-SHARE.md` — the conv2d
  family's share of GPU shader time per unit (83.8–93.8% on the five conv-dominated
  units), the denominator the bound intervals apply to.
