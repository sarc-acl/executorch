# SPEC-MP: Meta/Stephen shape promotion — from per-layer evidence to routing-table rows

## Context

The whole-network stage (`WN-RESULTS.md`, 2026-12-08) proved the production switch inert
on all nine Meta/Stephen units: 0/405 in-scope frozen configurations match any of the
235 exact-shape routing rows, zero cooperative-matrix dispatches in every on-arm trace,
on/off ratios ≈1.00× throughout. The per-layer forced-arm record (32/32 measured;
coopmat direction-wins on 25 of 27 coopmat-favored shapes) is the standing performance
evidence. This spec defines the promotion pass that converts that evidence into table
rows and re-measures the whole-network effect. It implements owner order 2026-12-08:
"现在立 spec、以后打" — specified now, executed on a later board window.

## ADDED Requirements

### Requirement: row-rule evidence assembly for the 32 measured Meta shapes

The per-layer stage produced prediction-scoring evidence (forced-arm comparisons), not
row-rule adoption evidence. For each of the 32 measured shapes the campaign SHALL
assemble, from the on-file board records plus at most one confirm session: the stock
price with its provenance (route and session), the validation-gate result for the
candidate arm, the A/A band of the session it will be adopted from, and the variant
confirmation against the frozen v2 shortlist (`predictions-frozen-2`). A shape whose
evidence cannot be completed is recorded not-promoted with the reason — not silently
dropped.

#### Scenario: a coopmat-favored shape with complete evidence earns a row
- **WHEN** a shape's stock price, gate pass, A/A band and variant confirmation are all on
  file per the row rule
- **THEN** a row is added to `Conv2dCoopmatTable.h` for that exact configuration and the
  evidence pack is cited in the change record

#### Scenario: a shape fails the row rule
- **WHEN** the rule rejects a shape (gate margin, A/A overlap, or stock-price provenance
  incomplete)
- **THEN** it is recorded not-promoted with the failing clause named, and no row is added

### Requirement: the standing adoption discipline applies unchanged

"Timing alone never adopts" (RESULTS §12.6) SHALL govern these rows identically to the
campaign's CI/CD rows: every promoted shape's adopted arm needs gate + A/A + mechanism
evidence (untimed argus before/after where the campaign used it), not timing alone. No
loosened criteria for the Meta shapes.

#### Scenario: a promoted arm's mechanism evidence is missing
- **WHEN** an arm has a timing win but no mechanism evidence per the campaign's standing
  requirement
- **THEN** it is not adopted; the gap is recorded

### Requirement: whole-network re-measurement against the frozen bounds

After rows land, the whole-network on/off protocol of `WN-RESULTS.md` (gates both arms,
three interleaved arm-alternated rounds, off-arm A/A replicate, traced binaries, pinned
clocks) SHALL be re-run on the units whose shapes gained rows. The scoring target is the
**already-frozen** conv-weighted bound intervals (per-unit values on file in
`predictions-frozen-2`, LOCAL-ONLY) — no prediction is re-made; the
measured network ratio is scored against the standing bound rule (between the
conv-weighted ratio and 1.0, closer to 1.0 the larger the out-of-scope/non-conv share;
scenex_v9 additionally carries its frozen CPU-batch-norm caveat). The routing check
itself is re-verified: on-arm traces SHALL show the expected cooperative-matrix dispatch
counts, not assumed from the rows.

#### Scenario: the re-run shows routing and a within-bound ratio
- **WHEN** on-arm traces show coopmat dispatches on the promoted shapes and the network
  ratio falls inside [conv-weighted bound, 1.0]
- **THEN** the unit's whole-network category is recorded as measured-validated with the
  ratio and the bound

#### Scenario: the re-run routes but the ratio misses the bound
- **WHEN** dispatches occur but the measured ratio falls outside the standing interval
- **THEN** the category is recorded as measured with the discrepancy, and the bound rule
  is audited (not silently amended)

### Requirement: the promotion-policy trade-off is recorded, not silently inherited

Per-shape exact matching means every new architecture starts at zero rows. The change
record SHALL state this trade-off and present the candidate escape hatches (predictive
routing by v2 confidence; family-level predicates) as owner-decision items with their
accuracy/safety implications — no escape hatch is implemented by this change.

#### Scenario: a new architecture arrives after this change
- **WHEN** a model set with novel shapes is evaluated
- **THEN** the record names its promotion path (this spec's pass, or an owner-approved
  policy change), rather than assuming the switch covers it
