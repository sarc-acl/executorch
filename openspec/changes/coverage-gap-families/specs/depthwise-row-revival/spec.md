# SPEC-F4: depthwise b1x1 rows — re-enablement of parked, fully-measured rows

## Context

The ten rows of RESULTS §22 were measured, gated, landed (246-row table), and
whole-network-regression-checked — then **parked by owner decision 2026-12-07**: the
manager wants only matrix-instruction-bearing changes in the current PR, and the b1x1
variant (the depthwise shader's 1×1 output batch) contains none. This spec is the
re-enablement record, NOT a new measurement campaign: every number below is already
measured and stands in §22.

## ADDED Requirements

### Requirement: re-enabling the parked rows is a single revert-apply

Re-enabling the ten b1x1 rows SHALL be exactly the re-application of the parked commit's
rows to `Conv2dCoopmatTable.h` (the b1x1 row-hook already lives in the tree as dead code
without a row). No other code change is required.

#### Scenario: re-apply restores the measured effect
- **WHEN** the parked rows are re-applied and the whole-network model check reruns
- **THEN** the measured e2e effect matches §22's record within its bands: the three
  depthwise-heavy networks move by their recorded ratios (MobileNetV2 the largest),
  no other network touched beyond its band

### Requirement: the trigger is an owner/manager decision on PR scope

The rows re-enter only when the owner decides the PR-scope constraint no longer applies
(e.g. a follow-on PR after the current one lands, or the manager accepts non-matrix
accelerators). Until then the rows stay parked; this spec changes nothing by itself.

#### Scenario: no re-enable without the owner's order
- **WHEN** no owner order exists
- **THEN** the table keeps its 235 rows and §22 stays parked

## Basis of record

RESULTS §22 (all ten shapes' conservative ratios — every row a clear win over stock,
session records, the
whole-network table, and the parked note with the revert commit).
