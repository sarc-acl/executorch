# SPEC-F1: dilated 3×3 — let the im2col coopmat route accept dilation

## ADDED Requirements

### Requirement: im2col routing accepts dilated k×k convolutions

The im2col-based cooperative-matrix conv2d routing SHALL accept convolutions with
`dilation != 1` (all combinations `dh, dw >= 1`), routing them to the existing
`conv2d_pw_coopmat` im2col family, when the layer otherwise meets the family's existing
eligibility conditions (batch 1, ungrouped, FP16, exact-shape table row present).

#### Scenario: a dilated layer with a table row dispatches coopmat
- **WHEN** a dilated 3×3 FP16 convolution (e.g. dl3's dilated 1024→256 stack) whose exact
  shape matches a routing-table row executes with `ETVK_CONV2D_COOPMAT` on
- **THEN** it dispatches the table row's coopmat im2col variant
- **AND** its output passes the campaign's validation gate (is_close against the stock
  route, both epilogues, full and reduced grid)

#### Scenario: gather geometry follows the dilation holes
- **WHEN** the im2col gather is generated for a dilated kernel
- **THEN** the gather strides account for `dh`/`dw` (the patch is dilated, not compact),
  verified by the correctness collection before any timing session runs

### Requirement: adoption of dilated rows follows the standing row rule

Dilated rows enter the routing table only under the campaign's standing rule and gate:
the variant's slowest run beats every stock run beyond max(2%, the layer's own auto
spread), 1.05 minimum ratio, bias and fused-residual epilogues on full and reduced grids,
A/A session acceptance, pinned clocks.

#### Scenario: a dilated candidate that fails the gate is not landed
- **WHEN** a dilated candidate's conservative ratio is below the 1.05 gate
- **THEN** no row is added and the shape keeps its stock route

## Basis of record

RESULTS §7.2 (dilated stack = 51% of dl3 shader time), §8.3 item 3 (machinery reuse,
routing block), §9.2 (im2col machinery, gate protocol). The change is routing-side; no
new GLSL is required unless the correctness collection proves the gather needs a dilated
variant — in which case the follow-on change carries that evidence.
