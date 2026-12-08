# SPEC-F3: direct k×k cooperative-matrix path for the small-Cin large-plane class

## ADDED Requirements

### Requirement: a direct (non-im2col) coopmat k×k kernel family exists

A new `conv2d` cooperative-matrix GLSL family SHALL compute k×k convolutions directly
from the source texture (no im2col gather pass), with fp32 accumulation, reusing the
campaign's established coopmat tile/variant conventions (amd/nvidia families, K-step and
N-tile variants, bias and fused-residual epilogues).

#### Scenario: the class the im2col route refuses is served
- **WHEN** a small-Cin large-plane k×k FP16 convolution executes (the edsr class:
  3×3 64→64 and 64→256 at 224×224 output, M=50176, K=576 — the largest single
  configurations on the device)
- **THEN** a direct coopmat candidate exists for it, dispatchable under a table row

#### Scenario: fp32 accumulation fixes the stock direct route's accuracy failures
- **WHEN** the direct coopmat kernel runs the two shapes where stock `direct` failed
  validation in RESULTS §9.2 (its recorded max-abs errors exceed the gate's tolerance
  several-fold)
- **THEN** it passes the campaign's validation gate (is_close vs stock, both epilogues,
  both grids)

### Requirement: adoption follows the standing rule, against stock's best

Rows for the direct path enter the table only under the standing row rule and gate,
measured against the best stock arm of the layer (recorded basis: on this class the
im2col coopmat route's negative §9.2 measurements — it loses to stock by a wide margin
— so the gate must be honest about which stock arm is the comparator).

#### Scenario: the im2col route keeps refusing the class
- **WHEN** a small-Cin large-plane shape is considered
- **THEN** the im2col family's existing rejection stands (its measured regression there is
  the basis); the direct family is the sole candidate, and if it too fails the gate the
  shape records no row.

## Basis of record

RESULTS §7.2 (the edsr configurations, 74.3% of edsr shader time; candidate share 83.1%),
§8.3 item 2 ("highest-value open family"), §9.2 (the im2col route's negative
measurements on the class; stock direct's fp16-accumulation accuracy failures). Geometry
reach beyond edsr:
super-resolution families in other sets (gmvsr, rfdn) share the small-Cin large-plane
class. Out of scope: dilated 1×1-class shapes, INT8, depthwise.
