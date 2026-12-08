# SPEC-F5: squeeze-excitation M=1 convolutions — recorded as structurally out of reach

## Context

MobileNetV3's candidate share is 24.1% (RESULTS §7.2) while its routed share is the
campaign's smallest — the gap sits in squeeze-excitation 1×1 convolutions that run at
M=1 (single-pixel "images"), plus depthwise layers outside dense-GEMM territory. This
spec exists to CLOSE the accounting: no improvement is proposed or expected here, so the
number is not re-litigated later.

## Added Requirement (a negative finding, recorded as such)

### Requirement: M=1 convolutions are not candidates and shall not be routed

A dense 1×1 convolution with M=1 degenerates to a dot product; a cooperative-matrix
M-tile (M >= 16) wastes at least 15/16 of its work on padding. The routing SHALL NOT
gain an M=1 class, and no candidate row for an M=1 shape SHALL be proposed by any
follow-on campaign work.

#### Scenario: an SE convolution stays on stock
- **WHEN** a squeeze-excitation 1×1 (M=1) convolution executes with the switch on
- **THEN** it dispatches its stock route, unchanged, and this is correct behavior —
  recorded as the campaign's honest ceiling for that family

## Basis of record

RESULTS §7.2 (mv3 candidate share 24.1% with the SE/M=1 note; depthwise is not a dense
GEMM). Related: SPEC-F4 covers the depthwise part of mv3's gap (b1x1 rows, measured).
