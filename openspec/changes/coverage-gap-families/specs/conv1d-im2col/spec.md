# SPEC-F2: 1D pointwise (conv1d_pw) and 1×3/3×1 — extend im2col routing coverage

## ADDED Requirements

### Requirement: 1D pointwise convolutions can reach the im2col coopmat route

Wav2Letter's convolutions run the `conv1d_pw` route (dims=1) today and hold zero routing
rows. The im2col routing SHALL accept dims=1 pointwise kernels, expressing them as the
equivalent 1×k (or k×1) 2D geometry with a degenerate H (or W) of 1, so the existing
`conv2d_pw_coopmat` machinery serves them without a new kernel family.

#### Scenario: a w2l 1D-pointwise layer with a table row dispatches coopmat
- **WHEN** a dims=1 pointwise FP16 convolution whose equivalent 2D shape matches a
  routing-table row executes with the switch on
- **THEN** it dispatches the row's coopmat variant and passes the validation gate

### Requirement: 1×3/3×1 kernels route through im2col

The im2col routing SHALL accept 1×3 and 3×1 kernels the same way it accepts 1×7/7×1
today (same machinery, RESULTS §8.3: 1×7/7×1 measured 4.3–4.6× over auto under the same
path). No new eligibility condition beyond the family's standing ones.

#### Scenario: a 1×3 candidate row is timed and gated
- **WHEN** a 1×3 FP16 layer enters the candidate flow (census rank, session confirm, gate)
- **THEN** it follows the standing row rule identically to 1×7/7×1 rows

## Basis of record

RESULTS §7.2 (family shares: 1D 5.1%, 1×3/3×1 5.7%), §7.3 (w2l's two 1D shapes ranked
12th/13th among uncovered shapes — below the cut of that day, not structurally excluded),
§8.3 item on remaining families ("candidates for the same im2col path once the routing
accepts them").
