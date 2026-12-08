# Tasks

Umbrella change: basis-of-record for the five coverage-gap families. **No implementation
under this change** — each family's implementation is a follow-on change opened against
its spec, in the owner's chosen order. The coordinator's recommended order and the
"why not earlier" accounting (owner question, 2026-12-08):

- [ ] 1.0 Owner reviews this proposal + the five specs (the "why we had not done these
      before" answer is frozen in the proposal: priority ordering and code-ownership
      boundary for F1/F2; a new-kernel-family-sized effort gated by our own negative
      im2col measurements for F3; PR-scope policy decision for F4; mathematical
      impossibility for F5).

## Recommended follow-on order (each = one future change, none scheduled)

- [ ] F1 dilated-conv-routing — cheapest (routing condition + gather correctness), unblocks
      51% of dl3. Recommended first.
- [ ] F4 depthwise-row-revival — one revert-apply behind an owner/manager PR-scope
      decision. Can land any time the constraint lifts; no engineering needed.
- [ ] F2 conv1d-im2col — routing + census rank refresh; brings w2l into the table.
- [ ] F3 direct-kxk-coopmat — the only new shader family; largest effort, highest single
      value (edsr 74.3%, reach into gmvsr/rfdn geometries). Recommended last of the four.

F5 (se-m1-noncandidate) has no task: it is a closed negative finding.

## What this change itself delivers

- [x] proposal.md — the 54.8% vs 89.7% accounting, the five families, impact surfaces.
- [x] Five spec files under specs/ (F1–F5), each with its RESULTS basis-of-record pointers
      and the standing row-rule/gate requirements verbatim.
- [ ] Owner approval of this umbrella (then follow-on changes are opened per family when
      the owner says go; campaign workflow applies to each: spec → grill → approve → hmz).
