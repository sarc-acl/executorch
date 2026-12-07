# conv2d-wmma fresh start: merge onto today's upstream main (W1 spec)

Owner decision 2026-12-07, reviewed by an independent Opus review (verdict: merge-forward
over manual port; 16 findings folded in). This file is the spec of the W1 (merge) stage.
Board re-validation (W2) and PR work (W3) are separate stages with their own specs.

## Facts (verified on the worktree)

- `topic/m51-conv2d-wmma` merge-bases with `upstream/main` at `2efa9d0316` (2026-11-18),
  NOT with the dev/1.5 lineage. Our own surface is the three-dot diff
  `upstream/main...HEAD`: exactly **169 files**, all under `backends/vulkan/` and
  `sarc/conv2d-wmma/`.
- Upstream main tip today: `403ec74882`. Upstream moved `backends/vulkan` by 22 files since
  the merge-base; the real intersection with our 169 is **15 files** (Opus review,
  verified): `op_registry.py`, `vulkan_partitioner.py`, `Adapter.{h,cpp}`, `Device.{h,cpp}`,
  `Runtime.{h,cpp}`, `Shader.h`, benchmark_v2 `ShaderBenchmark.cpp` + `Timing.cpp`,
  vulkan `README.md`, `test_vulkan_passes.py`, `vulkan_compute_api_test.cpp`, plus
  `backends/vulkan_shared/runtime/SharedVulkanDevice.h`.
- PR #24000 (4-bit linear coopmat) is in main: its `Adapter.h` already carries
  `cooperative_matrix_properties()` nearly identical to ours; it also touched
  `EnabledDeviceState.h`, `Pipeline.{h,cpp}`, `Device.cpp`, `Buffer.h`.
- Upstream also changed the stock baseline (`ad017ada9b` stopped forced full-grid dispatch
  for tiled conv2d; `f5a1f3cf61` prunes padding taps) and the benchmark timing
  (`945838a161`, `899768f04d`: full barriers, shader time separated from barrier time).
  Consequence: rows proven against the old stock may not all still win — that is W2's
  question, not W1's; W1 only guarantees the merge is faithful and host-verified.

## Goal

`topic/m51-conv2d-wmma` = today's `upstream/main` + our conv2d WMMA work, host-verified,
with a clean three-dot diff (our 169 files only) against the new base. A branch
`dev/wmma` is created at `upstream/main` tip on origin as the PR target (W3).

## Steps

1. **Merge.** On `topic/m51-conv2d-wmma`, merge `upstream/main` (`403ec74882`). One merge
   commit, no history rewrite (RESULTS.md cites commit hashes that must stay valid).
2. **Intersection policy** (the 15 files):
   - #24000-coincident runtime files (`Adapter.*`, `Device.cpp`, `Pipeline.*`,
     `EnabledDeviceState.h`, `Buffer.h`): upstream's version is the base; re-apply only our
     increments on top (`supports_cooperative_matrix_shape`, the Vulkan memory model
     enable, Vulkan 1.3 + maintenance4 requirements). This is small adaptive code work,
     not side-picking.
   - `conv2d_tiled.glsl/.yaml`: both sides changed; merge semantically (upstream tap
     pruning + our tile changes), then re-diff against each parent to confirm nothing from
     either side was silently dropped.
   - AOT/export files (`op_registry.py`, `vulkan_partitioner.py`, `utils.py`, patterns):
     keep upstream's other changes plus our conv2d additions (`conv_operands_are_constant`,
     the fusable-subgraph filter, `is_constant_operand`, `conv2d_with_epilogue`).
   - `SharedVulkanDevice.h`: take upstream (arm shared-device work, #25944).
   - benchmark_v2 `ShaderBenchmark.cpp`/`Timing.cpp`: upstream's timing changes win for the
     timing core; our framework additions stay.
   - Every intersection resolution must be listed in the report with the reasoning.
3. **Remove the depthwise b1x1 hook** (owner decision): one separate commit after the
   merge, removing the b1x1 row-selection logic from `Conv2d.cpp`/`Conv2dDW.cpp` (the
   parked rows are already out of the table; the hook is dead code and off-message for a
   WMMA-only branch). Nothing else in that commit.
4. **Host verification** (all mandatory):
   - Vulkan backend builds; shader generation succeeds.
   - `test_gen_conv2d_coopmat_table.py`, the perf_model test suites, `test_vulkan_passes.py`
     pass.
   - `vulkan_compute_api_test.cpp` coopmat cases build and pass the host-runnable subset.
   - Table regeneration: run `gen_conv2d_coopmat_table.py` from the campaign session data
     where the local artifacts allow; if the session data does not cover every landed row,
     fall back to the structural check (row counts per vendor/device/precision against the
     provenance comments) plus the table test. State which path was taken and why.
   - Post-merge `sarc/` files are still publication-grep clean (they must be unchanged by
     the merge except where an intersection touched them; any touched file re-grepped).
5. **Greps and commits.** The publication greps gate our new commits (the b1x1-hook removal
   and any adaptive-fix commits), not the merge commit itself (upstream text is not ours to
   gate); every new commit carries the AI trailer. No push (owner pushes by hand).
6. **Report.** MERGE-W1 record: intersection resolutions, verification results, the
   three-dot diff file list against the new base, deviations.

## In scope / out of scope

- In: the merge, the 15 intersections, b1x1 hook removal, host verification, spec + report
  committed to the branch.
- Out: any board work (W2: re-gate the 236 M51 rows and re-run 780M against the new stock);
  PR #17 closure and the new `topic → dev/wmma` PR (W3); the eventual upstream push (needs
  CLA confirmation and a publication gate for a public audience — device IDs, `sarc/` docs
  and perf-model params stay out of any upstream PR).
- Owner decisions embedded: SIMT kernel code stays (it is the stock baseline, not a routing
  row); the b1x1 hook goes; internal PR first, upstream eventually.

## hmz settings

Host-only (no board, no adb, no push). Actor `opencode/codemate/CodeLLMMax`, reviewer
`claude-opus-5-5:high`, duration budget 6 h graceful (cost cannot bind CodeLLMMax).
