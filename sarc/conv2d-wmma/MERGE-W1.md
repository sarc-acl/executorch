# W1 merge record: topic/m51-conv2d-wmma onto upstream/main

Stage W1 of SPEC-FRESHSTART.md. Host-only: no board, no adb, no push. All
commands ran in the repository worktree on the campaign host.

## Pre-flight facts

- Branch `topic/m51-conv2d-wmma`, tip `0eccc759fe`, tree clean (only the
  expected untracked files: campaign case JSONs, `openspec/`,
  `compile_commands.json`, `__pycache__`, `PROGRESS.md`, this spec).
- `git merge-base HEAD upstream/main` = `2efa9d0316` as required; upstream tip
  `git rev-parse upstream/main` = `403ec74882` (fetched today).
- Three-dot surface before the merge: `git diff --name-only
  upstream/main...HEAD` = exactly **169 files**; all under `backends/vulkan/`
  and `sarc/conv2d-wmma/`, plus `backends/vulkan_shared/runtime/
  SharedVulkanDevice.h`. No extra files.
- Intersection with upstream's merge-base..upstream/main diff: exactly the
  **15 files** the spec lists (`op_registry.py`, `vulkan_partitioner.py`,
  `Adapter.{h,cpp}`, `Device.{h,cpp}`, `Runtime.{h,cpp}`, `Shader.h`,
  benchmark_v2 `ShaderBenchmark.cpp` + `Timing.cpp`, benchmark_v2 `README.md`,
  `test_vulkan_passes.py`, `vulkan_compute_api_test.cpp`,
  `SharedVulkanDevice.h`). No extras. Note: the spec's fact list says upstream
  moved `backends/vulkan` by 22 files; the actual upstream vulkan diff since
  the merge-base is 131 files — the intersection is still exactly the
  predicted 15.

## The merge

`git merge upstream/main --no-ff` with the short neutral message
"Merge upstream/main" plus the AI trailer. Merge commit **`8252895380`**,
parents `0eccc759fe` and `403ec74882`. No rebase, no history rewrite; the
commit hashes cited by RESULTS.md remain valid. 7 content conflicts, 8
intersections auto-merged; every resolution was reviewed against both
parents (see next section).

## Intersection resolutions (all 15)

1. **`backends/vulkan/op_registry.py`** (auto-merge). Upstream's other
   changes (q8ta_pixel_shuffle relu fusion etc.) plus our conv2d additions:
   `conv_operands_are_constant`, `check_conv_constants` wired through
   `are_node_inputs_supported_with_constants_fn` on `aten.convolution`, and
   the same hook on `et_vk.conv2d.with_epilogue`. Verified by re-diff against
   both parents.
2. **`backends/vulkan/partitioner/vulkan_partitioner.py`** (auto-merge). Our
   fusable-subgraph constant filter (a match whose fused op prepacks a
   non-constant operand is not fusable) sits on upstream's base; upstream's
   other partitioner changes kept.
3. **`backends/vulkan/runtime/vk_api/Adapter.h`** (conflict). Upstream's
   version of `cooperative_matrix_properties()` is the base (upstream's
   comment and `#ifdef ETVK_FORCE_NO_EXTENSIONS` form, which is identical in
   behavior to ours); our increments re-applied: `supports_cooperative_matrix_shape`,
   `max_compute_workgroup_subgroups`, `supports_storage_image_format`. The
   convergent duplicate `max_compute_shared_memory_size()` (both sides added
   the identical accessor at different positions) was deduplicated — see
   Deviations.
4. **`backends/vulkan/runtime/vk_api/Adapter.cpp`** (4 conflicts, all
   upstream's side taken: the `EnabledDeviceState.h` include, two comment
   wordings, and the `supports_vulkan_memory_model()` refactor in the
   capability switch). Our increments retained (verified vs upstream): the
   VK_NV_cooperative_matrix2 non-enablement (with its VUID comment),
   maintenance4 enablement, the storage-image format query, the coopmat-shape
   implementation, and the shared-device feature masks in
   `shared_physical_device`. One convergent duplicate was **not** caught in
   the merge review: both sides had added an identical
   `#ifdef VK_KHR_vulkan_memory_model` masking block in
   `shared_physical_device` at different positions, and the auto-merge kept
   both. An earlier draft of this record claimed it had been deduplicated in
   the merge; it was actually removed in the follow-up commit `2ab582abd4`
   ("vulkan: drop our duplicate shared-device memory-model mask"), which
   deletes our copy (the one right after the coopmat block, whose
   `cooperative_matrix_properties.clear()` increment stays) and keeps
   upstream's (after the subgroup lines).
5. **`backends/vulkan/runtime/vk_api/Device.h`** (conflict). Upstream's
   comment wording for `cooperative_matrix_properties` wins. The convergent
   `vulkan_memory_model_features` member (both sides added it at different
   positions) deduplicated to upstream's position; our maintenance4 members
   (Vulkan 1.3) retained.
6. **`backends/vulkan/runtime/vk_api/Device.cpp`** (2 conflicts). Comment
   wording: upstream. Coopmat property enumeration: upstream's version — it
   is a superset of ours (same enumeration plus a `VK_SUCCESS` check). Our
   maintenance4 gate (`vulkan_1_3` via the free `instance_api_version()`) and
   the NV-coopmat2 reset retained as auto-merged.
7. **`backends/vulkan/runtime/vk_api/Runtime.h`** (auto-merge). Upstream's
   `instance_api_version_` member and accessor plus our free function
   declaration `uint32_t instance_api_version();` (used by Device.cpp's
   maintenance4 gate) both present. The free function's old comment ("the
   Vulkan version the instance requests") became false: upstream's
   `create_instance` now negotiates the version itself. It took two reword
   passes: `7d6a43911d` replaced the old text but overstated the function
   (it called the return "the loader's version" — the function returns a
   clamped 1.3-or-1.1 value, not the raw loader version — and attributed
   device enumeration to `create_instance`, which enumerates none;
   `create_physical_devices` does). `eec294e252` states it plainly:
   VK_API_VERSION_1_3 if the loader supports 1.3, else 1.1 — the same 1.3
   threshold as `Runtime::instance_api_version()`, usable where no Runtime
   is reachable (PhysicalDevice construction during runtime init and for
   external/shared devices).
8. **`backends/vulkan/runtime/vk_api/Runtime.cpp`** (2 conflicts). Upstream's
   loader-negotiated `create_instance(config, instance_api_version&)` wins —
   it implements the version negotiation our free-function-based version
   did, through the Runtime member, resolving
   `vkEnumerateInstanceVersion` through `vkGetInstanceProcAddr` where our
   free function reads the already-dispatched global symbol. The two give
   the same answer for the `>= 1.3` maintenance4 gate in Device.cpp. Our
   free function `instance_api_version()` is retained (it feeds that gate;
   see item 7 for its corrected comment).
9. **`backends/vulkan/runtime/vk_api/Shader.h`** (auto-merge, convergent).
   Both sides added the identical `VULKAN_MEMORY_MODEL` /
   `VULKAN_MEMORY_MODEL_DEVICE_SCOPE` capability entries; merged file equals
   both parents. Dropped out of the three-dot diff (identical to upstream).
10. **`backends/vulkan_shared/runtime/SharedVulkanDevice.h`** (auto-merge).
    Upstream (arm shared-device work) already carries the
    `vulkan_memory_model` / `vulkan_memory_model_device_scope` feature fields
    we had added; the merged duplicate pair was deduplicated and the final
    file is byte-identical to upstream, per the spec's "take upstream". Also
    dropped out of the three-dot diff. Checked that no code positionally
    aggregate-initializes `SharedVulkanDeviceFeatures` (only value-init
    `SharedVulkanDeviceFeatures{}` occurs), so the field reorder is safe.
11. **`backends/vulkan/test/ops/benchmark_v2/framework/ShaderBenchmark.cpp`**
    (auto-merge). Upstream's timing core wins: the manual serialize barrier of
    the repeat loop is replaced by upstream's `vkapi::full_pipeline_barrier()`
    (change 945838a161/899768f04d lineage). Our framework additions stay.
12. **`backends/vulkan/test/ops/benchmark_v2/framework/Timing.cpp`** (2
    conflicts). Both sides' sample declarations kept (our `route_samples`
    plus upstream's `barrier_samples`/`gap_samples`/`profiled_operator_us`/
    `order_violations`); upstream's extended `shader_breakdown_report(...)`
    call wins for the timing core; our route-interval reporting
    (`gpu_timestamp_route_us`) retained and adapted to upstream's renamed
    query fields (`start_ticks`/`end_ticks` became
    `previous_work_finish_ticks`/`shader_exec_finish_ticks`), preserving the
    same interval semantics (first dispatch's work start to last dispatch's
    execution end).
13. **`backends/vulkan/test/ops/benchmark_v2/README.md`** (conflict).
    Upstream's three-timestamp per-dispatch row wins; our "Route interval"
    row kept below it (the pass it documents survived in Timing.cpp).
14. **`backends/vulkan/test/test_vulkan_passes.py`** (auto-merge). Our
    convolution-constant-operand test classes on upstream's base; upstream's
    other pass-test changes kept.
15. **`backends/vulkan/test/vulkan_compute_api_test.cpp`** (auto-merge). Our
    3066 added lines (coopmat, tiled-conv2d and switch tests) on upstream's
    base; upstream's other test additions kept.

`conv2d_tiled.glsl/.yaml` needed **no** semantic merge: our branch never
modified them since the merge-base (the CLAMP_TAPS code the spec's fact list
attributes to our side predates the merge-base — `git diff
2efa9d0316..0eccc759fe` on those files is empty), so the merge took
upstream's tap pruning cleanly. Re-diff against both parents: the merged
files are identical to upstream, and the diff against our parent is exactly
upstream's change. Nothing of ours was dropped because there was nothing of
ours in them.

## b1x1 hook removal

Commit **`a5ce105484`**, gcommit-gated, trailer included, one file:
`backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2d.cpp`. It
removes the table-driven depthwise row-selection block our change 55add7937e
added (the `conv2d_dw_b1x1` lookup that set `b1x1` for `conv2d_dw_impl`);
the call reverts to the merge-base form without the override.

An earlier draft of this section called the removal dead code, narrowed to
the branch's target device. That was wrong: only the M51 depthwise rows were
parked. The table still carries **33 `conv2d_dw_b1x1` rows for four other
devices** — 0x8086/0xe20b ×3, 0x8086/0xe223 ×8, 0x1002/0x15bf ×4,
0x10de/0x2705 ×18 (fp16/fp32 depthwise shapes) — and the removed lookup was
their only consumer. With the switch on, those four devices dispatched the
1x1 output batch by table row on those 33 shapes; after the removal they
fall back to the default heuristic. **The removal is a switch-on behavior
change on four devices, not a dead-code deletion.** The rows, the generator
branch that emits them (`variant_of("b1x1")` → `conv2d_dw_b1x1` in
`gen_conv2d_coopmat_table.py`) and the API-test branch that accepts them are
untouched and now unreachable from routing (see Deviations).

`Conv2dDW.cpp`'s `b1x1_override` parameter was **not** removed: it is
upstream-owned code (present in the merge-base, zero diff between our branch
and upstream for that file), used by upstream's Mali heuristic
(`b1x1_override.value_or(graph.device_is_mali())`) and by the benchmark's
explicit depthwise routes (`DepthwiseRoutes.cpp` passes the route's tile
choice through it). Removing it would deviate from upstream and break those
callers; the spec's removal item is satisfied by deleting our hook.

## Host verification

All items below are green except the coopmat dispatch coverage called out in
item 5 — a host limitation recorded under Deviations against TASK step 4.

Environment notes: the host's Vulkan driver does not expose
VK_KHR_cooperative_matrix — no coopmat kernel can dispatch on this host at
all (verification item 5 and the
Deviations entry on host coverage; an earlier draft of this note wrongly
identified this host with the routing table's published AMD device ID, which
belongs to a different host). The host has no GTest package (the API-test
build reuses the earlier host-merge campaign's installed GTest — a configure
pointer, no repository change), and the installed `executorch` Python package
is stale (see Deviations), so the pytest suites ran with the repository's
parent directory first on the import path, which imports the merged tree.

1. **Backend build + shader generation** —
   `bash backends/vulkan/test/ops/benchmark_v2/build.sh` (CMake configure,
   build, install, then the bench sub-build), and as `cmake --build
   cmake-out ...` rebuilds after each follow-up code commit. Final (at the
   stage's last code commit): exit 0. Targets
   built include `vulkan_backend`, `vulkan_graph_runtime`, `executor_runner`,
   `etvk_ops_bench`, `vulkan_compute_api_test`; shader generation
   (`gen_vulkan_spv` via glslc) ran in-build. One upstream warning observed
   in upstream's own `Conv2dDirect.cpp` (control reaches end of non-void
   function) — file is byte-identical to upstream, not ours.
2. **Table generator test** — `pytest backends/vulkan/test/ops/benchmark_v2/
   operators/convolution/conv2d/cases/test_gen_conv2d_coopmat_table.py`:
   **25 passed**, exit 0.
3. **perf_model suites** (script-style tests, run directly as designed;
   pytest collection is not their entry point):
   `model_v2/test_model_v2.py` FAILS 0; `model_v2/test_eligible_v2.py`
   FAILS 0 (its data checks self-skip without the device environment
   variable); `model/test_model2.py` FAILS 0; `model/test_model_ext.py`
   FAILS 0. All exit 0.
4. **Pass tests** — `pytest backends/vulkan/test/test_vulkan_passes.py`:
   **70 passed** (about 7 minutes), exit 0.
5. **`vulkan_compute_api_test`** — built and run against the install tree,
   rebuilt with an explicit reinstall after the b1x1 removal and after the
   submodule sync (the first claimed re-run had used a stale install tree:
   `cmake --build cmake-out --target install` had not re-run after the
   `Conv2d.cpp` edit, and the earlier build predated the submodule checkout,
   so cpuinfo and neighbours had not recompiled). The commands that produced
   the final numbers, run in the existing tree:
   `CCACHE_DISABLE=1 cmake --build cmake-out --target install` (exit 0),
   `cmake --build cmake-out/backends/vulkan/test` (relinked), then the binary.
   Full run: **226 tests, 202 passed, 24 skipped, 0 failed**, exit 0. These
   numbers hold for the final tree state (re-run after the duplicate
   memory-model mask removal and again after each later code commit, most
   recently after `eec294e252`; identical counts each time).
   **Coopmat dispatch coverage on this host is zero**: the host's Vulkan
   driver, which does not expose VK_KHR_cooperative_matrix, skips every
   `conv2d_pw_coopmat`,
   `conv2d_im2col_coopmat`, direct-coopmat and coopmat-switch dispatch test —
   24 skips in the full run. The coopmat work's coverage here is the
   registry/table integrity checks (`conv2d_coopmat_switch_refuses_controls`,
   which validates every table row's variant against its precision's
   registry) plus the legacy tiled path (`conv2d_coopmat_switch_off`
   dispatches `conv2d_pw_tiled_bufw_half` etc. — it runs only in the run
   without the env var below). Against TASK step 4's "the tiled conv2d and
   coopmat cases must be in it and green": the tiled cases are green, the
   coopmat cases are present but skip; recorded as a host limitation under
   Deviations, not as green.
   Two filtered runs, same command, differing only in the env var:
   - Without: `--gtest_filter='*coopmat*:*im2col*:*tiled*'` — 41 ran,
     **18 passed**, 23 skipped, 0 failed.
   - With `ETVK_CONV2D_COOPMAT=1` — 41 ran, **17 passed**, 24 skipped,
     0 failed, exit 0 (the switch-off test moves to the skipped set here
     because the variable forces the coopmat dispatch path).
6. **Table provenance** — fallback path taken (structural check), not full
   regeneration. Why: the generator's regeneration needs the saved
   confirmation sessions (`session.json` + `coopmat-properties.json` per
   session), and no such data exists in the local campaign session areas —
   the campaign work mount holds only argus traces, build trees and ccache;
   the artifacts run directories hold reports, not sessions. (The table's
   own provenance comment already records that the M51 rows were appended by
   hand from stage-4 timing sessions "not saved in the generator's
   confirmation format".) Structural check performed and green: the declared
   array size 3034 equals the parsed row count; per vendor/device/precision:
   0x1002:0x15bf fp16 215 / fp32 179 / int8 211, 0x10de:0x2705 fp16 216 /
   fp32 259 / int8 242, 0x144d:0x5600200 fp16 **236** (the M51 rows; matches
   the campaign record's "236 rows" and the provenance comment), 0x8086:0xe20b
   fp16 246 / fp32 247 / int8 247, 0x8086:0xe223 fp16 246 / fp32 248 / int8
   242; zero duplicate configurations; and the table test (item 2) plus the
   API test's registry validation (item 5) pass on the merged tree.
7. **Publication greps** — the merge touched no `sarc/` file (`git diff
   0eccc759fe 8252895380 --stat -- sarc/` is empty), so the post-merge
   `sarc/` tree is exactly the published tree; re-running both campaign
   greps over it finds only the pre-existing published content. Every
   commit created in this stage passed the gcommit gate (both grep patterns
   and litguard; no flagged literals, no acks needed). The merge
   commit's message is short and neutral and trips neither pattern.

## Three-dot file list vs the new base

**169 files** (`git diff --name-only upstream/main...HEAD`): 167 code/config
files, all under `backends/vulkan/`, plus the two documents committed with
this record (`sarc/conv2d-wmma/SPEC-FRESHSTART.md`,
`sarc/conv2d-wmma/MERGE-W1.md`). The pre-merge code surface was 169; the two
files that dropped out are `vk_api/Shader.h` and
`vulkan_shared/runtime/SharedVulkanDevice.h`, because both sides had made
identical (convergent) changes, so the merged files are byte-identical to
upstream and no longer count as our surface. The b1x1-hook removal and the
later review-fix commits changed no file-list membership (`Conv2d.cpp` still
differs from upstream through the rest of the conv2d work; `Adapter.cpp` and
`Runtime.h` keep our other increments). So the code count is 169 − 2
convergent, within the
spec's "169 ± the b1x1-hook removal" expectation once the convergence is
accounted for.

## Deviations and their reasons

1. **Merge commit alone does not compile.** Both sides of the merge added
   the identical `Adapter::max_compute_shared_memory_size()` accessor at
   different positions; the auto-merge kept both and the build broke only at
   that point (the duplicate is a valid merge textually). Because the task
   forbids history rewrite, the dedup could not be folded into the merge
   commit; it is the immediately following commit `147448d939` ("vulkan: drop
   a duplicate adapter limit query added by the merge"), gcommit-gated, one
   file. The branch tip (merge + fixup) is the state all verification ran
   against. Two more convergent duplicates (SharedVulkanDevice.h fields,
   Device.h member) were caught by review before the merge commit and are
   part of it. A fourth one — the duplicated vulkanMemoryModel masking block
   in Adapter.cpp's `shared_physical_device` — was **not** caught by the
   merge review despite an early draft of this record claiming so; review of
   the finished stage found it still present and it was removed in the
   follow-up commit `2ab582abd4` (see the Adapter.cpp resolution item).
2. **conv2d_tiled.glsl/.yaml semantic merge not needed** (see the
   resolutions section): our branch never touched those files since the
   merge-base; the spec's instruction presumed our side had tile changes
   there, which the history does not show.
3. **Conv2dDW.cpp `b1x1_override` plumbing kept** — upstream-owned code used
   by the Mali heuristic and the benchmark routes. Our hook in Conv2d.cpp
   was removed per the owner's decision, but it was not dead code on four
   other devices; see the b1x1 section and Deviations item 11.
4. **Python environment**: the installed `executorch` package predates the
   campaign (version 1.4.1+a7b1dba; it lacks `unwrap_identity_repeat`,
   breaking imports that reach `backends/vulkan/__init__.py`). The
   environment change made during this stage and still in place: setuptools
   in the user site was upgraded to 84.2.1 to teach the classifier DB the
   new `Python :: 3.15` trove entry upstream added (the session log does not
   record the previously effective version number; the system site carries
   59.6.0). Not reverted; the owner decides whether it stays. The upgrade
   was not sufficient: the sanctioned `pip install -e .
   --no-build-isolation` still fails because pip's dependency resolution
   fails on upstream's torchao pin, which no available index satisfies, so
   the installed `executorch` remains the stale 1.4.1+a7b1dba. The suites
   were therefore run with the repository's parent directory first on the
   import path, which imports the merged tree — the code under test is the
   merged code. No repository file was changed for this.
5. **GTest**: the API-test CMake needs `find_package(GTest)`; the host has
   none installed, so the build points at the earlier host-merge campaign's
   installed GTest via `GTest_DIR`. Configure-time pointer only.
6. **Submodules**: the merge took upstream's pointers for mlx, llama.cpp,
   XNNPACK, cpuinfo and ao (our side had not moved them since the
   merge-base); with `submodule.recurse` configured the working trees were
   synced to the merge commit afterwards (checkout only, no commits, no
   push).
7. **Spec fact corrections** (recorded, no action): upstream's vulkan diff
   since the merge-base is 131 files, not 22; the intersection is still the
   predicted 15.
8. **Host limitation against TASK step 4**: the step requires the tiled
   conv2d and coopmat cases in `vulkan_compute_api_test` to be "in it and
   green". On this host they are in it, but the coopmat dispatch cases skip:
   the host's Vulkan driver does not expose
   VK_KHR_cooperative_matrix, so no coopmat kernel can dispatch here
   at all — every `conv2d_pw_coopmat`, `conv2d_im2col_coopmat`,
   direct-coopmat and coopmat-switch dispatch test is skipped (24 in the
   full run). What does run green here: the legacy tiled path and the
   registry/table integrity checks. Full coopmat dispatch coverage needs a
   host or board with a coopmat-capable driver — the W2 board re-validation
   covers the dispatch side. Not counted as green; the verification item
   says so plainly.
9. **Stale install tree in the first post-removal re-run**: the API-test
   binary first re-run after the b1x1 removal had been relinked against an
   install tree that predated both the `Conv2d.cpp` edit and the submodule
   sync (`cmake --build cmake-out --target install` had not been re-run, so
   `libvulkan_graph_runtime.a` in `cmake-out/lib` was stale, and cpuinfo and
   its neighbours had not recompiled against the merged submodule
   pointers). The final numbers were therefore re-produced with an explicit
   reinstall: `CCACHE_DISABLE=1 cmake --build cmake-out --target install`
   (exit 0), `cmake --build cmake-out/backends/vulkan/test` (relinked),
   then the full binary — 226 tests, 202 passed, 24 skipped, 0 failed,
   exit 0, identical to the stale-binary run, so the earlier conclusion
   held; the record now states which build the numbers come from
   (verification item 5).
10. **Host identifiers remain in branch history**: the earlier review-round
   commit `0ddcfd1cb6` still contains, in its copy of this record, the
   campaign host's GPU model and driver identifiers that the tip's copy
   omits (they were introduced there before the committed-text rule was
   applied to this record and removed in `635b702a95`). Removing them from
   history needs a history rewrite, which this task forbids. Before any
   push of this branch, the owner must decide whether to squash or rewrite
   that commit, or accept the text as it is.
11. **The b1x1 hook was not dead code, and earlier claims were wrong**: the
   spec's step-3 premise ("the parked rows are already out of the table;
   the hook is dead code") and commit `a5ce105484`'s message ("the routing
   table no longer carries the depthwise rows this lookup dispatched") are
   both inaccurate. 33 `conv2d_dw_b1x1` rows for four devices remain in the
   table (0x8086/0xe20b ×3, 0x8086/0xe223 ×8, 0x1002/0x15bf ×4,
   0x10de/0x2705 ×18, fp16/fp32 depthwise shapes), and the removed lookup
   was their only consumer, so its removal changed switch-on dispatch for
   those shapes (see the b1x1 section). The commit message cannot be
   corrected without amending, which this task forbids. The orphaned rows,
   the generator branch and the test branch are left untouched; the owner's
   options: (a) accept the removal, then drop the orphaned rows, generator
   branch and test branch in a later commit; (b) revert `a5ce105484` (a
   new commit, not a rewrite); (c) keep things as they are.

## Branch state at the end of W1

Code state (what verification ran against; final tip is a doc commit below):

- `eec294e252` vulkan: state the loader-version function's return plainly
- `7d6a43911d` vulkan: describe the loader-version free function accurately
- `2ab582abd4` vulkan: drop our duplicate shared-device memory-model mask
- `a5ce105484` conv2d: remove the depthwise row-selection hook
- `147448d939` vulkan: drop a duplicate adapter limit query added by the merge
- `8252895380` Merge upstream/main (parents `0eccc759fe`, `403ec74882`)
- `0eccc759fe` (pre-merge tip, unchanged)

The review-fix commits (`2ab582abd4`, `7d6a43911d`, `eec294e252`) were
added when the stage's reviews found the still-duplicated masking block and
the false free-function comment; all gcommit-gated with the trailer. The specification and
this record were committed to the branch in follow-up doc commits made after
this file was first written; the latest doc commit is always the branch tip,
so its hash does not appear in a fixed list.

No push performed; no PR touched. W2 (board re-validation of the 236 rows
against the new stock baseline) and W3 (PR work) are out of scope here.

