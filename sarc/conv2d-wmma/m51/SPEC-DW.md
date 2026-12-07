# M51 depthwise b1x1 routing rows: specification delta

**Status: PARKED 2026-12-07 (owner decision).** The landed rows were reverted from the
routing table — the manager wants only WMMA-related changes in this PR, and the depthwise
b1x1 variant carries no matrix instructions. The spec and the section 22 record stay as the
measurement evidence; re-applying the reverted rows (and nothing else) re-enables the
routing.

Extends the conv2d-wmma campaign. Every rule of `perf-model/SPEC-PM4.md` and `../THRESHOLDS.md` applies
unless this file changes it. Survey evidence: RESULTS §20.2 records of 2026-12-06 (the local survey file
holds the absolute numbers; only ratios and shapes appear in committed text).

## Purpose
The depthwise 3x3/5x5 stride-1 layers of MobileNetV2 and MobileNetV3 run on the default 4x2 output tile
(`auto` = `b4x2` on every surveyed shape). The same shader's 1x1 output batch (`conv2d_dw_b1x1`) is
faster on 8 of the 10 surveyed shapes (down to 0.42x of the time on the two largest-share shapes). The
table mechanism already exists (`Conv2d.cpp`, depthwise branch, under the same switch); the M51 has no
`conv2d_dw_b1x1` row. This campaign adds M51 rows where the confirm protocol says they win, gated and
model-checked like every PM4 row. No shader, kernel or yaml change is in scope.

## Scope
- All 19 distinct depthwise shapes of MobileNetV2 and MobileNetV3 (11 stride-1, 8 stride-2; 10 surveyed, 9 new
  to the bench), FP16, ungrouped-family rules as the depthwise path itself enforces (groups = channels). The
  stride-2 shapes were timed as arms and tie (one kernel); rows can land only on the stride-1 shapes.
- Stride-2 depthwise is out: the path has one kernel and no alternative arm.
- SE fusion, the classifier linear, INT8, and any new kernel are out of scope.

## Protocol
- Confirm sessions: the PM4/PM4e protocol as written (stock arms + candidate arm `b1x1` and the current
  default `b4x2`; five interleaved rotated rounds, validation once, 20 warm-ups, route p50, thermal early
  abort, cool-down before every session, driver and pins checked before every round).
- Row rule: unchanged — a row lands only if the `b1x1` arm's slowest run beats every stock run of its
  session; a tie never changes anything (there is no existing M51 dw row, so a tie means no row).
- Shapes whose survey spread exceeded 5 % (7x7 and 14x14 planes) are confirmed with two sessions on
  different board thermal states, both valid, before their row is considered.
- Gate: every landed row arm, 10/10, bias and fused residual, full and reduced grids, as in PM4.
- Build, routing check (switch on dispatches `conv2d_dw_b1x1_*`, off dispatches the 4x2 tiles), and the
  whole-network prediction before any model run, all as in PM4.
- Model check by §12.8 after 10 minutes of idle: **MobileNetV2 and MobileNetV3 first** (the only two
  networks the rows can touch, with dl3 if it has matching depthwise shapes), then the other networks of
  §20 as a regression set, cut in reverse order if short of time, never MV2/MV3. A network slower beyond
  its band withdraws its rows; rebuild and re-check once.
- The unexplained in-network difference of the 960-960 7x7 layer (RESULTS §20 records it slower with the
  switch on; bench ratios disagree) is recorded in RESULTS, not resolved by this campaign; its row is
  decided by the confirm protocol and the model check like any other.

## Publication
Unchanged: relative ratios, shapes and variant names only; every commit passes the two campaign greps;
fitted or absolute numbers stay in the local record. AI-assisted commits carry the trailer line
(`Co-Authored-By: AI (OpenCode) <noreply@ai-generated>`), one line, after a blank line.

## Success
- Rows landed by the rule for every shape where `b1x1` wins, gated 10/10, routed, and MV2/MV3 faster
  with the switch on beyond their bands; or the shapes that do not win recorded as such.
- The indicative gain of the survey (about 8 % of MV2's switch-on GPU time, about 1.4 % of MV3's,
  UNVERIFIED) is replaced by a measured whole-network figure.
