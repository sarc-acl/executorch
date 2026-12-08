# Tasks

Spec-only change (owner order 2026-12-08: "现在立 spec、以后打"). No task here is
executed by this change; they are the frozen execution plan for the follow-on board
window. Do not check any box until that window opens with owner approval.

## 1. Evidence assembly (host, no board)

- [ ] 1.1 Enumerate the 32 per-layer-measured shapes with their forced-arm records and
      frozen v2 shortlists; classify each as coopmat-favored / stock-favored.
- [ ] 1.2 For each shape, list the row-rule evidence items already on file (stock price
      provenance, gate result, A/A band) and the items missing.
- [ ] 1.3 Produce the confirm-session plan (which shapes need board time, which arms,
      estimated session count) — the per-layer board measurements are NOT re-run.

## 2. Board confirm sessions

- [ ] 2.1 Run the confirm sessions per the plan: missing gates, A/A bands, variant
      confirmations; untimed mechanism evidence (argus before/after) for every arm
      intended for adoption.
- [ ] 2.2 Apply the row rule; record promoted / not-promoted per shape with the deciding
      clause.

## 3. Table landing

- [ ] 3.1 Add the passing rows to `Conv2dCoopmatTable.h`; build and run the table
      self-test / regression over the existing 235-row coverage (no existing row may
      change).
- [ ] 3.2 Commit via the campaign's commit gate (gcommit.sh, AI trailer); owner pushes.

## 4. Whole-network re-measurement

- [ ] 4.1 Re-run the wn protocol (`WN-RESULTS.md`) on the units whose shapes gained
      rows; verify on-arm coopmat dispatch counts first, then score the ratios against
      the frozen bound intervals.
- [ ] 4.2 Record measured outcomes (validated / measured-with-discrepancy / still-flat)
      per unit; update the whole-network categories with mechanism attribution.
- [ ] 4.3 Update the study report's Meta section (and its Chinese edition) with the
      measured whole-network outcomes.

## 5. Policy record

- [ ] 5.1 Write the promotion-trade-off record: per-shape exact matching vs predictive
      routing vs family predicates, with accuracy/safety implications; file as
      owner-decision items.
