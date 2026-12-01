#!/usr/bin/env python3
"""phase_cases.py PAIRS_JSON NAME: the benchmark cases of every calibration pair of PAIRS_JSON
({"pairs": [{"tag", "arm", "label"}]}, for example design/calib-pairs-780m.json), into WORK/phases/NAME/cases/:
  <tag>-arm.json    one run, no warm-up: the validation-only run of the unmodified kernel (reference output), and the
                    case of the residency probe;
  <tag>-timed.json  one timed run (warmup_runs 20, max_dispatches 2000): the timed run of the phase-clock kernel, whose
                    last timed invocation is copied out (ET_VK_POST_VALIDATE);
  <tag>-plain.json  five timed runs (warmup_runs 20, max_dispatches 2000): the validated timing of the unmodified
                    kernel next to it (the conversion from cycles to device time);
  co/<i>.json + index.json: the same cases for compile-only captures (RADV compile statistics; 780M only)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import cases, data  # noqa: E402
pairs = json.loads(Path(sys.argv[1]).read_text())["pairs"]; dest = data.OUT / "phases" / sys.argv[2] / "cases"; (dest / "co").mkdir(parents=True, exist_ok=True)
index = []
for i, p in enumerate(pairs):
    c = cases.case(data.parse_label(p["label"]), p["arm"], f"{p['tag']} {p['label']} {p['arm']}", benchmark_runs=1, target_ms=1, warmup_runs=0)
    (dest / f"{p['tag']}-arm.json").write_text(json.dumps([c], indent=1) + "\n")
    for kind, runs in (("timed", 1), ("plain", 5)):
        t = cases.case(data.parse_label(p["label"]), p["arm"], f"{p['tag']} {p['label']} {p['arm']}", benchmark_runs=runs)
        t["warmup_runs"] = 20; t["max_dispatches"] = 2000
        (dest / f"{p['tag']}-{kind}.json").write_text(json.dumps([t], indent=1) + "\n")
    (dest / "co" / f"{i}.json").write_text(json.dumps([c], indent=1) + "\n")
    index.append({"i": i, "tag": p["tag"], "arm": p["arm"], "label": p["label"]})
(dest / "co/index.json").write_text(json.dumps(index, indent=1) + "\n")
print(len(pairs), "cases")
