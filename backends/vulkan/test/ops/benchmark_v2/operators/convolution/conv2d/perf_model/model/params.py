"""Device parameters (params/hw-params-<device>.json), read by id. The observations file of the first model is optional
and not in the kit.

Every number the model uses is taken here from the files; nothing is typed. `Params.used` records which entry ids
were read, so the report can list them.
"""
import json
from pathlib import Path


class Params:
    def __init__(self, params_path, observations_path=None):
        self.path = Path(params_path)
        d = json.loads(self.path.read_text())
        self.doc = d
        self.e = {x["id"]: x for x in d["entries"]}
        self.handoff = d.get("model_handoff", {})
        self.static_facts = {x["id"]: x for x in d.get("static_facts", [])}
        self.unavailable = {x["id"]: x for x in d.get("unavailable", [])}
        self.obs = {}
        if observations_path:
            o = json.loads(Path(observations_path).read_text())
            self.obs = {x["id"]: x for x in o["entries"]}
        self.used = set()

    def v(self, pid):
        self.used.add(pid)
        return self.e[pid]["value"]

    def o(self, oid):
        self.used.add("obs:" + oid)
        return self.obs[oid]["value"]

    def has(self, pid):
        return pid in self.e

    # P1/P2: device-wide matrix rates (TFLOP/s).
    def p2_points(self, acc):
        pts = []
        for r in (1, 2, 4, 8):
            pid = f"P2.{acc}acc.reuse{r}"
            if pid in self.e:
                pts.append((r, self.v(pid)))
        return pts

    # P3: measured points {(wg, vgprs, lds): (value, id)}.
    def p3_points(self):
        out = {}
        for pid, x in self.e.items():
            if pid.startswith("P3.") and "wg" in x and "vgprs" in x and "lds_bytes" in x:
                out[(x["wg"], x["vgprs"], x["lds_bytes"])] = (x["value"], pid)
        return out

    def p11(self, name):
        return self.v(f"P11.{name}")

    def p10_entries(self):
        return [x for pid, x in self.e.items() if pid.startswith("P10.")]


def default():
    import data
    return Params(data.HW / f"hw-params-{data.DEVICE}.json")
