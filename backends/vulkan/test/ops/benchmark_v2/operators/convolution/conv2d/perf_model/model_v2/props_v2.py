#!/usr/bin/env python3
"""props_v2.py FORMS_JSON CO_DIR RES_SUMMARY OUT_DIR: the v2 form properties and capacities of a device, from the yaml, the
compile statistics of the forms and the residency probe (780M port).

FORMS_JSON  {"modelled": [form, ...]} (the forms v2 prices on the device)
CO_DIR      compile captures: CO_DIR/<build>/<tag>/{result.json, dump.txt.gz} (RADV_DEBUG=shaders,shaderstats, validation-only
            run of one layer per form), INDEX = CO_DIR/../index.json [{"tag", "arm", "label"}]; build "plain" gives the
            properties, build "prof" is compared with it (instrumentation must not change VGPRs or shared memory)
RES_SUMMARY res_decode.py summary.json of the probe on the same tags (peak resident work groups per process)
OUT_DIR     writes form-props-<device>.json ({"props": {form: derived + options + "aco"}}), capacity-by-form.json ({form: groups},
            the largest peak over the probe's processes) and props-check.json (plain against prof statistics, probe spread)

Options kept beside static_props.derived(): tap_uniform (_tu), tap_item (_ti), b_t (_bt), w16, bcm, img_input, direct."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import data  # noqa: E402
import static_props as sp  # noqa: E402

OPTS = {"tap_uniform": "TAP_UNIFORM", "tap_item": "TAP_ITEM", "b_t": "B_T", "w16": "W16", "bcm": "BCM", "img_input": "IMG_INPUT",
        "direct": "DIRECT"}


def derived_v2(sw):
    d = sp.derived(sw)
    d.update({k: sw.get(v) is True for k, v in OPTS.items()})
    return d


def main(forms_json, co_dir, res_summary, out_dir):
    forms = json.loads(Path(forms_json).read_text())["modelled"]
    co = Path(co_dir)
    index = {x["tag"]: x for x in json.loads((co.parent / "index.json").read_text())}
    by_arm = {x["arm"]: x for x in index.values()}
    variants = sp.yaml_variants()
    res = json.loads(Path(res_summary).read_text())
    props, caps, check = {}, {}, {"vgpr_lds_equal": 0, "differ": [], "no_stats": [], "probe": {}, "res_vgpr_lds_equal": 0, "res_differ": []}
    for arm in forms:
        x = by_arm[arm]
        st = {}
        for b in ("plain", "prof", "res"):
            f = co / b / x["tag"] / "dump.txt.gz"
            found = sp.parse_dump(f) if f.exists() else []
            st[b] = found[0] if len(found) == 1 else None
        p = {"arm": arm, **derived_v2(variants[arm])}
        if st["plain"]:
            p["aco"] = {**st["plain"], "fallback_layer": x["label"], "layers": [x["label"]]}
        else:
            p["aco"] = None
            check["no_stats"].append(arm)
        if st["plain"] and st["prof"]:
            same = (st["plain"]["vgprs"], st["plain"]["lds"]) == (st["prof"]["vgprs"], st["prof"]["lds"])
            check["vgpr_lds_equal"] += same
            if not same:
                check["differ"].append({"arm": arm, "plain": [st["plain"]["vgprs"], st["plain"]["lds"]], "prof": [st["prof"]["vgprs"], st["prof"]["lds"]]})
        if st["plain"] and st["res"]:  # the residency probe's binary: its capacity holds for the plain build only if they match
            same = (st["plain"]["vgprs"], st["plain"]["lds"]) == (st["res"]["vgprs"], st["res"]["lds"])
            check["res_vgpr_lds_equal"] += same
            if not same:
                check["res_differ"].append({"arm": arm, "plain": [st["plain"]["vgprs"], st["plain"]["lds"]], "res": [st["res"]["vgprs"], st["res"]["lds"]]})
        r = res.get(x["tag"])
        if r:
            caps[arm] = max(q["peak_resident"] for q in r["runs"])
            check["probe"][arm] = {"peaks": [q["peak_resident"] for q in r["runs"]], "work_groups": r["work_groups"]}
        props[arm] = p
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"form-props-{data.DEVICE}.json").write_text(json.dumps({"source": [forms_json, co_dir], "props": props}, indent=1) + "\n")
    (out / "capacity-by-form.json").write_text(json.dumps(caps, indent=1) + "\n")
    (out / "props-check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(len(props), "forms;", sum(1 for p in props.values() if p["aco"]), "with statistics;", len(caps), "capacities;",
          check["vgpr_lds_equal"], "plain = prof VGPRs and LDS;", len(check["differ"]), "differ;", check["res_vgpr_lds_equal"],
          "plain = res;", len(check["res_differ"]), "differ")


if __name__ == "__main__":
    main(*sys.argv[1:5])
