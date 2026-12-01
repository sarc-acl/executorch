#!/usr/bin/env python3
"""aco_classes.py: compile statistics and instruction classes of the convolution kernel in a RADV_DEBUG=shaders,
shaderstats dump (CM's co_stats_remote.sh output, <i>.dump.gz). The kernel is the compute shader whose workgroup size
is [wg, 1, 1] of the form; among those the ones with v_wmma when there are any (CM's static_props.parse_dump), else
(SIMT twins) the one with the most instructions. Classes are counted in the ACO disassembly of that shader."""
import gzip
import re

CLASSES = {
    "v_wmma": r"\bv_wmma\w*", "scalar_fma": r"\bv_(?:pk_)?fma\w*|\bv_fmac\w*|\bv_dot2\w*|\bv_pk_mul\w*|\bv_mul_f16\w*",
    "ds_load": r"\bds_(?:load|read)\w*", "ds_store": r"\bds_(?:store|write)\w*", "image_load": r"\bimage_(?:load|sample)\w*",
    "buffer_load": r"\b(?:buffer|global)_load\w*", "image_store": r"\bimage_store\w*", "s_barrier": r"\bs_barrier\b",
    "s_waitcnt": r"\bs_waitcnt\w*", "v_cvt": r"\bv_cvt\w*",
}


def listings(path):
    """Every compute shader of the dump with its statistics and instruction classes (no selection)."""
    return parse(path, None, all_=True)


def parse(path, wg=None, all_=False):
    text = gzip.open(path, "rt", errors="replace").read() if str(path).endswith(".gz") else open(path).read()
    parts = text.split("*** SHADER STATS ***")
    found = []
    for i in range(1, len(parts)):
        listing = parts[i - 1].split("********************")[-1] if i > 1 else parts[i - 1]
        stats = dict(re.findall(r"^([A-Za-z][A-Za-z /]+): (\d+)$", parts[i].split("********************")[0], re.M))
        w = re.findall(r"workgroup_size: ([\d, ]+)", listing)
        wgs = [int(x) for x in w[-1].split(",")] if w else None
        if "VGPRs" not in stats:
            continue
        rec = {"vgprs": int(stats["VGPRs"]), "spilled_vgprs": int(stats.get("Spilled VGPRs", 0)), "lds": int(stats["LDS size"]),
               "aco_waves": int(stats["Subgroups per SIMD"]), "sgprs": int(stats["SGPRs"]), "instructions": int(stats["Instructions"]),
               "wg": wgs, "classes": {k: len(re.findall(p, listing)) for k, p in CLASSES.items()}}
        found.append(rec)
    # The convolution kernel is one-dimensional ([wg, 1, 1]); the weight repack of the _dg route has the same invocation
    # count in a 4 x 16 grid and more instructions than some kernels, so the shape is compared, not the product.
    if all_:
        return found
    cand = [r for r in found if wg is None or r["wg"] == [wg, 1, 1]]
    if any(r["classes"]["v_wmma"] for r in cand):
        cand = [r for r in cand if r["classes"]["v_wmma"]]
    return max(cand, key=lambda r: r["instructions"]) if cand else None


if __name__ == "__main__":
    import json, sys
    print(json.dumps(parse(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None), indent=1))


def disasm(path, wg):
    """The disassembly lines (the `disasm:` block) of the shader parse(path, wg) selects."""
    text = gzip.open(path, "rt", errors="replace").read() if str(path).endswith(".gz") else open(path).read()
    parts = text.split("*** SHADER STATS ***")
    want = parse(path, wg)
    for i in range(1, len(parts)):
        listing = parts[i - 1].split("********************")[-1] if i > 1 else parts[i - 1]
        stats = dict(re.findall(r"^([A-Za-z][A-Za-z /]+): (\d+)$", parts[i].split("********************")[0], re.M))
        w = re.findall(r"workgroup_size: ([\d, ]+)", listing)
        if w and [int(x) for x in w[-1].split(",")] == want["wg"] and int(stats.get("Instructions", -1)) == want["instructions"] \
                and int(stats.get("VGPRs", -1)) == want["vgprs"] and "disasm:" in listing:
            return [l.strip() for l in listing.split("disasm:", 1)[1].splitlines() if l.strip()]
    return None
