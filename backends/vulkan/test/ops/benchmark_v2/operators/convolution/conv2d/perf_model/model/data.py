"""Labels, paths and the shipped table of the kit.

A layer is named by its label "KHxKW sSHxSW pPHxPW dDHxDW CIN-COUT HxW". As a GEMM: M = output pixels, N = output
channels, K = CIN x KH x KW.

Paths: the kit lives in the repository, so the shader yaml and the selection table are found relative to this file.
Measurement records are not in the repository; they are read from and written to the directory PERF_MODEL_WORK
(default: <kit>/work). The device's parameter files are <kit>/params/*-<PERF_MODEL_DEVICE>.json (default 780m), or those of
the directory PERF_MODEL_PARAMS when it is set (local, uncommitted parameter files such as v2's).
"""
import os
import re
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
DEVICE = os.environ.get("PERF_MODEL_DEVICE", "780m")
OUT = Path(os.environ.get("PERF_MODEL_WORK", KIT / "work"))
HW = Path(os.environ.get("PERF_MODEL_PARAMS") or KIT / "params")   # PERF_MODEL_PARAMS: a local parameter directory (v2 records)
WT = Path(os.environ.get("PERF_MODEL_REPO") or (KIT.parents[8] if len(KIT.parents) > 8 else KIT))
TABLE = WT / "backends/vulkan/runtime/graph/ops/impl/convolution/conv2d/Conv2dCoopmatTable.h"
YAML = WT / "backends/vulkan/runtime/graph/ops/glsl/convolution/conv2d/conv2d_pw_coopmat.yaml"

NOT_ROUTABLE = ("_diag_once", "_dlprobe", "_dlctl", "_simt")
LABEL = re.compile(r"^(\d+)x(\d+) s(\d+)x(\d+) p(\d+)x(\d+) d(\d+)x(\d+) (\d+)-(\d+) (\d+)x(\d+)$")


def parse_label(label):
    """Shape of a survey label "KHxKW sSHxSW pPHxPW dDHxDW CIN-COUT HxW"."""
    m = LABEL.match(label)
    if m is None:
        raise ValueError(f"not a survey label: {label}")
    kh, kw, sh, sw, ph, pw, dh, dw, cin, cout, h, w = map(int, m.groups())
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return {"label": label, "kh": kh, "kw": kw, "sh": sh, "sw": sw, "ph": ph, "pw": pw, "dh": dh, "dw": dw,
            "cin": cin, "cout": cout, "h": h, "w": w, "oh": oh, "ow": ow,
            "M": oh * ow, "N": cout, "K": cin * kh * kw}


def label_of(shape):
    return (f"{shape['kh']}x{shape['kw']} s{shape['sh']}x{shape['sw']} p{shape['ph']}x{shape['pw']} "
            f"d{shape['dh']}x{shape['dw']} {shape['cin']}-{shape['cout']} {shape['h']}x{shape['w']}")


def routable(arm):
    return arm not in ("auto", "A'") and not any(t in arm for t in NOT_ROUTABLE)


def table_rows():
    """Shipped 780M FP16 rows: {label: short variant}."""
    rows = {}
    lines = TABLE.read_text().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r'\s+\{0x1002, 0x15bf, "fp16", .*, "(\S+)"\},', ln)
        if m:
            label = lines[i - 1].split(": ", 1)[1].rsplit(",", 1)[0]
            rows[label] = m.group(1).removeprefix("conv2d_pw_coopmat_").removesuffix("_half")
    return rows
