"""Trusted fixture locations and lazy numerical reference imports."""
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace


def kernel_rows(run, index):
    suite, rows = index.parent, json.loads(index.read_text())
    for row in rows:
        binary = Path(row["input"])
        source = run / "mx-gemmini/npu-exploration/baremetal/mxgemmini"
        row["source"] = source / "src" / f"{binary.name}.c"
        row["data"] = source / "data" / f"mx_ladder_{binary.name}.h"
        row["input"] = run / "mx-gemmini/build/mx_rocket" / binary.name
        row["lift"] = suite / row["lift"]
    return rows


def builder():
    from . import cases

    return cases.mx_gemmini


def provide():

    return SimpleNamespace(
        python_path=".",
        fixtures=kernel_rows,
        operands=lambda: import_module("mx_gemmini_support.merlin_operands"),
        upstream=lambda: import_module("mx_gemmini_support.mxquant_source"),
        block=lambda: import_module("mx_gemmini_support.torchao_block"),
        quantizer=lambda: import_module("mxq.block.mxgemmini"),
        tiles={kind: "mx_gemmini_support.tile_reference"
               for kind in ("mxq_mxfp8", "mxq_mxfp4", "mxq_mxfp6_lut")},
    )
