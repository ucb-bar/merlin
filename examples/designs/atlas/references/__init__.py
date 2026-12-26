"""Trusted fixture locations and lazy numerical reference imports."""
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace


def kernel_rows(run, index):
    suite, rows = index.parent, json.loads(index.read_text())
    for row in rows:
        binary = Path(row["input"])
        row["source"] = suite / "assembly" / binary.with_suffix(".S").name
        row["input"] = suite / "words" / binary.name
        row["lift"] = suite / row["lift"]
    return rows


def builder():
    from . import cases

    return cases.atlas


def provide():

    return SimpleNamespace(
        source_modules=("atlas_mlir_native.tile_reference",),
        python_path="python",
        fixtures=kernel_rows,
        calibrated=lambda: import_module("atlas_mlir_native.mxu1_capture"),
        seeded_kind="atlas_anchored_fp8_bf16",
        tiles={"ordered_fp8_bf16": "atlas_mlir_native.tile_reference",
               "atlas_anchored_fp8_bf16": "atlas_mlir_native.tile_reference"},
    )
