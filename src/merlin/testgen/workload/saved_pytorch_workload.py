"""A model2MLIR workload entry for a prepared corpus of saved CPU exports."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from m2m.workload import Program
from safetensors.torch import load_file


def build(params, *, seed):
    """Model2MLIR entry point for the complete saved workload."""
    return load_programs(Path(__file__).resolve().parent)


def load_programs(root, *, program=None):
    """Bind the recorded tensors to the saved PyTorch exports selected for replay."""
    manifest = json.loads((root / "bundle.json").read_text())
    if any((row.get("quantization") or {}).get("int8_conversions") for row in manifest["programs"]):
        from torch.ao.quantization.fx import _decomposed  # noqa: F401 - registers serialized PT2E operators
    if any(any(op.startswith("m2m_float.") for op in row.get("aten_ops", ())) for row in manifest["programs"]):
        from m2m.ir import float_storage  # noqa: F401 - registers serialized floating code conversions
    if (reference := root / "pytorch-reference.json").is_file():
        recipe = json.loads((root / "recipe.json").read_text())
        model = json.loads(reference.read_text())
        references = model.get("contracts", [model])
        if any(item["kind"] in ("mxq_mxfp8", "mxq_mxfp4", "mxq_mxfp6_lut") for item in references):
            from merlin.testgen.quantization.mxquant import PACKAGE_SHA256, REVISION, load_reference

            pin = model.get("upstream", {})
            if pin.get("revision") != REVISION or pin.get("mxq_tree_sha256") != PACKAGE_SHA256:
                raise ValueError("the saved reference does not select the pinned MXQuant package")
            load_reference(root.parent / "upstream" / "mxq")
        source = root / "pytorch_tile_reference.py"
        digest = sha256(source.read_bytes()).hexdigest()
        if "source_sha256" in model and model["source_sha256"] != digest:
            raise ValueError("the bundled tile reference differs from its source pin")
        from merlin.compiler.interface.tiles import recipe_members
        from merlin.testgen.workload import tile_references

        for member, reference in zip(recipe_members(recipe), references, strict=True):
            if "contracts" in model and reference.get("mapping") != member["mapping"]:
                raise ValueError("the saved reference selects a different tile mapping")
            installed = tile_references.reference_source(reference["kind"])
            if sha256(installed.read_bytes()).hexdigest() != digest:
                raise ValueError("the saved reference differs from the installed arithmetic")
            tile_references.register_tile(member, reference)
    programs = []
    for row in manifest["programs"]:
        if program is not None and row["name"] != program:
            continue
        directory = root / row["dir"]
        files = {}
        inputs = []
        for arg in row["arguments"]:
            if arg["kind"] != "input":
                continue
            source = directory / arg["source"]
            if source not in files:
                if source.suffix == ".safetensors":
                    files[source] = load_file(source)
                else:
                    with np.load(source, allow_pickle=False) as arrays:
                        files[source] = {key: torch.from_numpy(arrays[key]) for key in arrays.files}
            inputs.append(files[source][arg["key"]])
        export = torch.export.load(directory / "program.pt2")
        programs.append(Program(row["name"], export, tuple(inputs)))
    return programs
