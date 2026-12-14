"""A model2MLIR workload entry for a prepared corpus of saved CPU exports."""

import importlib.util
from importlib import import_module
from hashlib import sha256
import json
from pathlib import Path
from shutil import ignore_patterns
import sys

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
        if model["kind"] in ("mxq_mxfp8", "mxq_mxfp4", "mxq_mxfp6_lut"):
            upstream = root.parent / "upstream"
            if expected_tree := model.get("upstream", {}).get("mxq_tree_sha256"):
                from merlin.common.cache import tree_digest

                def check_tree(package):
                    if not (package / "__init__.py").is_file() or tree_digest(
                        package, ignore=ignore_patterns("__pycache__"),
                    ) != expected_tree:
                        raise ValueError("MXQuant source differs from the captured reference")

                check_tree(upstream / "mxq")
                if loaded := sys.modules.get("mxq"):
                    check_tree(Path(loaded.__file__).resolve().parent)
            if str(upstream) not in sys.path:
                sys.path.insert(0, str(upstream))
        source = root / "pytorch_tile_reference.py"
        digest = sha256(source.read_bytes()).hexdigest()
        if "source_sha256" in model and model["source_sha256"] != digest:
            raise ValueError("the bundled tile reference differs from its source pin")
        name = f"_merlin_tile_reference_{digest}"
        if model.get("module") and name not in sys.modules:
            try:
                installed = import_module(model["module"])
            except ModuleNotFoundError as exc:
                if not (model["module"] == exc.name or model["module"].startswith(exc.name + ".")):
                    raise
            else:
                if sha256(Path(installed.__file__).read_bytes()).hexdigest() == digest:
                    sys.modules[name] = installed
        imported = next((module for alias, module in sys.modules.copy().items()
                         if alias == source.stem or alias.endswith("." + source.stem)), None)
        imported_path = getattr(imported, "__file__", None)
        if name not in sys.modules and imported_path and Path(imported_path).is_file():
            if sha256(Path(imported_path).read_bytes()).hexdigest() == digest:
                sys.modules[name] = imported
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        sys.modules[name].register_tile(recipe, model)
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
