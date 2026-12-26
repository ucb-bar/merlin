"""Capture authored tile programs and verify model2MLIR quantization policies."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256


def check_capture(directory, selected, *, workload, phases=None):
    """Check recipe contents, policy digest, workload identity and ordered phase roster."""
    directory = Path(directory)
    manifest = json.loads((directory / "bundle.json").read_text())
    if manifest.get("format") != "int8" or manifest.get("workload", {}).get("name") != workload:
        raise ValueError(f"captured bundle differs from the requested int8 workload {workload!r}")
    reference = manifest.get("quantization", {}).get("recipe", {})
    if reference.get("path") != "recipe.json" or reference.get("schema") != "quant_recipe":
        raise ValueError("captured bundle does not pin a PT2E recipe.json")
    stored = json.loads((directory / "recipe.json").read_text())
    if stored != selected:
        raise ValueError("capture did not use the selected recipe")
    digest = canonical_sha256({k: v for k, v in stored.items() if k not in {"why", "recipe_sha256"}})
    if digest != reference.get("sha256") or digest != stored.get("recipe_sha256"):
        raise ValueError("captured recipe digest differs from its numerical policy")
    if phases is not None and [p["name"] for p in manifest["programs"]] != list(phases):
        raise ValueError("captured program roster differs from the application")
    return manifest


def view_dtype(operands, meta, node_name):
    """model2MLIR decomposition for the equal-width views used by the BF16 readout."""
    from m2m.ir.decompositions import _pointwise
    from xdsl.dialects import arith

    def bitcast(args, dtype):
        if {str(args[0].type), str(dtype)} != {"f32", "i32"}:
            raise ValueError(f"{node_name}: expected a binary32 word view")
        op = arith.BitcastOp(args[0], dtype)
        return [op], op.result

    return _pointwise(operands, meta, bitcast, family="bitcast")


def convert_tiles(program, arguments, **options):
    """Keep the authored operations visible to placement and the numerical checker."""
    from m2m.api import convert

    converted = convert(program, arguments, **options)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError(f"opaque calls in authored capture: {converted.opaque_calls}")
    return converted


def export_tiles(model, arguments):
    """Only an isolated attention invocation can carry the device softmax contract."""
    import torch
    from xdsl.dialects.builtin import StringAttr

    from merlin.compiler.frontend import ir

    from .attention import PackedHead

    program = torch.export.export(model, arguments)
    converted = convert_tiles(program, arguments, decompositions={"aten.view.dtype": view_dtype})
    if isinstance(model, PackedHead):
        converted.module.attributes["prov.softmax"] = StringAttr(model.product.source["softmax"])
        converted.mlir_text = ir.print_generic(converted.module)
    return program, converted


def write_capture(directory, name, converted, outputs, *, recipe=None, export=None):
    """Keep typed arguments and independent CPU results in the standard frontend bundle."""
    from m2m.bundle import validate_bundle, write_manifest, write_program
    from m2m.inspect import census

    from merlin.common.digest import sha256_file, write_pretty_json

    entry = write_program(directory / "programs" / name, mlir_text=converted.mlir_text,
                          arguments=converted.arguments, outputs=outputs)
    if export is not None:
        import torch

        path = directory / "programs" / name / "program.pt2"
        torch.export.save(export, path)
        entry["files"][path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    manifest = {
        "format": "as_authored", "workload": {"name": name},
        "programs": [{"name": name, "dir": f"programs/{name}", **entry,
                      "census": census(converted.module), "aten_ops": converted.aten_ops,
                      "original_aten_sites": converted.original_aten_sites,
                      "deployed_aten_sites": converted.original_aten_sites}],
    }
    if recipe:
        write_pretty_json(directory / "recipe.json", recipe)
        manifest["quantization"] = {"recipe": {"path": "recipe.json", "schema": recipe["schema"],
                                               "sha256": sha256_file(directory / "recipe.json")}}
    write_manifest(directory, manifest)
    validate_bundle(directory)
