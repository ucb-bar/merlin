"""Package PyTorch exports with independently checked CPU goldens and Merlin IR.

The packaging path runs in the frontend environment where PyTorch and
model2MLIR are installed. Lowering an existing bundle only needs Merlin.
"""

import json
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np

from merlin.api import load_bundle, verify
from merlin.common import cache
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import prepare
from merlin.compiler.pipeline import lower, write
from merlin.testgen.workload.aten_source import load_declaration, write_declaration
from merlin.verification.numerical import FloatPolicy, verify_program


REPLAY_SOURCE = Path(__file__).with_name("saved_pytorch_workload.py")


def _run_export(name, folder, export, tensors, expected):
    """Replay the exported PyTorch program on CPU before lowering it with model2MLIR."""
    from m2m.api import convert
    from m2m.bundle import portable_tensor

    outputs = _checked_outputs(export.module(), tensors, expected)
    converted = convert(export, tensors)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError(f"{name}: opaque calls {converted.opaque_calls}")
    prior = folder / "program.mlir"
    if prior.is_file() and converted.mlir_text != prior.read_text():
        raise ValueError(f"{name}: model2MLIR replay differs from saved MLIR")
    return converted, [portable_tensor(output) for output in outputs]


def _checked_outputs(module, arguments, expected, *, bit_exact=False):
    import torch

    with torch.no_grad():
        outputs = torch.utils._pytree.tree_leaves(module(*arguments))
    words = {torch.float8_e4m3fn: torch.uint8, torch.float8_e5m2: torch.uint8, torch.bfloat16: torch.uint16}
    for actual, wanted in zip(outputs, expected, strict=True):
        if actual.dtype in words:
            actual = actual.contiguous().view(words[actual.dtype])
        observed = actual.numpy()
        np.testing.assert_array_equal(observed, wanted, strict=True)
        if bit_exact and observed.tobytes() != wanted.tobytes():
            raise ValueError("PyTorch declaration differs from the stored golden words")
    return outputs


def package_cases(design, destination, cases, *, elements=frozenset(),
                  tile_recipe=None, cpu_reference=None, reference_source=None):
    """Capture and check the complete placed interface of a PyTorch corpus."""
    bundle = capture_cases(destination, cases, tile_recipe=tile_recipe, cpu_reference=cpu_reference,
                           reference_source=reference_source)
    return lower_cases(design, destination, bundle, elements, tile_recipe)


def capture_cases(destination, cases, *, tile_recipe=None, cpu_reference=None, reference_source=None):
    """Package (name, export directory, CPU inputs, expected arrays) cases.

    Bound tile cases supply their independent reference module and recipe
    so the captured bundle can reconstruct its PyTorch workload on its own.
    """
    import torch
    from m2m.bundle import validate_bundle, write_manifest, write_program
    from m2m.inspect import census
    from m2m.workload import load_workload

    if (tile_recipe is None) != (cpu_reference is None) or (tile_recipe is None) != (reference_source is None):
        raise ValueError("a tile recipe requires both CPU reference metadata and reference source")
    if reference_source is not None:
        reference_source = Path(reference_source).resolve(strict=True)
    cases = list(cases)
    names = [name for name, *_ in cases]
    if not names or len(names) != len(set(names)) or any(
        not name or name in (".", "..") or Path(name).name != name for name in names
    ):
        raise ValueError("expected at least one case with a unique, local program name")
    destination = Path(destination)
    bundle = destination / "bundle"
    bundle.mkdir(parents=True)
    config = bundle / "workload.toml"
    config.write_text(
        'schema = "m2m.workload"\n'
        f'name = {json.dumps(destination.name, ensure_ascii=False)}\n'
        'entry = "model:build"\n'
    )
    programs = []
    for name, folder, tensors, expected in cases:
        export = torch.export.load(folder / "program.pt2")
        converted, goldens = _run_export(name, folder, export, tensors, expected)
        conversions, quantization = _section_conversion_tensors(converted, folder)
        program_dir = bundle / "programs" / name
        entry = write_program(
            program_dir,
            mlir_text=converted.mlir_text,
            arguments=converted.arguments,
            outputs=goldens,
            int8_conversion_goldens=conversions,
        )
        pytorch = program_dir / "program.pt2"
        cache.link(folder / "program.pt2", pytorch)
        entry["files"][pytorch.name] = {"sha256": sha256_file(pytorch), "bytes": pytorch.stat().st_size}
        declaration = program_dir / "program.py"
        if (source := folder / declaration.name).is_file():
            cache.place(source, declaration)
        else:
            write_declaration(export, declaration, required=False)
        if declaration.is_file():
            arguments = tuple(arg.value for arg in converted.arguments)
            _checked_outputs(load_declaration(declaration), arguments, expected, bit_exact=True)
            entry["files"][declaration.name] = {"sha256": sha256_file(declaration), "bytes": declaration.stat().st_size}
        programs.append({
            "name": name, "dir": f"programs/{name}", **entry,
            "census": census(converted.module),
            "aten_ops": converted.aten_ops,
            "original_aten_sites": converted.original_aten_sites,
            "deployed_aten_sites": converted.original_aten_sites,
            "pytorch_export_sha256": entry["files"][pytorch.name]["sha256"],
            **quantization,
        })

    quantization = {}
    if tile_recipe is not None:
        recipe_path = bundle / "recipe.json"
        write_pretty_json(recipe_path, tile_recipe)
        quantization["quantization"] = {"recipe": {
            "path": recipe_path.name, "schema": tile_recipe["schema"], "sha256": sha256_file(recipe_path),
        }}
        reference = dict(cpu_reference)
        from merlin.testgen.workload.tile_references import reference_source as installed_source

        if any(reference_source != installed_source(item["kind"]).resolve()
               for item in reference.get("contracts", [reference])):
            raise ValueError("expected a built-in arithmetic reference")
        reference["source_sha256"] = sha256_file(reference_source)
        write_pretty_json(bundle / "pytorch-reference.json", reference)
        shutil.copyfile(reference_source, bundle / "pytorch_tile_reference.py")
    write_manifest(bundle, {
        "m2m": {"version": version("m2m")}, "format": "as_authored",
        "ir": {"level": "linalg-on-tensors", "form": "generic", "quant_dialect": None},
        "environment": {"torch_build": str(torch.__version__),
                        "cpu_capability": torch.backends.cpu.get_cpu_capability().lower()},
        "workload": {"name": destination.name, "seed": 1, "params": {}, "config_sha256": sha256_file(config)},
        "programs": programs, "bindings": [], **quantization,
    })
    shutil.copyfile(REPLAY_SOURCE, bundle / "model.py")
    # Verify that the bundled workload entry reconstructs the original example tensors and CPU outputs.
    for (name, _, expected_inputs, _), replay in zip(cases, load_workload(bundle).build(), strict=True):
        if replay.name != name:
            raise ValueError("the packaged workload changed its program order")
        for actual, expected in zip(replay.inputs, expected_inputs, strict=True):
            if (actual.dtype != expected.dtype or actual.shape != expected.shape
                    or not torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                                       expected.contiguous().reshape(-1).view(torch.uint8))):
                raise ValueError(f"{name}: the packaged workload did not restore its input tensors")
    validate_bundle(bundle)
    return bundle


def lower_cases(design, destination, bundle, elements=frozenset(), tile_recipe=None, *, verified=None):
    """Lower an existing case bundle, retaining the interface and numerical receipts."""
    destination, bundle = Path(destination), Path(bundle)
    plan = {"schema": "merlin.plan", "placement": {"units": [design.name]}}
    admitted = load_bundle(bundle)
    results = lower(admitted, [design], plan, check_level="final", keep_stages=True,
                    elements=elements, tile_recipe=tile_recipe, outlined=True)
    lowered = destination / "lowered"
    for result in results:
        result.record["bundle"] = os.path.relpath(bundle, lowered / result.name)
    write(results, lowered, plan)
    if verified is not None:
        checks = verified
    elif tile_recipe is not None:
        checks = {r.name: r.record["check"]["final"] for r in results}
        if not all(all(row["cpu_golden_bit_exact"]) for row in checks.values()):
            raise ValueError(f"{design.name}: a bound tile differs from its CPU golden")
    elif elements:
        checks = {
            "programs": {
                p.name: verify_program(bundle, p.name, p.received_text, p.prepared_text, policy=FloatPolicy())
                for p in prepare(admitted, elements=elements)
            },
        }
        checks["ok"] = all(row["ok"] for row in checks["programs"].values())
        if not checks["ok"]:
            raise ValueError(f"{design.name}: a prepared floating program differs from its CPU golden")
    else:
        checks = verify(admitted)
        if not checks["ok"]:
            raise ValueError(f"{design.name}: a prepared program differs from its CPU golden")
    write_pretty_json(destination / "verification.json", checks)
    return {
        "bundle_sha256": sha256_file(bundle / "bundle.json"),
        "programs": [
            {"name": result.name, "interface": result.record["interface"],
             "final_check": result.record["check"]["final"]["ok"]}
            for result in results
        ],
    }


def _section_conversion_tensors(converted, folder):
    """Bind the outline's local conversion marks to its parent CPU tensors."""
    path = folder / "int8-conversions.npz"
    if not path.exists():
        return None, {}
    refinements = json.loads((folder / "int8-refinement.json").read_text())
    with np.load(path, allow_pickle=False) as archive:
        marks = sorted(mark.value.data for op in converted.module.walk()
                       if (mark := op.attributes.get("prov.int8_conversion")) is not None)
        if marks != list(range(len(archive.files))):
            raise ValueError("section import changed the parent conversion bindings")
        values = [archive[f"c{index}"] for index in marks]
        scales = [refinements[str(index)] for index in marks]
    return values, {"quantization": {
        "int8_conversions": len(values), "int8_conversion_refinement": scales,
    }}


def case_from_arrays(name, folder, npz, inputs, outputs):
    """Load ordered CPU inputs and independently saved expected arrays for a case."""
    import torch

    with np.load(folder / npz, allow_pickle=False) as values:
        args = tuple(torch.from_numpy(values[key]) for key in inputs)
        wanted = [values[key] for key in outputs]
    return name, folder, args, wanted
