"""Check a lowered interface against saved PyTorch on held-out inputs."""

import json
from pathlib import Path

import numpy as np

from merlin.api import load_bundle
from merlin.common.digest import sha256_file
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.testgen.workload.source_exports import saved_export
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, load_program


def check_interface_cases(capture, lowered, program_name, cases, *, policy=FloatPolicy()):
    """Replay a single-input captured phase over independent held-out NumPy tensors."""
    import torch

    bundle = load_bundle(capture)
    program = bundle.program(program_name)
    input_index, = (arg.index for arg in program.arguments if arg.kind == "input")
    directory = Path(lowered) / program.name
    interface = directory / "interface.mlir"
    receipt = json.loads((directory / "lowering.json").read_text())
    if sha256_file(interface) != receipt["interface"]["sha256"]:
        raise ValueError("interface differs from its checked lowering receipt")
    layouts = [WeightLayout(row["argument"], row["name"], tuple(row["permutation"]),
                            tuple(row["stored_shape"]), tuple(row["bound_shape"]))
               for row in receipt["normalized"]["weight_layouts"]]
    arguments = bind_layouts(layouts, load_program(bundle.path, program.name, io_only=True).arguments)
    module = reference.parse(interface.read_text(), dialects=bundle.dialects)
    export = saved_export(program)
    deployed = torch.export.load(export).module()
    checks = []
    sample_count = 0
    with torch.inference_mode():
        for value in cases:
            sample_count += 1
            arguments[input_index] = value
            expected = torch.utils._pytree.tree_leaves(deployed(torch.from_numpy(value)))
            actual = reference.evaluate(module, arguments)
            for tensor, golden in zip(actual, expected, strict=True):
                word = {torch.bfloat16: torch.uint16, torch.float8_e4m3fn: torch.uint8}.get(golden.dtype)
                if word is not None:
                    bits = golden.contiguous().view(word).numpy()
                    exact = (tensor.itemsize == bits.itemsize and tensor.shape == bits.shape
                             and np.array_equal(tensor.view(bits.dtype), bits))
                    checks.append({"ok": exact, "exact": exact})
                else:
                    checks.append(compare(tensor, golden.numpy(), policy))
    if not checks:
        raise ValueError("no held-out outputs to compare")
    return {"schema": "merlin.held_out_interface.v1", "sample_count": sample_count, "output_count": len(checks),
            "passed": all(row["ok"] for row in checks),
            "exact_outputs": sum(row.get("exact", False) for row in checks),
            "worst_max_abs": max(row.get("max_abs", 0) for row in checks),
            "worst_rel_l2": max((row["rel_l2"] for row in checks if "rel_l2" in row), default=None),
            "minimum_cosine": min((row["cosine"] for row in checks if "cosine" in row), default=None),
            "sha256": {"capture": sha256_file(bundle.path / "bundle.json"),
                       "pt2e": sha256_file(export), "interface": sha256_file(interface)}}
