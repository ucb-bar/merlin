"""Assemble the built-in corpus cases using the declared target contracts."""


import numpy as np
import torch

from merlin.compiler.interface.tiles import reference_recipe
from merlin.testgen.quantization.floating import capture as capture_fp8
from merlin.testgen.workload.applications import export_application
from merlin.testgen.workload.contraction_tiles import export_tile_case
from merlin.testgen.workload.fixtures import (
    DotReluAdd, attention_application,
)
from merlin.testgen.workload.pytorch_corpus import case_from_arrays, package_cases
from merlin.testgen.workload.tile_references import reference_source, register_tile


BF16 = frozenset({"bf16"})


def atlas_application(workload):
    """Resolve the declared Atlas program geometry and CPU argument types."""
    if workload["id"] == "dot_relu_add_fanout":
        phase, = workload["observed_phases"]
        inputs = phase["inputs"]
        if [row["name"] for row in inputs] != ["activation", "weight", "residual"]:
            raise ValueError("the fan-out witness requires activation, weight and residual inputs")
        if any(row["dtype"] != "bf16" for row in inputs):
            raise ValueError("the fan-out witness requires BF16 operands")
        shape = [row["shape"] for row in inputs]
        model, seed = DotReluAdd(), 1
    elif workload["id"] == "scaled_dot_product_attention":
        return attention_application(workload)
    else:
        return None
    generator = torch.Generator().manual_seed(seed)
    return model, tuple(torch.randn(dims, generator=generator).bfloat16() for dims in shape)


def atlas_cases(design, mapping, floating, out):
    """Use the independently checked FP8 quantizer and two distinct input tiles."""
    from atlas_mlir_native.tile_reference import ordered_fp8_tile

    with np.load(floating / "tensors.npz", allow_pickle=False) as arrays:
        lhs, rhs = (torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8"))
        expected = arrays["result_bf16"]
    next_lhs = lhs.view(torch.int8).roll(1, 0).view(torch.float8_e4m3fn)
    next_expected = np.roll(expected, 1, axis=0)
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "ordered_fp8_bf16", "unit": design.name}
    identity = register_tile(recipe, reference)
    inputs = (lhs, next_lhs, rhs)
    np.testing.assert_array_equal(ordered_fp8_tile(lhs, rhs).view(torch.uint16).numpy(), expected, strict=True)
    case = export_tile_case("shared_rhs", out, identity, inputs, [expected, next_expected],
                            calls=((0, 2), (1, 2)))
    return [case], recipe, reference


def _atlas_applications(design, destination, workloads):
    applications = {}
    for workload in workloads:
        authored = atlas_application(workload)
        if authored is None:
            raise ValueError(f"no authored example for {workload['id']}")
        name, = workload["phases"]
        applications[workload["id"]] = export_application(
            design, destination / workload["id"], name, *authored, elements=BF16,
        )
    return applications


def atlas(design, destination, *, matrix, workloads, mxq):
    mapping = matrix["mapping"]
    folder = destination / "floating"
    floating = capture_fp8(design, mapping, folder)
    case = case_from_arrays(mapping, folder, "tensors.npz", ("lhs", "rhs"),
                        ("lhs_fp8", "rhs_fp8", "result_bf16"))
    packaged = package_cases(design, destination, [case], elements=frozenset({"bf16", "f8E4M3FN"}))
    native = destination / "native"
    cases, recipe, reference = atlas_cases(design, mapping, folder, native / "pytorch")
    bound = package_cases(design, native, cases, tile_recipe=recipe, cpu_reference=reference,
                          reference_source=reference_source(reference["kind"]))
    applications = _atlas_applications(design, destination / "applications", workloads)
    return packaged | {"mapping": mapping, "floating": floating, "native": bound, "applications": applications}
