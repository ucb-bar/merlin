"""Assemble the built-in corpus cases using the declared target contracts."""

from functools import partial

import numpy as np
import torch

from merlin.testgen.quantization.floating import capture as capture_fp8
from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.numerics.formats import mapping_formats
from merlin.testgen.workload.applications import export_application
from merlin.testgen.workload.contraction_tiles import export_tile_case, shared_rhs_inputs
from merlin.testgen.workload.fixtures import (
    DotReluAdd, LLAMA3_ROTARY, decoder_application, expert_application,
    verify_decoder, verify_expert,
)
from merlin.testgen.workload.pytorch_corpus import case_from_arrays, package_cases
from merlin.testgen.workload.tile_references import reference_source, register_tile


BF16 = frozenset({"bf16"})


def mx_cases(design, application, out):
    """Derive one test window from the declared projection and current block policy."""
    from merlin.contracts.dialects.virtual import mx_fp8_tile_signature
    from merlin.testgen.quantization.block_reference import encode_fp8
    from .tile_references import mx_fp8_tile

    mapping = application["mapping"]
    signature = mx_fp8_tile_signature(design, mapping)
    m, n, k = signature.mnk
    if not (application["m"] >= 2 * m and application["n"] >= n and application["k"] >= k):
        raise ValueError("shared-RHS witness needs two complete row tiles and one scale block")
    generator = torch.Generator().manual_seed(application["seed"])
    lhs, next_lhs, rhs = (torch.randn(shape, generator=generator) for shape in ((m, k), (m, k), (k, n)))
    scale_policy = design.numerics["policy"]["operand_scale"]

    inputs = shared_rhs_inputs(encode_fp8(signature, scale_policy, panel, rhs) for panel in (lhs, next_lhs))
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "mxq_mxfp8", "unit": design.name,
                 "lanes": signature.lane_precision, "output_shape": [m, n]}
    identity = register_tile(recipe, reference)
    run = mx_fp8_tile(signature.lane_precision)
    outputs = [run(a, inputs[2]).view(torch.uint16).numpy() for a in inputs[:2]]
    exported = export_tile_case("shared_rhs", out, identity, inputs, outputs, calls=((0, 2), (1, 2)))
    return [exported], recipe, reference


class LogicalProjection(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.matmul(lhs, rhs)


def block_scaled(design, destination, *, matrix, workloads, mxq):
    from merlin.testgen.quantization.mxquant import MXQuantSource, PACKAGE_SHA256, REVISION

    case = matrix
    mxq = MXQuantSource.read(mxq)
    shape = ((case["m"], case["k"]), (case["k"], case["n"]))
    generator = torch.Generator().manual_seed(case["seed"])
    arguments = tuple(torch.randint(-4, 5, dims, generator=generator).float() for dims in shape)
    model = LogicalProjection()
    expected = model(*arguments).numpy()
    # The inputs are small exactly representable integers. Check CPU GEMM against exact integer arithmetic.
    lhs, rhs = (arg.numpy().astype(np.int64) for arg in arguments)
    np.testing.assert_array_equal(expected, (lhs @ rhs).astype(np.float32), strict=True)
    folder = destination / "logical"
    folder.mkdir(parents=True)
    torch.export.save(torch.export.export(model, arguments), folder / "program.pt2")
    np.savez(folder / "tensors.npz", lhs=lhs.astype(np.float32), rhs=rhs.astype(np.float32), out=expected)
    packaged = package_cases(design, destination, [(case["name"], folder, arguments, [expected])])
    if any(row["interface"]["contractions"] for row in packaged["programs"]):
        raise ValueError("a logical MX application matmul was placed without a device numerical contract")
    adapter = mapping_formats(design, case["mapping"])["static_int8_adapter"]
    native = destination / "native"
    with mxq.activate(native / "upstream"):
        cases, recipe, reference = mx_cases(design, case, native / "pytorch")
        reference["upstream"] = {"revision": REVISION, "mxq_tree_sha256": PACKAGE_SHA256}
        bound = package_cases(design, native, cases, tile_recipe=recipe, cpu_reference=reference,
                              reference_source=reference_source(reference["kind"]))
    applications = _applications(design, destination / "applications", case["seed"], workloads)
    return packaged | {"mapping": case["mapping"], "native": bound, "int8_adapter": adapter,
                       "applications": applications}


def _applications(design, destination, seed, workloads):
    applications = {}
    for workload in workloads:
        name = workload["id"]
        folder = destination / name
        if fanout := fanout_application(workload):
            phase, = workload["phases"]
            applications[name] = export_application(design, folder, phase, *fanout, elements=BF16)
            continue
        scope = {"precision": "fp32", "seed": seed, "qualification": "functional_cpu_and_interface"}
        if decoder := workload.get("decoder"):
            authored = decoder_application(workload, seed)
            scope.update(kind="seeded_decoder_layer", decoder=decoder, weights="seeded_dense",
                         rotary=LLAMA3_ROTARY if decoder["llama3_rope"] else {"factor": 1})
            if decoder["llama3_rope"]:
                scope["rotary_reference"] = (
                    "https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/modeling_rope_utils.py"
                )
            oracle = partial(verify_decoder, workload)
        elif expert := workload.get("expert"):
            authored = expert_application(workload, seed)
            scope.update(kind="seeded_expert_layer", expert=expert, tokens=authored[1][0].shape[0],
                         weights="seeded_shared_dense_basis_with_per_expert_scales_and_biases",
                         activation_reference="https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py",
                         unresolved_spec_bindings=["checkpoint", "quality_evaluation"])
            oracle = partial(verify_expert, workload)
        else:
            raise ValueError(f"no authored example for {workload['id']}")
        applications[name] = export_application(
            design, folder, "forward", *authored, phase_outputs=workload["phases"],
            functional_scope=scope, oracle=oracle,
        )
    return applications


def fanout_application(workload):
    """Resolve the declared program geometry and CPU argument types."""
    if workload.get("kind") == "dot_relu_add":
        phase, = workload["observed_phases"]
        inputs = phase["inputs"]
        if [row["name"] for row in inputs] != ["activation", "weight", "residual"]:
            raise ValueError("the fan-out witness requires activation, weight and residual inputs")
        if any(row["dtype"] != "bf16" for row in inputs):
            raise ValueError("the fan-out witness requires BF16 operands")
        shape = [row["shape"] for row in inputs]
        model, seed = DotReluAdd(), workload["seed"]
    else:
        return None
    generator = torch.Generator().manual_seed(seed)
    return model, tuple(torch.randn(dims, generator=generator).bfloat16() for dims in shape)


def ordered_cases(design, mapping, floating, out):
    """Use the independently checked FP8 quantizer and two distinct input tiles."""
    from .tile_references import ordered_fp8_tile

    with np.load(floating / "tensors.npz", allow_pickle=False) as arrays:
        lhs, rhs = (torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8"))
        expected = arrays["result_bf16"]
    next_lhs = lhs.view(torch.int8).roll(1, 0).view(torch.float8_e4m3fn)
    next_expected = np.roll(expected, 1, axis=0)
    recipe = reference_recipe(design, mapping)
    reference = {"kind": "ordered_fp8_bf16", "unit": design.name, "output_shape": list(expected.shape)}
    identity = register_tile(recipe, reference)
    inputs = (lhs, next_lhs, rhs)
    np.testing.assert_array_equal(ordered_fp8_tile(lhs, rhs).view(torch.uint16).numpy(), expected, strict=True)
    case = export_tile_case("shared_rhs", out, identity, inputs, [expected, next_expected],
                            calls=((0, 2), (1, 2)))
    return [case], recipe, reference


def ordered(design, destination, *, matrix, workloads, mxq):
    mapping = matrix["mapping"]
    folder = destination / "floating"
    floating = capture_fp8(design, mapping, folder)
    case = case_from_arrays(mapping, folder, "tensors.npz", ("lhs", "rhs"),
                        ("lhs_fp8", "rhs_fp8", "result_bf16"))
    packaged = package_cases(design, destination, [case], elements=frozenset({"bf16", "f8E4M3FN"}))
    native = destination / "native"
    cases, recipe, reference = ordered_cases(design, mapping, folder, native / "pytorch")
    bound = package_cases(design, native, cases, tile_recipe=recipe, cpu_reference=reference,
                          reference_source=reference_source(reference["kind"]))
    applications = _applications(design, destination / "applications", matrix["seed"], workloads)
    return packaged | {"mapping": mapping, "floating": floating, "native": bound, "applications": applications}
