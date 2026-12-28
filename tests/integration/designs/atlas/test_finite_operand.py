"""Check the domain witness on the two actual frontend quantizers."""

import os
from pathlib import Path

import pytest

from merlin.compiler.discovery.certificate import check_certificate, projected_certificate
from merlin.compiler.discovery.finite_operand import finite_operand_terms, finite_operand_witness
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.numerics.proof import floating_recipe
from merlin.testgen.quantization.floating import _inputs, _model

SPEC = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


@pytest.fixture(scope="module")
def capture():
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(SPEC)
    from merlin.contracts.dialects.virtual import virtual_tile_signatures
    mapping, = (name for name in virtual_tile_signatures(design)
                if design.reduction_policy(name)["model"]["engine"] == "finite_binary_reference")
    recipe = floating_recipe(design, mapping)
    module = _model(recipe)
    lhs, rhs = (torch.from_numpy(a) for a in _inputs(recipe))
    captured = convert(torch.export.export(module, (lhs, rhs)), (lhs, rhs))
    return recipe, captured.mlir_text, lhs.flatten()[:17], module(lhs, rhs)[0].view(torch.uint8).flatten()[:17]


def match(recipe, text):
    module = ir.parse(text)
    module.verify()
    block = ir.entry_function(module).body.block
    positions = {op: i for i, op in enumerate(block.ops)}
    return [finite_operand_witness(value, recipe, positions) for value in block.last_op.operands[:2]]


@pytest.mark.parametrize("variant, expected", [
    ("tensor", ((0x487c, 0, 0, 0), (0x4896, 0, 0, 0))),
    ("tile_static", ((0x4885, 0x3f0e, 0, 0), (0x489e, 0x3f28, 0, 0))),
    ("tile_dynamic", ((0x488d, 0x3f16, 0x3f16, 0x35a0), (0x490d, 0x3f96, 0x3f96, 0x3620))),
])
def test_scale_groups_survive_export_and_a_new_activation(variant, expected):
    """Reference words from atlas-torchao eea3faee, e4m3_vpack and ipt_linear_bits(model47).

    Reference scales use the tensor peak. Panel and block scales use the no-clip
    rule in algos/granularity.py, including the final single column and row.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    convert = pytest.importorskip("m2m.api").convert
    from m2m.quantize.authored import rewrite
    from merlin.oot.repository.torchao_adapter import build_quantizer
    from merlin.testgen.workload.study_quantization import _matmul

    design = load_design(SPEC)
    x = torch.zeros(33, 33)
    x[:32, -1], x[-1, -1] = 480, 2 ** -10
    x[:, 0] = x[:, -1] / 2
    inputs = x, x.T.contiguous()
    quantizer = build_quantizer(SPEC, "mxu1_matmul", design_sha256=design.sha256,
                                calibration_inputs=inputs, recipe=variant)
    graph, _ = rewrite(torch.export.export(_matmul(), inputs), quantizer)
    exported = torch.export.export(graph, inputs)
    converted = convert(exported, inputs)
    converted.module.verify()
    assert not converted.opaque_calls and converted.mlir_text.count("m2m_contract.tile") == 8
    for factor, words in enumerate(expected, start=1):
        actual = exported.module()(factor * x, inputs[1])
        # Each quadrant is constant. Check all rows and columns including the two tails.
        reference = torch.tensor(words, dtype=torch.int32).reshape(2, 2)
        repeats = torch.tensor([32, 1])
        assert torch.equal(actual.view(torch.uint16).int(),
                           reference.repeat_interleave(repeats, 0).repeat_interleave(repeats, 1))


def test_scaling_requires_a_compatible_mapping_and_declared_recipe():
    pytest.importorskip("torch")
    from merlin.oot.repository.torchao_adapter import quantization_profile

    digest = load_design(SPEC).sha256
    for mapping, variant in (("mxu0_matmul", "tile_dynamic"), ("mxu1_matmul", "across_k")):
        with pytest.raises(ValueError, match="spec|does not declare"):
            quantization_profile(SPEC, mapping, design_sha256=digest, recipe=variant)


def test_structural_quantizer_bounds(capture):
    recipe, source, _, _ = capture
    pair = match(recipe, source)
    assert [r["source_argument"] for r in pair] == [0, 1]
    assert all(r["assumption"] == "finite binary32 elements" for r in pair)
    for old, new in (("0.0146484375", "0.015625"), ("-4.480000e+02", "-2.400000e+02"),
                     ("value = 0.000000e+00", "value = -0.000000e+00"),
                     ("value = 4.480000e+02", "value = 2.000000e+02"),
                     ("prov.fp8_cast_domain =", "untrusted_fp8_cast_domain =")):
        changed = source.replace(old, new, 1)
        assert changed != source
        assert match(recipe, changed)[0] is None
    # A non-strict comparison flushes the halfway tie (signed normal 0x08).
    abs_test = source.index('"math.absf"')
    cmp = source.index('predicate = 4', abs_test)
    changed = source[:cmp] + source[cmp:].replace('predicate = 4', 'predicate = 5', 1)
    assert match(recipe, changed)[0] is None


def test_lean_carrier_matches_framework_edges(capture, tmp_path):
    project = os.environ.get("MERLIN_LEAN_PROJECT")
    if not project:
        pytest.skip("set MERLIN_LEAN_PROJECT to replay the operand certificate")
    recipe, source, inputs, outputs = capture
    from math import copysign
    witness = match(recipe, source)[0]
    terms = ["set_option maxRecDepth 8192", finite_operand_terms(witness, "operand")]
    bounds = [witness[k] for k in ("max_units", "flush_below_units", "outer_clamp_units")]
    for i, (x, byte) in enumerate(zip(inputs.tolist(), outputs.tolist(), strict=True)):
        n, d = abs(x).as_integer_ratio()
        units = n * (2**149 // d)
        neg = "true" if copysign(1., x) < 0 else "false"
        terms.append(f"theorem edge{i} : Merlin.FiniteOperand.quantize {' '.join(map(str, bounds))} "
                     f"{neg} {units} = {byte} := by decide\n#print axioms edge{i}")
    proof = tmp_path / "Operand.lean"
    proof.write_text(projected_certificate(["FiniteOperand.lean"], terms, open_namespace="Merlin.FiniteOperand"))
    checked = check_certificate(proof, Path(project), os.environ.get("MERLIN_LAKE", "lake"))
    assert checked["status"] == "kernel_checked"
