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


@pytest.fixture(scope="module")
def capture():
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas" / "spec")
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
