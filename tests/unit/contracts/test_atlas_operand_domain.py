"""Every Atlas MXU0 consumer reads the declared E4M3 operand exponents from the selected policy."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.discovery.finite_certificate import finite_tile_certificate
from merlin.compiler.discovery.finite_dot import finite_dot_candidates
from merlin.compiler.discovery.finite_operand import finite_operand_terms
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_files, virtual_tile_signatures
from merlin.contracts.numerics.proof import quantization_certificate, quantization_evidence
from merlin.contracts.numerics.recipes import floating_recipe

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
MAPPING = "mxu0_matmul"


def _design(exponents):
    design = deepcopy(load_design(SPEC))
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = list(exponents)
    return design


def _f32(value):
    return repr(float(value))  # exact decimal, so the parsed f32 constant equals the recipe bound


def _generic(name, inputs, element, body, sources=None, maps=None):
    """A rank-2 parallel generic over block arguments %x0.. whose body yields one ``element``."""
    sources = sources or [("32x32", "f32")] * len(inputs)
    maps = [*(maps or ["affine_map<(d0, d1) -> (d0, d1)>"] * len(inputs)), "affine_map<(d0, d1) -> (d0, d1)>"]
    args = ", ".join([f"%x{i}: {t}" for i, (_, t) in enumerate(sources)] + [f"%out: {element}"])
    types = ", ".join([f"tensor<{s}x{t}>" for s, t in sources] + [f"tensor<32x32x{element}>"])
    return [f'%{name}_init = "tensor.empty"() : () -> tensor<32x32x{element}>',
            f'%{name} = "linalg.generic"({", ".join([*inputs, f"%{name}_init"])}) <{{indexing_maps = '
            f'[{", ".join(maps)}], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], '
            f'operandSegmentSizes = array<i32: {len(inputs)}, 1>}}> ({{',
            f'^bb0({args}):', *body, f'}}) : ({types}) -> tensor<32x32x{element}>']


def _clamp(source, limit, prefix):
    return [f'%{prefix}n = "arith.constant"() <{{value = {_f32(-limit)} : f32}}> : () -> f32',
            f'%{prefix}p = "arith.constant"() <{{value = {_f32(limit)} : f32}}> : () -> f32',
            f'%{prefix}c0 = "arith.cmpf"({source}, %{prefix}n) <{{fastmath = #arith.fastmath<none>, predicate = 4 : i64}}>'
            ' : (f32, f32) -> i1',
            f'%{prefix}lo = "arith.select"(%{prefix}c0, %{prefix}n, {source}) : (i1, f32, f32) -> f32',
            f'%{prefix}c1 = "arith.cmpf"(%{prefix}lo, %{prefix}p) <{{fastmath = #arith.fastmath<none>, predicate = 2 : i64}}>'
            ' : (f32, f32) -> i1',
            f'%{prefix}v = "arith.select"(%{prefix}c1, %{prefix}p, %{prefix}lo) : (i1, f32, f32) -> f32']


def _quantizer(name, source, limit, flush):
    """The framework's bounded E4M3FN conversion: device clamp, signed flush, then the 448 cast clamp."""
    yield_f32 = '"linalg.yield"(%{}) : (f32) -> ()'
    flush_body = [
        '%abs = "math.absf"(%x0) <{fastmath = #arith.fastmath<none>}> : (f32) -> f32',
        f'%cut = "arith.constant"() <{{value = {_f32(flush)} : f32}}> : () -> f32',
        '%small = "arith.cmpf"(%abs, %cut) <{fastmath = #arith.fastmath<none>, predicate = 4 : i64}> : (f32, f32) -> i1',
        '%pzero = "arith.constant"() <{value = 0.000000e+00 : f32}> : () -> f32',
        '%signed = "arith.mulf"(%x0, %pzero) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32',
        '%v = "arith.select"(%small, %signed, %x0) : (i1, f32, f32) -> f32', yield_f32.format("v")]
    cast_body = [*_clamp("%x0", 448.0, "o"), '%q = "arith.truncf"(%ov) : (f32) -> f8E4M3FN',
                 '"linalg.yield"(%q) : (f8E4M3FN) -> ()']
    return [*_generic(f"{name}_clamp", [source], "f32", [*_clamp("%x0", limit, "i"), yield_f32.format("iv")]),
            *_generic(f"{name}_flush", [f"%{name}_clamp"], "f32", flush_body),
            *_generic(name, [f"%{name}_flush"], "f8E4M3FN", cast_body)]


def _pointwise(name, inputs, op, element, sources, maps=None):
    operands = ", ".join(f"%x{i}" for i in range(len(inputs)))
    fastmath = " <{fastmath = #arith.fastmath<none>}>" if op in ("arith.addf", "arith.mulf") else ""
    body = [f'%r = "{op}"({operands}){fastmath} : ({", ".join(t for _, t in sources)}) -> {element}',
            f'"linalg.yield"(%r) : ({element}) -> ()']
    return _generic(name, inputs, element, body, sources, maps)


def _ordered_program(limit, flush):
    """Quantize both f32 sources, then the 32-step ordered BF16 recurrence MXU0 implements."""
    body = [*_quantizer("a", "%lhs", limit, flush), *_quantizer("w", "%rhs", limit, flush),
            *_pointwise("af", ["%a"], "arith.extf", "f32", [("32x32", "f8E4M3FN")]),
            *_pointwise("wf", ["%w"], "arith.extf", "f32", [("32x32", "f8E4M3FN")]),
            '%zero = "arith.constant"() <{value = 0.000000e+00 : bf16}> : () -> bf16',
            '%acc0 = "tensor.splat"(%zero) : (bf16) -> tensor<32x32xbf16>']
    slice_props = ("<{{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, {}>, "
                   "static_sizes = array<i64: 32, 1>, static_strides = array<i64: 1, 1>}}>")
    outer = ["affine_map<(d0, d1) -> (d0, 0)>", "affine_map<(d0, d1) -> (0, d1)>"]
    for i in range(32):
        body += [f'%ac{i} = "tensor.extract_slice"(%af) {slice_props.format(i)} : (tensor<32x32xf32>) -> tensor<32x1xf32>',
                 f'%wc{i} = "tensor.extract_slice"(%wf) {slice_props.format(i)} : (tensor<32x32xf32>) -> tensor<32x1xf32>',
                 f'%wt{i}_init = "tensor.empty"() : () -> tensor<1x32xf32>',
                 f'%wt{i} = "linalg.transpose"(%wc{i}, %wt{i}_init) <{{permutation = array<i64: 1, 0>}}> ({{',
                 '^bb0(%in: f32, %o: f32):', '"linalg.yield"(%in) : (f32) -> ()',
                 '}) : (tensor<32x1xf32>, tensor<1x32xf32>) -> tensor<1x32xf32>',
                 *_pointwise(f"p{i}", [f"%ac{i}", f"%wt{i}"], "arith.mulf", "f32",
                             [("32x1", "f32"), ("1x32", "f32")], outer),
                 *_pointwise(f"e{i}", [f"%acc{i}"], "arith.extf", "f32", [("32x32", "bf16")]),
                 *_pointwise(f"s{i}", [f"%e{i}", f"%p{i}"], "arith.addf", "f32", [("32x32", "f32")] * 2),
                 *_pointwise(f"acc{i + 1}", [f"%s{i}"], "arith.truncf", "bf16", [("32x32", "f32")])]
    results = "tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>, tensor<32x32xbf16>"
    return "\n".join([
        '"builtin.module"() ({',
        f'"func.func"() <{{sym_name = "forward", function_type = (tensor<32x32xf32>, tensor<32x32xf32>) -> ({results})}}> ({{',
        '^bb0(%lhs: tensor<32x32xf32>, %rhs: tensor<32x32xf32>):', *body,
        f'"func.return"(%a, %w, %acc32) : ({results}) -> ()', '}) : () -> ()', '}) : () -> ()'])


@pytest.mark.parametrize(("exponents", "maximum"), [((1, 14), 240), ((1, 15), 448)])
def test_policy_exponent_range_reaches_every_mxu0_consumer(exponents, maximum):
    design = _design(exponents)
    signature = virtual_tile_signatures(design)[MAPPING]
    assert signature.operand_exponents == exponents
    assert f"tile_product(*args, *(32, 32, 32, True, {exponents!r}))" in virtual_files(design)["dialect/tile/tile.py"]
    recipe = floating_recipe(design, MAPPING)
    assert recipe["exponent_range"] == list(exponents)
    assert (recipe["max_magnitude"], recipe["min_normal"], recipe["flush_below"]) == (maximum, 1 / 64, 15 / 1024)

    # The ordered virtual tile admits exactly the declared exponents, never the 0x7F/0xFF code.
    one, top = bytearray(1024), bytearray(1024)
    one[0] = 0x38  # +1
    top[0] = 0x7e  # 448 at exponent 15, mantissa 6
    if exponents[1] == 15:
        assert evaluate_virtual_tile(design, MAPPING, bytes(top), bytes(one))[:2] == (0x43e0).to_bytes(2, "little")
    else:
        with pytest.raises(ValueError, match="exponent 15"):
            evaluate_virtual_tile(design, MAPPING, bytes(top), bytes(one))
    top[0] = 0xff
    with pytest.raises(ValueError, match="outside the selected operand domain"):
        evaluate_virtual_tile(design, MAPPING, bytes(top), bytes(one))

    # Discovery recognizes the quantizer whose device clamp is the declared maximum, and only that one.
    for limit in (240, 448):
        module = ir.parse(_ordered_program(limit, recipe["flush_below"]))
        candidate, = finite_dot_candidates(design, module)
        assert candidate["quantizer_domain"]["exponent_range"] == list(exponents)
        if limit == maximum:
            assert [p["exponent_range"] for p in candidate["operand_proofs"]] == [list(exponents)] * 2
            assert candidate["requirements"][:2] == [f"argument {i} has finite f32 elements" for i in (0, 1)]
        else:
            assert candidate["operand_proofs"] == [None, None]
            assert all(r.endswith("produces admissible finite FP8 bytes") for r in candidate["requirements"][:2])

    # The concrete captured-word certificate uses the same image.
    words = np.zeros((32, 32), np.uint16)
    lhs, rhs = np.zeros((32, 32), np.uint8), np.zeros((32, 32), np.uint8)
    lhs[0, 0] = 0x7e
    if exponents[1] == 15:
        assert "finiteRow0" in finite_tile_certificate(recipe, lhs, rhs, words)
    else:
        with pytest.raises(ValueError, match="quantizer image"):
            finite_tile_certificate(recipe, lhs, rhs, words)
    lhs[0, 0] = 0x7f
    with pytest.raises(ValueError, match="quantizer image"):
        finite_tile_certificate(recipe, lhs, rhs, words)


def test_fixed_proof_artifacts_refuse_an_undeclared_operand_domain():
    """FiniteOperand.lean, Quantization.lean and FiniteStep.smt2 are stated for exponents 1..14."""
    witness = {"max_units": 1, "flush_below_units": 1, "outer_clamp_units": 1}
    assert "admissible 1 1 1" in finite_operand_terms({**witness, "exponent_range": [1, 14]}, "carrier")
    assert "finiteE4m3" in quantization_certificate(quantization_evidence(_design((1, 14))))
    with pytest.raises(ValueError, match="FiniteOperand.lean"):
        finite_operand_terms({**witness, "exponent_range": [1, 15]}, "carrier")
    with pytest.raises(ValueError, match="Quantization.lean"):
        quantization_certificate(quantization_evidence(_design((1, 15))))


def test_malformed_exponent_ranges_disable_the_float_tile():
    for exponents in ([0, 14], [1, 16], [14, 1], [1], [1.0, 14], "1-14"):
        design = deepcopy(load_design(SPEC))
        design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = exponents
        assert MAPPING not in virtual_tile_signatures(design)
        assert floating_recipe(design, MAPPING) is None
