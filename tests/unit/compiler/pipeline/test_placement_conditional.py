"""Placement keeps discovery's conditional candidates on the host and names their open hypotheses."""

from pathlib import Path

from merlin.compiler.placement import HOST, place
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples/designs"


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


def test_conditional_float_candidate_is_reported_with_its_open_hypotheses():
    atlas = load_design(DESIGNS / "atlas/spec")
    record = place(_ordered_program(240, 15 / 1024), [atlas]).record()
    assert record["sites_by_placement"] == {} and record["dispatches"] == 0
    candidate, = record["conditional_candidates"]
    assert {k: candidate[k] for k in ("unit", "rule", "mapping", "placed")} == {
        "unit": "atlas", "rule": "ordered-finite-dot", "mapping": "mxu0_matmul", "placed": HOST}
    assert candidate["open"] == ["argument 0 has finite f32 elements", "argument 1 has finite f32 elements",
                                 "the ordered binary32/BF16 step agrees with the declared finite accumulator"]
    # Automatic selection keeps the explanation.
    automatic = place(_ordered_program(240, 15 / 1024), [atlas], {"automatic": {}}).record()
    assert automatic["conditional_candidates"] == record["conditional_candidates"]


def test_an_unrecognized_quantizer_names_the_operand_byte_hypothesis():
    atlas = load_design(DESIGNS / "atlas/spec")
    candidate, = place(_ordered_program(448, 15 / 1024), [atlas]).record()["conditional_candidates"]
    assert [h.endswith("produces admissible finite FP8 bytes") for h in candidate["open"]] == [True, True, False]


def test_designs_without_a_float_tile_add_no_section():
    gemmini = load_design(DESIGNS / "gemmini/spec")
    assert "conditional_candidates" not in place(_ordered_program(240, 15 / 1024), [gemmini]).record()
