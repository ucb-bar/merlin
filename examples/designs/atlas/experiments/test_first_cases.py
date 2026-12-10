"""First Atlas cases: one per mapping, a tail tile, numerical boundaries, one accepted and one refused fusion.

Mappings are selected by their declared reduction cadence, never by name. Every numerical
check compares Merlin's generated tile (or the reference interpreter) with a local oracle
that uses exact rationals and ml_dtypes decoding only. The oracle follows the public
policy in ``spec/public/nums.py``: E4M3 operands with exponent 0 flush to zero, exponent
15 is outside the selected domain, each MAC rounds to BF16 (RNE), and overflow clamps to
the largest finite BF16.

Tests marked ``frontend`` need torch, torchao and model2MLIR (``m2m``). Run everything
with the frontend interpreter:

    PYTHONPATH=src:$M2M ATEN_CPU_CAPABILITY=default $F -m pytest -q \
        examples/designs/atlas/experiments/test_first_cases.py
"""

from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from random import Random

import numpy as np
import pytest

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.placement import place
from merlin.contracts import load_design
from merlin.contracts.dialects.tile_runner import run as run_tile
from merlin.contracts.dialects.virtual import virtual_files, virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe

ml_dtypes = pytest.importorskip("ml_dtypes")

ROOT = Path(__file__).resolve().parents[4]
SPEC = Path(__file__).resolve().parents[1] / "spec"


@pytest.fixture(scope="module")
def design():
    return load_design(SPEC)


def _mapping(design, cadence):
    (name,) = [m for m in design.software["mappings"]
               if design.reduction_policy(m).get("reduction_cadence") == cadence]
    return name


# ---------------------------------------------------------------- independent oracle


@cache
def _e4m3(byte):
    """Exact operand value under the public policy (ml_dtypes decodes the bits)."""
    exponent = (byte >> 3) & 15
    if exponent == 15:
        raise ValueError("E4M3 exponent 15 is outside the selected MXU0 domain")
    if exponent == 0:
        return Fraction(0)  # subnormal_operand_flush; signed zero cannot change a sum seeded with +0
    return Fraction(float(np.array([byte], np.uint8).view(ml_dtypes.float8_e4m3fn)[0]))


@cache
def _bf16_value(word):
    return Fraction(float(np.array([word], np.uint16).view(ml_dtypes.bfloat16)[0]))


def _bf16_word(value):
    """Round an exact rational to BF16, ties to even, clamping to the largest finite value."""
    if value == 0:
        return 0
    sign, magnitude = int(value < 0), abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    scaled = magnitude / Fraction(2) ** (exponent - 7)  # in [128, 256)
    significand = scaled.numerator // scaled.denominator
    remainder = scaled - significand
    if remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and significand % 2):
        significand += 1
    if significand == 256:
        significand, exponent = 128, exponent + 1
    field = exponent + 127
    if field > 254:
        return (sign << 15) | 0x7F7F
    assert field >= 1, "BF16 subnormal results are outside this tile's reachable range"
    return (sign << 15) | (field << 7) | (significand - 128)


def _ordered_dot(lhs_row, weight_row):
    total = Fraction(0)
    for a, w in zip(lhs_row, weight_row, strict=True):
        total = _bf16_value(_bf16_word(total + _e4m3(int(a)) * _e4m3(int(w))))
    return _bf16_word(total)


def _oracle(lhs, weight):
    """lhs (m, k) and weight (n, k) E4M3 bytes -> (m, n) BF16 words."""
    return np.array([[_ordered_dot(row, col) for col in weight] for row in lhs], np.uint16)


def _domain_bytes(rng, shape):
    """Finite normal or zero E4M3 bytes of both signs, as the public policy admits."""
    palette = [b for b in range(256) if (b >> 3) & 15 not in (0, 15) or b & 0x7F == 0]
    return np.array(rng.choices(palette, k=int(np.prod(shape))), np.uint8).reshape(shape)


@pytest.fixture(scope="module")
def tile(design, tmp_path_factory):
    """Run Merlin's generated virtual tile (dialect/tile/tile.py) on raw bytes."""
    (mapping,) = virtual_tile_signatures(design)
    directory = tmp_path_factory.mktemp("tile")
    for name, text in virtual_files(design).items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text)
    program = directory / "tests/tile" / f"{mapping}.mlir"

    def execute(lhs, weight):
        out = run_tile(directory, program, mapping, lhs.astype(np.uint8).tobytes(), weight.astype(np.uint8).tobytes())
        return np.frombuffer(out, "<u2").reshape(lhs.shape[0], weight.shape[0])

    return execute


# ---------------------------------------------------------------- source checks: legal choices


def test_placement_offers_only_host_for_every_atlas_site(design):
    """Placement reads discover() regions, which Atlas never produces (no readout_bindings)."""
    from merlin.compiler.pipeline import lower

    for bundle in ("int8", "fp32"):
        plan = {"schema": "merlin.plan", "placement": {"units": [design.name], "automatic": {}}}
        (lowered,) = lower(ROOT / "tests/fixtures/frontend" / bundle, [design], plan, check_level="final")
        sites = lowered.placement["sites"]
        assert sites, bundle
        assert all([a["unit"] for a in s["alternatives"]] == ["host"] for s in sites)
        assert {s["why"] for s in sites} == {"no unit has a legal region for it"}
        assert lowered.record["check"]["final"]["ok"]
    # The integer sites are never examined, so nothing records why they are refused.
    assert "readout_bindings" not in design.software


def test_bound_tile_forms_and_reuse_per_mapping(design):
    """The m2m_contract.tile path is where Atlas mappings differ: only MXU1 can take a BF16 seed."""
    from xdsl.dialects import func

    from merlin.compiler.interface import InterfaceError
    from merlin.compiler.interface.tiles import reuse_candidates, tile_op, tile_program

    per_step, per_instruction = _mapping(design, "per_step"), _mapping(design, "per_instruction")
    for mapping in (per_step, per_instruction):
        tile_program(design, mapping)
    tile_program(design, per_instruction, seeded=True)
    with pytest.raises(InterfaceError, match="instruction bindings"):
        tile_program(design, per_step, seeded=True)

    def chain(mapping, seeded):
        module = ir.parse(tile_program(design, mapping))
        function = ir.entry_function(module)
        block = function.body.block
        first, ret = block.ops
        operands = [*block.args, first.results[0]] if seeded else list(block.args)
        second = tile_op(design, mapping, operands)
        block.insert_op_before(second, ret)
        block.erase_op(ret)
        block.add_op(func.ReturnOp(second.results[0]) if seeded else func.ReturnOp(first.results[0], second.results[0]))
        return [r["kind"] for r in reuse_candidates(function, [design])]

    assert chain(per_step, seeded=False) == ["retain_weight"]
    assert chain(per_instruction, seeded=True) == ["retain_weight", "retain_rounded_partial"]


def test_reduction_generic_on_fp8_is_a_host_site(design):
    source = """module {
  func.func @forward(%a: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16> {
    %z = arith.constant 0.0 : bf16
    %s = tensor.splat %z : tensor<32x32xbf16>
    %r = linalg.generic {indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (j, k)>,
                                          affine_map<(i, j, k) -> (i, j)>],
                         iterator_types = ["parallel", "parallel", "reduction"]}
         ins(%a, %w : tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) outs(%s : tensor<32x32xbf16>) {
    ^bb0(%x: f8E4M3FN, %y: f8E4M3FN, %acc: bf16):
      %xf = arith.extf %x : f8E4M3FN to f32
      %yf = arith.extf %y : f8E4M3FN to f32
      %p = arith.mulf %xf, %yf : f32
      %af = arith.extf %acc : bf16 to f32
      %sum = arith.addf %af, %p : f32
      %t = arith.truncf %sum : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<32x32xbf16>
    func.return %r : tensor<32x32xbf16>
  }
}"""
    report = discover(design, source)
    assert report["regions"] == [] and "conditional_candidates" not in report
    (site,) = place(source, [design], {"units": [design.name]}).sites
    assert site.kind == "float" and [a["unit"] for a in site.alternatives] == ["host"]


# ---------------------------------------------------------------- per-step mapping (MXU0)


def test_basic_per_step_tile_matches_independent_oracle(design, tile):
    m, n, k = design.software["mappings"][_mapping(design, "per_step")]["tile"]
    rng = Random(7)
    lhs, weight = _domain_bytes(rng, (m, k)), _domain_bytes(rng, (n, k))
    np.testing.assert_array_equal(tile(lhs, weight), _oracle(lhs, weight))


@pytest.mark.parametrize("tail", ["k", "m", "n"])
def test_tail_tile_zero_padding_is_exact(design, tile, tail):
    """A 20-wide logical tail padded with +0 bytes reproduces the unpadded ordered product."""
    m, n, k = design.software["mappings"][_mapping(design, "per_step")]["tile"]
    logical = {"m": m, "n": n, "k": k, tail: 20}
    rng = Random(20)
    lhs = _domain_bytes(rng, (logical["m"], logical["k"]))
    weight = _domain_bytes(rng, (logical["n"], logical["k"]))
    padded_lhs, padded_weight = np.zeros((m, k), np.uint8), np.zeros((n, k), np.uint8)
    padded_lhs[: lhs.shape[0], : lhs.shape[1]] = lhs
    padded_weight[: weight.shape[0], : weight.shape[1]] = weight
    result = tile(padded_lhs, padded_weight)[: logical["m"], : logical["n"]]
    np.testing.assert_array_equal(result, _oracle(lhs, weight))


def test_numerical_boundaries(design, tile):
    m, n, k = design.software["mappings"][_mapping(design, "per_step")]["tile"]
    lhs, weight = np.zeros((m, k), np.uint8), np.zeros((n, k), np.uint8)
    # Column 0 weights are 16 (0x58) then 1 (0x38).
    weight[0, :2] = (0x58, 0x38)
    # Row 0: 256 + 1 = 257 is a BF16 tie between 256 and 258 and keeps the even 256 (0x4380).
    lhs[0, :2] = (0x58, 0x38)
    # Row 1: 256 + 3 = 259 ties between 258 and 260 and rounds to the even 260 (0x4382).
    lhs[1, :2] = (0x58, 0x44)
    # Row 2 x column 1: the subnormal 0x01 (2**-9 per ml_dtypes) flushes, so 0x01 * 240 gives +0.
    lhs[2, 0], weight[1, 0] = 0x01, 0x77
    # Row 3 x column 2: -0 * 1 and +0 * -1 give +0.
    lhs[3, :2], weight[2, :2] = (0x80, 0x00), (0x38, 0xB8)
    result = tile(lhs, weight)
    np.testing.assert_array_equal(result, _oracle(lhs, weight))
    assert result[0, 0] == 0x4380 and result[1, 0] == 0x4382
    assert float(np.array([1], np.uint8).view(ml_dtypes.float8_e4m3fn)[0]) == 2.0**-9
    assert result[2, 1] == 0 and result[3, 2] == 0
    # Exponent 15 (0x78 = 256.0) is outside the public MXU0 domain, so the tile refuses it,
    # while MXU1's public admitted codes include it. The authored spec/nums.py mxu0_domain
    # admits 0x08 <= byte & 0x7F < 0x7F, i.e. exponent 15 too (see the report).
    policy = design.reduction_policy(_mapping(design, "per_step"))
    assert policy["internal_arithmetic"]["operand_domain"]["exponent_range"] == [1, 14]
    anchored = design.reduction_policy(_mapping(design, "per_instruction"))
    assert any(lo <= 0x78 <= hi for lo, hi in anchored["encoding"]["admitted_codes"])
    lhs[4, 0], weight[3, 0] = 0x78, 0x38
    with pytest.raises(ValueError, match="exponent 15"):
        tile(lhs, weight)


def test_fusion_accept_row_packing(design, tmp_path):
    """Two 16-row products with one weight become one 32-row tile; the packed program is exact."""
    from merlin.testgen.eqsat import generate

    (mapping,) = virtual_tile_signatures(design)
    m, n, k = design.software["mappings"][mapping]["tile"]
    rng = Random(51)
    a0, a1, weight = _domain_bytes(rng, (m, k)), _domain_bytes(rng, (m, k)), _domain_bytes(rng, (n, k))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name, value in (("a0", a0), ("a1", a1), ("weight", weight)):
        (inputs / f"{name}.bin").write_bytes(value.tobytes())
    report = generate(design, tmp_path / "rows", mapping=mapping, rule="tile-rows", inputs=inputs)
    assert report["status"] == "matched" and report["alternatives"] == [2, 1]
    assert report["distinct_weights_refused"] and report["exact_output_elements"] == m * n
    source = (tmp_path / "rows/source.mlir").read_text()
    (candidate,) = discover(design, source)["rewrite_candidates"]
    assert candidate["rule"] == "tile-rows" and candidate["mapping"] == mapping
    # The generated source keeps rows [m/2, m) of a0 @ w and rows [0, m/2) of a1 @ w.
    half = m // 2
    expected = np.concatenate([_oracle(a0[half:], weight), _oracle(a1[:half], weight)])
    output = np.frombuffer((tmp_path / "rows/output.bin").read_bytes(), "<u2").reshape(m, n)
    np.testing.assert_array_equal(output, expected)


# ---------------------------------------------------------------- per-instruction mapping (MXU1)


def test_per_instruction_mapping_has_no_merlin_semantics_yet(design):
    """SKELETON: MXU1 has no generated tile, no raw recipe and no reference arithmetic in Merlin."""
    from merlin.testgen import generate_matmul

    mapping = _mapping(design, "per_instruction")
    assert mapping not in virtual_tile_signatures(design)
    assert floating_recipe(design, mapping) is None
    reduction = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]
    assert reduction["mac"] is None and "anchored instruction oracle" in reduction["unsupported"]
    case = dict(design.application["matmuls"][0], name="per_instruction_probe", mapping=mapping)
    changed = replace(design, application=dict(design.application, matmuls=[case]))
    with pytest.raises(NotImplementedError, match="anchored instruction oracle"):
        generate_matmul(changed, "per_instruction_probe")


def test_mappings_are_not_interchangeable_on_one_row(design):
    """Products 256, 1, 1: per-step rounding gives 256; the model-47 comment in nums.py gives 258.

    The MXU1 value is hand-derived from the public ANCHORED comment for nonnegative normal
    products only (H = 7 + max exponent; each product contributes floor(|p| * 2**(31 - H));
    the i32 sum, scaled by 2**(H - 31), is rounded once to BF16). It is not a general MXU1 model.
    """
    products = [Fraction(256), Fraction(1), Fraction(1)]
    per_step = Fraction(0)
    for p in products:
        per_step = _bf16_value(_bf16_word(per_step + p))
    largest = max(p.numerator.bit_length() - 1 for p in products)  # integer products here
    anchor = 7 + largest
    total = sum(int(p * Fraction(2) ** (31 - anchor)) for p in products)
    anchored = _bf16_word(total * Fraction(2) ** (anchor - 31))
    assert (_bf16_word(per_step), anchored) == (0x4380, 0x4381)
    assert design.reduction_policy(_mapping(design, "per_instruction"))["model"]["version"] == 47


@pytest.mark.xfail(strict=True, reason="SKELETON: no executable MXU1 (anchored, per-instruction) tile in Merlin")
def test_per_instruction_tile_is_generated(design):
    assert _mapping(design, "per_instruction") in virtual_tile_signatures(design)


# ---------------------------------------------------------------- frontend: capture, discovery, refusal


@pytest.fixture(scope="module")
def captured(design, tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    pytest.importorskip("m2m")
    from merlin.testgen.quantization.floating import capture

    mapping = _mapping(design, "per_step")
    directory = tmp_path_factory.mktemp("capture") / mapping
    capture(design, mapping, directory)
    return mapping, directory


def _quantize(values, recipe):
    """Independent f32 -> E4M3 operand bytes: clamp, flush below the threshold to signed zero, RNE."""
    clamped = np.clip(values, -recipe["max_magnitude"], recipe["max_magnitude"]).astype(np.float32)
    flushed = np.where(np.abs(clamped) < np.float32(recipe["flush_below"]), clamped * np.float32(0), clamped)
    return flushed.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)


def test_basic_per_step_capture_discovery_and_execution(design, captured, tile):
    from merlin.verification import reference

    mapping, directory = captured
    source = (directory / "program.mlir").read_text()
    report = discover(design, source)
    assert report["regions"] == [] and report["partitions"] == [[]]
    (candidate,) = report["conditional_candidates"]
    assert candidate["rule"] == "ordered-finite-dot" and candidate["mapping"] == mapping
    assert candidate["k"] == design.software["mappings"][mapping]["tile"][2]
    # Placement sees no contraction site in the unrolled recurrence.
    assert place(source, [design], {"units": [design.name]}).sites == []
    recipe = floating_recipe(design, mapping)
    with np.load(directory / "tensors.npz") as data:
        lhs, rhs = data["lhs"], data["rhs"]
        lhs8, rhs8, words = data["lhs_fp8"], data["rhs_fp8"], data["result_bf16"]
    np.testing.assert_array_equal(_quantize(lhs, recipe), lhs8)
    np.testing.assert_array_equal(_quantize(rhs, recipe), rhs8)
    expected = _oracle(lhs8, rhs8)
    np.testing.assert_array_equal(words, expected)
    np.testing.assert_array_equal(tile(lhs8, rhs8), expected)
    outputs = reference.evaluate(reference.parse(source), [lhs, rhs])
    np.testing.assert_array_equal(np.asarray(outputs[2]).view(np.uint16), expected)


def _swap_columns(source, first, second):
    tags = [f"static_offsets = array<i64: 0, {i}>" for i in (first, second)]
    assert all(source.count(tag) == 2 for tag in tags)
    return source.replace(tags[0], "@SWAP@").replace(tags[1], tags[0]).replace("@SWAP@", tags[1])


def test_fusion_reject_reordered_reduction(design, captured):
    """Swapping reduction terms 1 and 2 removes the candidate, and the source then computes 1.0, not 0."""
    from merlin.verification import reference

    mapping, directory = captured
    source = (directory / "program.mlir").read_text()
    mutated = _swap_columns(source, 1, 2)
    assert "conditional_candidates" not in discover(design, mutated)
    m, n, k = design.software["mappings"][mapping]["tile"]
    lhs, rhs = np.zeros((m, k), np.float32), np.zeros((n, k), np.float32)
    lhs[0, :3], rhs[0, :3] = (16, 1, 16), (16, 1, -16)  # products 256, 1, -256
    recipe = floating_recipe(design, mapping)
    expected = _oracle(_quantize(lhs, recipe), _quantize(rhs, recipe))
    original = np.asarray(reference.evaluate(reference.parse(source), [lhs, rhs])[2]).view(np.uint16)
    reordered = np.asarray(reference.evaluate(reference.parse(mutated), [lhs, rhs])[2]).view(np.uint16)
    np.testing.assert_array_equal(original, expected)
    assert (original[0, 0], reordered[0, 0]) == (0x0000, 0x3F80)


def test_tail_reduction_source_is_not_recognized(design):
    """SKELETON: a 20-term ordered recurrence is exact after +0 padding, but no rule pads floating sources."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao.float8.float8_utils")
    convert = pytest.importorskip("m2m").convert
    from merlin.testgen.quantization.floating import _model

    mapping = _mapping(design, "per_step")
    recipe = dict(floating_recipe(design, mapping))
    m, n, _ = recipe["tile_mnk"]
    recipe["tile_mnk"] = [m, n, 20]
    rng = np.random.default_rng(3)
    args = (torch.from_numpy(rng.uniform(-4, 4, (m, 20)).astype(np.float32)),
            torch.from_numpy(rng.uniform(-4, 4, (n, 20)).astype(np.float32)))
    model = _model(recipe)
    text = convert(torch.export.export(model, args), args).mlir_text
    assert "conditional_candidates" not in discover(design, text)
