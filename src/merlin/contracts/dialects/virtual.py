"""Generate typed, pre-allocation contraction ops from a mapping and its numerical contract."""

from dataclasses import dataclass
from fractions import Fraction
import inspect

from ..numerics.arithmetic import bounded_signed_dot


def integer_tile_product(activation, weight, m, n, k, transposed):
    """Evaluate a single signed-i8 tile whose exact i32 result was proven at generation."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected two raw signed-byte tiles")
    if len(activation) != m * k or len(weight) != n * k:
        raise ValueError("operand byte counts differ from the declared tiles")
    a, w = memoryview(activation).cast("b"), memoryview(weight).cast("b")
    out = bytearray()
    for row in range(m):
        for col in range(n):
            dot = sum(a[row * k + i] * w[col * k + i if transposed else i * n + col] for i in range(k))
            out.extend(dot.to_bytes(4, "little", signed=True))
    return bytes(out)


def _fp8_units(bits):
    """Decode E4M3 into integer multiples of 2^-9 on the finite-normal-or-zero domain."""
    exponent = (bits >> 3) & 15
    if exponent == 15:
        raise ValueError("FP8 exponent 15 is outside the selected operand domain")
    if exponent == 0:
        return 0
    magnitude = (8 + (bits & 7)) << (exponent - 1)
    return -magnitude if bits & 128 else magnitude


def _round_acc(value):
    """Round an exact multiple of 2^-18 to eight significant bits, ties to even."""
    magnitude = abs(value)
    shift = max(0, magnitude.bit_length() - 8)
    if shift:
        truncated, remainder = divmod(magnitude, 1 << shift)
        halfway = 1 << (shift - 1)
        magnitude = (truncated + (remainder > halfway or (remainder == halfway and truncated % 2))) << shift
    magnitude = min(magnitude, 255 << 138)  # largest finite BF16, in units of 2^-18
    return -magnitude if value < 0 else magnitude


def _bf16_word(units):
    if units == 0:
        return 0
    magnitude = abs(units)
    top = magnitude.bit_length() - 1
    return ((units < 0) << 15) | ((top - 18 + 127) << 7) | (((magnitude << 7) >> top) & 127)


def tile_product(activation, weight, m, n, k, transposed):
    """Raw FP8 input bytes to row-major little-endian BF16 output bytes."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected raw FP8 bytes for both operands")
    if len(activation) != m * k or len(weight) != k * n:
        raise ValueError("operand byte counts differ from the declared tiles")
    lhs = [_fp8_units(x) for x in activation]
    rhs = [_fp8_units(x) for x in weight]
    result = bytearray()
    for row in range(m):
        for col in range(n):
            acc = 0
            for i in range(k):
                w = rhs[col * k + i if transposed else i * n + col]
                acc = _round_acc(acc + lhs[row * k + i] * w)
            result.extend(_bf16_word(acc).to_bytes(2, "little"))
    return bytes(result)


def _exact_exponent(magnitude):
    """floor(log2(magnitude)) of a positive Fraction, without floating point."""
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    return exponent if Fraction(2) ** exponent <= magnitude else exponent - 1


def _e4m3_exact(code):
    """An E4M3FN code as an exact Fraction. NaN codes are outside the operand domain."""
    if code & 0x7F == 0x7F:
        raise ValueError("E4M3FN NaN is outside the declared operand domain")
    exponent, fraction = (code >> 3) & 15, code & 7
    if exponent == 0:
        magnitude = Fraction(fraction, 512)
    else:
        magnitude = Fraction(8 + fraction, 8) * Fraction(2) ** (exponent - 7)
    return -magnitude if code & 128 else magnitude


def _bf16_exact(word):
    exponent, fraction = (word >> 7) & 255, word & 127
    if exponent == 255:
        raise ValueError("a nonfinite BF16 accumulator is outside the declared domain")
    if exponent == 0:
        if fraction:
            raise ValueError("BF16 subnormal accumulator behavior is not declared by the spec")
        return Fraction(0)
    magnitude = Fraction(128 + fraction, 128) * Fraction(2) ** (exponent - 127)
    return -magnitude if word & 0x8000 else magnitude


def _bf16_bits(value):
    if value == 0:
        return 0
    magnitude = abs(value)
    exponent = _exact_exponent(magnitude)
    fraction = int(magnitude / Fraction(2) ** exponent * 128) - 128
    return ((value < 0) << 15) | ((exponent + 127) << 7) | fraction


def _round_lane(value, exponent_bits, fraction_bits):
    """Round to nearest even at (exponent_bits, fraction_bits). Outside the normal range of an
    IEEE-style bias the declared policy says nothing, so such a value is refused."""
    if value == 0:
        return value
    bias = (1 << (exponent_bits - 1)) - 1
    magnitude = abs(value)
    if _exact_exponent(magnitude) < 1 - bias:
        raise ValueError(f"lane value {value} is below the normal range of E{exponent_bits}M{fraction_bits}; "
                         "subnormal lane behavior is not declared by the spec")
    quantum = Fraction(2) ** (_exact_exponent(magnitude) - fraction_bits)
    rounded = round(magnitude / quantum) * quantum  # Fraction rounds half to even
    if _exact_exponent(rounded) > bias:
        raise ValueError(f"lane value {value} overflows E{exponent_bits}M{fraction_bits}; "
                         "lane overflow behavior is not declared by the spec")
    return rounded if value > 0 else -rounded


def _truncate_product(value, fraction_bits):
    if value == 0:
        return value
    magnitude = abs(value)
    quantum = Fraction(2) ** (_exact_exponent(magnitude) - fraction_bits)
    truncated = (magnitude // quantum) * quantum
    return truncated if value > 0 else -truncated


def block_scaled_tile_product(lhs, lhs_scale, rhs, rhs_scale, acc, m, n, k, schedule, fraction_bits):
    """One mesh window: E4M3 codes with per-row and per-column E8M0 scales, accumulated into BF16.

    Implements the declared policy only: truncated products, both lane inputs rounded to nearest
    even at the lane precision of schedule[k], exact addition, the scaled window sum rounded to
    BF16 and BF16 accumulation. Inputs whose result depends on an unresolved item are refused:
    lane values outside the normal range, products outside the normal range of every lane,
    scale products beyond E8M0, and lane sums whose rounding would change the result.
    """
    if not all(isinstance(x, bytes) for x in (lhs, lhs_scale, rhs, rhs_scale, acc)):
        raise ValueError("expected raw E4M3 codes, E8M0 scales and BF16 words")
    if (len(lhs) != m * k or len(rhs) != k * n or len(lhs_scale) != m or len(rhs_scale) != n
            or len(acc) != 2 * m * n or len(schedule) != k):
        raise ValueError("operand byte counts differ from the declared tiles")
    narrowest = min(bits for bits, _ in schedule)
    bias = (1 << (narrowest - 1)) - 1
    floor, ceiling = Fraction(2) ** (1 - bias), Fraction(2) ** (bias + 1)
    a = [_e4m3_exact(x) for x in lhs]
    b = [_e4m3_exact(x) for x in rhs]
    if 255 in lhs_scale or 255 in rhs_scale:
        raise ValueError("nonfinite E8M0 scales are outside the declared domain")
    words = memoryview(acc).cast("H")
    result = bytearray()
    for row in range(m):
        for col in range(n):
            products = [_truncate_product(a[row * k + i] * b[i * n + col], fraction_bits) for i in range(k)]
            if any(p and not floor <= abs(p) < ceiling for p in products):
                raise ValueError("a product outside the normal range of every lane depends on an undeclared "
                                 "product floor or saturation")
            literal = rounded = Fraction(0)
            for product, (exponent_bits, lane_bits) in zip(products, schedule, strict=True):
                term = _round_lane(product, exponent_bits, lane_bits)
                literal = _round_lane(literal, exponent_bits, lane_bits) + term
                rounded = _round_lane(_round_lane(rounded, exponent_bits, lane_bits) + term, exponent_bits, lane_bits)
            exponent = lhs_scale[row] + rhs_scale[col] - 254
            if not -127 <= exponent <= 127:
                raise ValueError("the scale product leaves the E8M0 range")
            tiles = {_round_lane(Fraction(2) ** exponent * total, 8, 7) for total in (literal, rounded)}
            if len(tiles) != 1:
                raise ValueError("the result depends on whether an exact lane sum is rounded to its lane")
            value = _round_lane(_bf16_exact(words[row * n + col]) + tiles.pop(), 8, 7)
            result.extend(_bf16_bits(value).to_bytes(2, "little"))
    return bytes(result)


@dataclass(frozen=True)
class BlockScaledTileSignature:
    """The dense tensor ABI of one block-scaled mesh window admitted by the numerical contract."""

    mnk: tuple[int, int, int]
    element: str
    scale: str
    result: str
    schedule: tuple[tuple[int, int], ...]
    fraction_bits: int

    @property
    def shapes(self):
        """lhs [m,k], lhs scale [K/block][m], rhs [k,n], rhs scale [K/block][n], acc and result [m,n]."""
        m, n, k = self.mnk
        return (m, k), (1, m), (k, n), (1, n), (m, n), (m, n)


_LANE_MODEL = {
    "engine": "block_scaled_lane_reference",
    "lane": {"precision": "lane_precision_by_mesh", "index": "k mod mesh_dim", "operand_rounding": "rne",
             "addition": "exact"},
    "tile": {"window": "mesh_dim", "scale": "operand_scale product", "rounding": "bf16_rne",
             "accumulation": "bf16_rne"},
}


def block_scaled_tile_signatures(design):
    """Mesh-window ops for mappings whose policy carries the structured block-scaled lane model."""
    signatures = {}
    for name, mapping in design.software["mappings"].items():
        policy = design.reduction_policy(name)
        model = policy.get("model")
        if not isinstance(model, dict) or {key: model.get(key) for key in _LANE_MODEL} != _LANE_MODEL:
            continue
        product = model.get("product")
        if (not isinstance(product, dict) or set(product) != {"rounding", "fraction_bits", "exponent_clamp"}
                or product["rounding"] != "truncate" or product["exponent_clamp"] is not False
                or type(product["fraction_bits"]) is not int or not 0 <= product["fraction_bits"] <= 7):
            continue
        reduction = design.numerics["reductions"][mapping["reduction"]]
        formats = design.numerics["formats"]
        selected = next((p for p in policy.get("projection_formats", ())
                         if p.get("name") == policy.get("selected_projection")), None)
        scale = policy.get("operand_scale", {})
        mesh = design.software.get("configuration", {}).get("mesh_dim")
        schedule = policy.get("lane_precision_by_mesh", {}).get(str(mesh))
        m, n, k = mapping["tile"]
        if (selected is None or selected.get("payload_kind") != "encoded_float"
                or selected.get("elements_per_byte") != 1
                or selected.get("operand") != {"name": "fp8.e4m3.raw", "bits": 8}
                or formats[reduction["operand"]] != {"kind": "floating", "name": "fp8.e4m3.raw", "bits": 8}
                or any(formats[reduction[r]] != {"kind": "floating", "name": "bf16.raw", "bits": 16}
                       for r in ("accumulator", "result"))
                or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
                or mapping["transpose_weights"] is not False
                or (scale.get("codec"), scale.get("bias"), scale.get("nonfinite_code")) != ("E8M0", 127, 255)
                or scale.get("elements") != policy.get("scale_block")
                or not isinstance(schedule, list) or len(schedule) != k or k != mesh
                or policy["scale_block"] % k
                or not all(isinstance(lane, list) and len(lane) == 2 and all(type(v) is int for v in lane)
                           and 2 <= lane[0] <= 8 and 0 <= lane[1] <= 7 for lane in schedule)):
            continue
        if not name.isascii() or not name.isidentifier():
            raise ValueError("invalid virtual mapping identifier")
        signatures[name] = BlockScaledTileSignature(
            (m, n, k), "f8E4M3FN", "f8E8M0FNU", "bf16", tuple(map(tuple, schedule)), product["fraction_bits"])
    return signatures


@dataclass(frozen=True)
class VirtualTileSignature:
    """The dense tensor ABI of a pure tile admitted by the numerical contract."""

    mnk: tuple[int, int, int]
    transposed: bool
    element: str
    result: str

    @property
    def shapes(self):
        m, n, k = self.mnk
        return (m, k), (n, k) if self.transposed else (k, n), (m, n)


def virtual_tile_signatures(design):
    """Derive the set of pure reduction ops eligible for virtual dialect generation."""
    signatures = {}
    for name, mapping in design.software["mappings"].items():
        policy = design.reduction_policy(name)
        integer = policy.get("model") == {"engine": "integer_reference"}
        if not integer and (policy.get("model") != {"engine": "finite_binary_reference"}
                or policy.get("internal_arithmetic") != {
                    "operand_domain": {"exponent_range": [1, 14], "signed_zero": True},
                    "addend_domain": "finite_normal_or_zero", "output_overflow": "finite_bf16_clamp"}
                or policy.get("subnormal_operand_flush") is not True
                or [policy.get(key) for key in ("operand_dtype", "accumulator_dtype", "readout_dtype", "product_rounding",
                                                "rounding", "reduction_order", "reduction_cadence")]
                != ["fp8_e4m3", "bf16", "bf16", "accumulator_format", "rne", "index_sequential", "per_step"]
                or any(policy.get(key) != {"nonfinite": "forbid"} for key in ("input_domain", "output_domain"))):
            continue
        element, result = ("i8", "i32") if integer else ("f8E4M3FN", "bf16")
        reduction = design.numerics["reductions"][mapping["reduction"]]
        formats = [design.numerics["formats"][reduction[r]] for r in ("operand", "partial_sum", "accumulator", "result")]
        if integer:
            if (mapping["result"].get("readout") != {"dtype": "sint", "bits": 32}
                    or not bounded_signed_dot(design, name, mapping["tile"][2])):
                continue
        elif ([(f["kind"], f.get("name"), f["bits"]) for f in formats] !=
              [("floating", "fp8.e4m3.raw", 8)] + [("floating", "bf16.raw", 16)] * 3
              or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
              or [s["role"] for s in mapping["stages"]] !=
                 ["load_weights", "first_product", "next_product", "readout"]):
            continue
        if not name.isascii() or not name.isidentifier():
            raise ValueError("invalid virtual mapping identifier")
        signatures[name] = VirtualTileSignature(tuple(mapping["tile"]), mapping["transpose_weights"], element, result)
    return signatures


def _tensor_constraint(name, dtype, rows, cols):
    ranked = "::llvm::cast<::mlir::RankedTensorType>($_self)"
    constraint = f"!{ranked}.getEncoding() && {ranked}.getShape() == ::llvm::ArrayRef<int64_t>({{{rows}, {cols}}})"
    return f'def {name} : RankedTensorOf<[{dtype}], [CPred<"{constraint}">]>;'


def _block_scaled_files(design, signatures):
    dialect = design.name + "_tile"
    roles = ("lhs", "lhs_scale", "rhs", "rhs_scale", "acc")
    helpers = (_exact_exponent, _e4m3_exact, _bf16_exact, _bf16_bits, _round_lane, _truncate_product,
               block_scaled_tile_product)
    unresolved = design.reduction_policy(next(iter(signatures)))["model"].get("unresolved", [])
    module = [
        "from fractions import Fraction",
        "from xdsl.dialects.builtin import TensorType, bf16, f8E4M3FN, f8E8M0FNU",
        "from xdsl.ir import Dialect",
        "from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def, traits_def",
        "from xdsl.traits import Pure",
        "from xdsl.interpreter import InterpreterFunctions, impl, register_impls",
        "# Refused because the numerical policy leaves them unresolved:",
        *(f"#   {item}" for item in unresolved),
        *(inspect.getsource(f) for f in helpers),
    ]
    td = [
        'include "mlir/IR/OpBase.td"',
        'include "mlir/Interfaces/SideEffectInterfaces.td"',
        f'def Tile : Dialect {{ let name = "{dialect}"; let cppNamespace = "::{dialect}"; }}',
    ]
    classes, impls, files = [], [], {}
    for name, signature in signatures.items():
        m, n, k = signature.mnk
        cls = "Tile_" + name
        classes.append(cls)
        dtypes = (signature.element, signature.scale, signature.element, signature.scale, signature.result,
                  signature.result)
        module.extend(["@irdl_op_definition", f"class {cls}(IRDLOperation):", f'    name = "{dialect}.{name}"',
                       *(f"    {role} = operand_def(TensorType({dtype}, {shape}))"
                         for role, dtype, shape in zip(roles, dtypes, signature.shapes, strict=False)),
                       f"    value = result_def(TensorType({signature.result}, {signature.shapes[-1]}))",
                       "    traits = traits_def(Pure())"])
        impls.extend([f"    @impl({cls})", f"    def eval_{name}(self, interpreter, op, args):",
                      f"        return (block_scaled_tile_product(*args, {m}, {n}, {k}, {signature.schedule!r}, "
                      f"{signature.fraction_bits}),)"])
        types = []
        for index, ((rows, cols), dtype) in enumerate(zip(signature.shapes, dtypes, strict=True)):
            types.append(f"{cls}_T{index}")
            td.append(_tensor_constraint(types[-1], dtype.upper(), rows, cols))
        td.extend([f'def {cls} : Op<Tile, "{name}", [Pure]> {{',
                   f'  let summary = "One {k}-deep mesh window of E4M3 codes with E8M0 row and column scales, '
                   f'accumulated into BF16";',
                   "  let arguments = (ins " + ", ".join(f"{t}:${r}" for t, r in zip(types, roles, strict=False)) + ");",
                   f"  let results = (outs {types[-1]}:$value);", "}"])
        tensors = [f"tensor<{r}x{c}x{t}>" for (r, c), t in zip(signature.shapes, dtypes, strict=True)]
        params = ", ".join(f"%{r}: {t}" for r, t in zip(roles, tensors, strict=False))
        files[f"tests/tile/{name}.mlir"] = (
            f"module {{\n  func.func @{name}({params}) -> {tensors[-1]} {{\n"
            f'    %v = "{dialect}.{name}"(' + ", ".join(f"%{r}" for r in roles) + ") : ("
            + ", ".join(tensors[:-1]) + f") -> {tensors[-1]}\n    func.return %v : {tensors[-1]}\n  }}\n}}"
        )
        # Each case sets one product in the last output cell and leaves every other product zero.
        # The expected words follow from the declared truncation and BF16 encoding alone.
        exact = Fraction(13, 8) * Fraction(11, 8)
        quantum = Fraction(2) ** (_exact_exponent(exact) - signature.fraction_bits)
        truncated, nearest = _bf16_bits(exact // quantum * quantum), _bf16_bits(round(exact / quantum) * quantum)
        cases = {
            "unit_scale": (0x38, 0xC0, 127, 127, 0, 0xC000),  # +1 * -2 = -2
            "block_scales": (0x38, 0xC0, 129, 126, 0, 0xC080),  # 2^2 * 2^-1 * -2 = -4
            "bf16_accumulate": (0x38, 0xC0, 127, 127, 0x3F80, 0xBF80),  # 1 + -2 = -1
            "truncated_product": (0x3D, 0x3B, 127, 127, 0, truncated),  # 1.625 * 1.375
        }
        files[f"tests/tile/test_{name}.py"] = f'''import subprocess
import sys
from pathlib import Path

import pytest

# (lhs code, rhs code, lhs scale, rhs scale, accumulator word, expected word) for output [{m - 1}, {n - 1}]
CASES = {cases!r}
# Rounding the same product to nearest instead of truncating would give {nearest:#06x}.
NEAREST_PRODUCT = {nearest:#06x}


@pytest.mark.parametrize("case", sorted(CASES))
def test_window(tmp_path, case):
    root = Path(__file__).resolve().parents[2]
    a, w, a_scale, w_scale, acc_word, expected = CASES[case]
    lhs, rhs = bytearray({m * k}), bytearray({k * n})
    lhs[{(m - 1) * k}], rhs[{n - 1}] = a, w
    lhs_scale, rhs_scale = bytearray([127] * {m}), bytearray([127] * {n})
    lhs_scale[{m - 1}], rhs_scale[{n - 1}] = a_scale, w_scale
    acc = bytearray({2 * m * n})
    acc[{2 * (m * n - 1)}:] = acc_word.to_bytes(2, "little")
    paths = [tmp_path / f"{{role}}.bin" for role in {roles!r}]
    for path, data in zip(paths, (lhs, lhs_scale, rhs, rhs_scale, acc)):
        path.write_bytes(data)
    out = tmp_path / "result.bin"
    subprocess.run([sys.executable, root / "tools/run_tile.py",
                    root / "tests/tile/{name}.mlir", "{name}", *paths, out], check=True)
    assert out.read_bytes() == bytes({2 * (m * n - 1)}) + expected.to_bytes(2, "little")
    assert case != "truncated_product" or expected != NEAREST_PRODUCT
'''
    module.extend([f'Tile = Dialect("{dialect}", [{", ".join(classes)}], [])',
                   "@register_impls", "class TileFunctions(InterpreterFunctions):", *impls])
    files["dialect/tile/tile.py"] = "\n".join(module)
    files["dialect/tile/Tile.td"] = "\n".join(td)
    return files


def virtual_files(design):
    signatures = virtual_tile_signatures(design)
    scaled = block_scaled_tile_signatures(design)
    if signatures and scaled:
        raise ValueError("a design mixes plain and block-scaled virtual tiles")
    if scaled:
        return _block_scaled_files(design, scaled)
    if not signatures:
        return {}
    first = next(iter(signatures.values()))
    element, result = first.element, first.result
    integer = element == "i8"
    dialect = design.name + "_tile"
    impl = integer_tile_product if integer else tile_product
    helpers = (integer_tile_product,) if integer else (_fp8_units, _round_acc, _bf16_word, tile_product)
    module = [
        f'from xdsl.dialects.builtin import TensorType, {element}, {result}',
        'from xdsl.ir import Dialect',
        'from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def, traits_def',
        'from xdsl.traits import Pure',
        'from xdsl.interpreter import InterpreterFunctions, impl, register_impls',
        *(inspect.getsource(f) for f in helpers),
    ]
    td = [
        'include "mlir/IR/OpBase.td"',
        'include "mlir/Interfaces/SideEffectInterfaces.td"',
        f'def Tile : Dialect {{ let name = "{dialect}"; let cppNamespace = "::{dialect}"; }}',
    ]
    classes, impls, files = [], [], {}
    for name, signature in signatures.items():
        m, n, k = signature.mnk
        transposed = signature.transposed
        shapes = signature.shapes
        cls = "Tile_" + name
        classes.append(cls)
        module.extend(["@irdl_op_definition", f"class {cls}(IRDLOperation):", f'    name = "{dialect}.{name}"',
                       f'    lhs = operand_def(TensorType({element}, {shapes[0]}))',
                       f'    rhs = operand_def(TensorType({element}, {shapes[1]}))',
                       f'    value = result_def(TensorType({result}, {shapes[2]}))', '    traits = traits_def(Pure())'])
        impls.extend([f"    @impl({cls})", f"    def eval_{name}(self, interpreter, op, args):",
                      f"        return ({impl.__name__}(*args, {m}, {n}, {k}, {transposed}),)"])
        types = []
        for index, ((rows, cols), dtype) in enumerate(zip(shapes, [element.upper(), element.upper(), result.upper()], strict=True)):
            ty = f"{cls}_T{index}"
            ranked = "::llvm::cast<::mlir::RankedTensorType>($_self)"
            constraint = f"!{ranked}.getEncoding() && {ranked}.getShape() == ::llvm::ArrayRef<int64_t>({{{rows}, {cols}}})"
            td.append(f'def {ty} : RankedTensorOf<[{dtype}], [CPred<"{constraint}">]>;')
            types.append(ty)
        td.extend([f'def {cls} : Op<Tile, "{name}", [Pure]> {{',
                   f'  let arguments = (ins {types[0]}:$lhs, {types[1]}:$rhs);',
                   f'  let results = (outs {types[2]}:$value);', '}'])
        lhs, rhs, out = [f'tensor<{r}x{c}x{t}>' for (r, c), t in zip(shapes, [element, element, result], strict=True)]
        files[f"tests/tile/{name}.mlir"] = (
            f'module {{\n  func.func @{name}(%a: {lhs}, %w: {rhs}) -> {out} {{\n'
            f'    %v = "{dialect}.{name}"(%a, %w) : ({lhs}, {rhs}) -> {out}\n    func.return %v : {out}\n  }}\n}}'
        )
        # One nonzero pair picks out a single output cell, giving the OOT an
        # executable oracle independent of the implementation of the reduction.
        positive_one, negative_two = (1, 0xfe) if integer else (0x38, 0xc0)
        expected_word = (-2).to_bytes(4, "little", signed=True) if integer else (0xc000).to_bytes(2, "little")
        files[f"tests/tile/test_{name}.py"] = f'''import subprocess
import sys
from pathlib import Path


def test_product(tmp_path):
    root = Path(__file__).resolve().parents[2]
    activation, weight = bytearray({m * k}), bytearray({k * n})
    activation[{(m - 1) * k}] = {hex(positive_one)}  # +1
    weight[{(n - 1) * k if transposed else n - 1}] = {hex(negative_two)}  # -2
    a, w, out = [tmp_path / f for f in ("a.bin", "w.bin", "result.bin")]
    a.write_bytes(activation)
    w.write_bytes(weight)
    subprocess.run([sys.executable, root / "tools/run_tile.py",
                    root / "tests/tile/{name}.mlir", "{name}", a, w, out], check=True)
    assert out.read_bytes() == bytes({len(expected_word) * (m * n - 1)}) + {expected_word!r}
'''
    module.extend([f'Tile = Dialect("{dialect}", [{", ".join(classes)}], [])',
                   '@register_impls', 'class TileFunctions(InterpreterFunctions):', *impls])
    files["dialect/tile/tile.py"] = "\n".join(module)
    files["dialect/tile/Tile.td"] = "\n".join(td)
    return files


TILE_CMAKE = """
set(LLVM_TARGET_DEFINITIONS ${CMAKE_CURRENT_SOURCE_DIR}/../tile/Tile.td)
mlir_tablegen(TileDialect.h.inc -gen-dialect-decls)
mlir_tablegen(TileDialect.cpp.inc -gen-dialect-defs)
mlir_tablegen(TileOps.h.inc -gen-op-decls)
mlir_tablegen(TileOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(TileIncGen)
add_executable(tile-opt ../tile/tile-opt.cpp)
add_dependencies(tile-opt TileIncGen)
llvm_update_compile_flags(tile-opt)
target_link_libraries(tile-opt PRIVATE MLIROptLib MLIRFuncDialect MLIRIR)
"""


def native_driver(target):
    return """#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "TileDialect.h.inc"
#define GET_OP_CLASSES
#include "TileOps.h.inc"
#include "TileDialect.cpp.inc"
#define GET_OP_CLASSES
#include "TileOps.cpp.inc"
using namespace TARGET_tile;
void Tile::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TileOps.cpp.inc"
  >();
}
int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<Tile, mlir::func::FuncDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Virtual tile verifier", registry));
}""".replace("TARGET", target)
