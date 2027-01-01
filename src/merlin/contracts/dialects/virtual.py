"""Generate typed, pre-allocation contraction ops from a mapping and its numerical contract."""

import ast
import inspect
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..numerics import anchored, mx_block
from ..numerics.arithmetic import bounded_signed_dot
from ..numerics.declarations import BF16, E2M1, E3M2, E4M3, Codebook
from ..numerics.packed_storage import launch_storage, packed_reductions
from ..numerics.recipes import PROVED_EXPONENT_RANGES

if TYPE_CHECKING:
    from ..model import Design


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


def _fp8_units(bits, high):
    """Decode E4M3 into integer multiples of 2^-9 on the finite-normal-or-zero domain."""
    exponent = (bits >> 3) & 15
    if exponent > high:
        raise ValueError(f"FP8 exponent {exponent} is outside the selected operand domain")
    if bits & 127 == 127:
        raise ValueError("FP8 NaN is outside the selected operand domain")
    if exponent == 0:
        return 0
    magnitude = (8 + (bits & 7)) << (exponent - 1)
    return -magnitude if bits & 128 else magnitude


def _bf16_units(word):
    """Decode a finite normal BF16 word or signed zero into integer multiples of 2^-133."""
    exponent = (word >> 7) & 255
    if word & 0x7fff == 0:
        return 0
    if not 1 <= exponent <= 254:
        raise ValueError("a BF16 seed is finite normal or signed zero")
    magnitude = (128 + (word & 127)) << (exponent - 1)
    return -magnitude if word & 32768 else magnitude


def _round_acc(value):
    """Round an exact multiple of 2^-133 to eight significant bits, ties to even."""
    magnitude = abs(value)
    shift = max(0, magnitude.bit_length() - 8)
    if shift:
        truncated, remainder = divmod(magnitude, 1 << shift)
        halfway = 1 << (shift - 1)
        magnitude = (truncated + (remainder > halfway or (remainder == halfway and truncated % 2))) << shift
    magnitude = min(magnitude, 255 << 253)  # largest finite BF16, in units of 2^-133
    return -magnitude if value < 0 else magnitude


def _bf16_word(units):
    if units == 0:
        return 0
    magnitude = abs(units)
    top = magnitude.bit_length() - 1
    return ((units < 0) << 15) | ((top - 133 + 127) << 7) | (((magnitude << 7) >> top) & 127)


def tile_product(activation, weight, m, n, k, transposed, *seeds, high=14):
    """Accumulate raw FP8 products from an optional little-endian BF16 tile. No operand exponent exceeds ``high``."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected raw FP8 bytes for both operands")
    if len(activation) != m * k or len(weight) != k * n:
        raise ValueError("operand byte counts differ from the declared tiles")
    if len(seeds) > 1 or seeds and (not isinstance(seeds[0], bytes) or len(seeds[0]) != 2 * m * n):
        raise ValueError("expected an optional BF16 seed tile")
    seed = seeds[0] if seeds else bytes(2 * m * n)
    lhs = [_fp8_units(x, high) for x in activation]
    rhs = [_fp8_units(x, high) for x in weight]
    result = bytearray()
    for row in range(m):
        for col in range(n):
            offset = 2 * (row * n + col)
            word = int.from_bytes(seed[offset:offset + 2], "little")
            acc = _bf16_units(word)
            negative_zero = word == 0x8000
            for i in range(k):
                w = rhs[col * k + i if transposed else i * n + col]
                product = lhs[row * k + i] * w
                if product:
                    # Align 2^-18 products to the seed's 2^-133 units.
                    acc = _round_acc(acc + (product << 115))
                    negative_zero = False
            result.extend((0x8000 if negative_zero else _bf16_word(acc)).to_bytes(2, "little"))
    return bytes(result)


@dataclass(frozen=True)
class VirtualTileSignature:
    """The dense tensor ABI of a pure tile admitted by the numerical contract."""

    mnk: tuple[int, int, int]
    transposed: bool
    element: str
    result: str
    lane_precision: tuple[tuple[int, int], ...] = ()
    packed_format: str = ""
    seeded: bool = False
    max_exponent: int = 0
    codebook: Codebook | None = None

    def check_finite_operand(self, data: bytes) -> None:
        """Check raw E4M3FN codes with the same domain and flush rules as the tile."""
        if self.element != "f8E4M3FN" or [1, self.max_exponent] not in PROVED_EXPONENT_RANGES:
            raise ValueError("tile has no proved finite E4M3FN operand domain")
        for code in set(data):
            _fp8_units(code, self.max_exponent)

    @property
    def shapes(self):
        m, n, k = self.mnk
        if self.packed_format:
            metadata = 2 * (k // (2 * len(self.lane_precision)))
            if self.codebook:
                metadata += self.codebook.table_bytes
            return (1, m // 2 * (k + metadata)), (1, n // 2 * (k + metadata)), (m, n)
        if self.lane_precision:
            return (m, k + 1), (k + 1, n), (m, n)
        return (m, k), (n, k) if self.transposed else (k, n), (m, n)


def _anchored_signature(design, name, mapping):
    policy = design.reduction_policy(name)
    if policy.get("model") != {"engine": "anchored_integer_dot", "version": 47}:
        return None
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = [design.numerics["formats"][reduction[role]] for role in ("operand", "accumulator", "result")]
    if (mapping["operation"] != "matmul" or min(mapping["tile"]) <= 0
            or not mapping["transpose_weights"]
            or not E4M3.matches(formats[0]) or not all(BF16.matches(f) for f in formats[1:])
            or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or [policy.get(key) for key in ("operand_dtype", "accumulator_dtype", "readout_dtype",
                                            "reduction_cadence", "reduction_order")]
                != ["fp8_e4m3", "bf16", "bf16", "per_instruction", "index_sequential"]
            or [stage["role"] for stage in mapping["stages"]]
                != ["load_weights", "load_seed", "first_product", "next_product", "readout"]
            or policy.get("accumulation") != {
                "alignment": "truncating", "continuation": "seed_previous_bf16", "instruction_k": mapping["tile"][2],
                "headroom_bits": (mapping["tile"][2] + 1).bit_length() + 1, "aligned_fraction_bits": 31,
                "normalization": "short_sum", "overflow": "wrap_i32", "readout": "bf16_rne", "tail": "positive_zero",
            }
            or policy.get("encoding", {}).get("admitted_codes") != [[0, 0], [8, 126], [136, 254]]):
        return None
    return VirtualTileSignature(tuple(mapping["tile"]), True, "f8E4M3FN", "bf16", seeded=True)


def _fits_window(design: "Design", mapping: str, shape: tuple[int, int, int]) -> bool:
    try:
        return bool(launch_storage(design, mapping, shape)["fits"])
    except (ValueError, KeyError, TypeError):
        return False


def mx_fp8_tile_signature(design, mapping):
    """Admit the selected finite MXFP8 ABI with explicit code and scale bytes."""
    row = design.software["mappings"].get(mapping)
    if row is None or design.reduction_policy(mapping) != {
        "model": {"engine": "mx_fp8_block_reference", "version": 1},
        "activation": "e4m3_codes_with_final_e8m0_column",
        "weight": "e4m3_codes_with_final_e8m0_row",
        "result": "bf16",
        "product": "truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448",
        "input_domain": "finite_e4m3_codes_and_finite_e8m0_scales",
        "scale_domain": "paired_exponent_in_normal_range",
        "output_domain": "normal_or_zero_bf16",
    }:
        return None
    reduction = design.numerics["reductions"][row["reduction"]]
    operand, accumulator, result = (design.numerics["formats"][reduction[role]]
                                    for role in ("operand", "accumulator", "result"))
    profile = design.numerics["policy"]
    m, n, k = row["tile"]
    lanes = profile.get("lane_precision_by_mesh", {}).get(str(k), [])
    if (row["operation"] != "matmul" or row["transpose_weights"] or min(m, n, k) <= 0 or k != design.software["configuration"].get("mesh_dim")
            or row["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or not E4M3.matches(operand) or not BF16.matches(accumulator) or not BF16.matches(result)
            or profile.get("selected_projection") != "fp8" or profile.get("scale_block") != 2 * k
            or len(lanes) != k or any(lane not in ([4, 4], [4, 5], [4, 6], [8, 7]) for lane in lanes)
            or lanes[-1] != [8, 7]
            or not {"bind_scales", "bind_scale_strides", "bounds", "operands", "result", "compute"}
            <= {stage["role"] for stage in row["stages"]}):
        return None
    scale = profile.get("operand_scale", {})
    if (scale.get("codec"), scale.get("bias"), scale.get("elements"), scale.get("nonfinite_code")) != (
        "E8M0", 127, 2 * k, 255,
    ):
        return None
    if not _fits_window(design, mapping, (m, n, 2 * k)):
        return None
    return VirtualTileSignature((m, n, 2 * k), False, "i8", "bf16", tuple(tuple(lane) for lane in lanes))


def _mx_packed_signature(design, name, mapping):
    policy = design.reduction_policy(name)
    if policy.get("model") != {"engine": "mx_packed_block_reference", "version": 1}:
        return None
    fmt = policy.get("format")
    encoding = {"fp4": E2M1, "fp6_lut": E3M2}.get(fmt)
    if not encoding:
        return None
    operand_name, bits = encoding.name, encoding.bits
    profile = design.numerics["policy"]
    try:
        descriptor = packed_reductions(design.numerics)[mapping["reduction"]]
    except (ValueError, KeyError):
        return None
    if descriptor.operand != encoding or descriptor.elements_per_byte != 2:
        return None
    mode, codebook = descriptor.config_code, descriptor.codebook_bytes
    if bool(codebook) != (fmt == "fp6_lut"):
        return None
    tile = None
    if codebook:
        tile = Codebook.from_record(policy.get("tile_codebook"))
        if (tile.group_size != descriptor.elements_per_byte or tile.activation_fit != "group" or tile.weight_fit != "group"
                or tile.entries != descriptor.codebook_entries or tile.entry_bits != bits or tile.table_bytes != codebook):
            return None
    product = "truncate_to_3_fraction_bits"
    if codebook:
        product += "_saturate_at_448"
    if policy != {"model": {"engine": "mx_packed_block_reference", "version": 1}, "format": fmt,
                  "execute_format": mode, "codebook_bytes_per_pair": codebook,
                  **({"tile_codebook": tile.record()} if tile else {}),
                  "product": product,
                  "layout": "codes_then_e8m0_then_codebook", "activation_pairs": "rows", "weight_pairs": "columns",
                  "scale_domain": "paired_exponent_in_normal_range", "output_domain": "normal_or_zero_bf16"}:
        return None
    topology = design.software["configuration"].get("mesh_dim")
    profile = design.numerics["policy"]
    lanes = profile.get("lane_precision_by_mesh", {}).get(str(topology), [])
    scale = profile.get("operand_scale", {})
    reduction = design.numerics["reductions"][mapping["reduction"]]
    operand = design.numerics["formats"][reduction["operand"]]
    roles = {stage["role"] for stage in mapping["stages"]}
    m, n, k = mapping["tile"]
    required = {"configure", "bind_scales", "bind_scale_strides", "bounds", "operands", "result", "compute"}
    if codebook:
        required.update(("load_activation_codebooks", "bind_weight_codebooks"))
    block = profile.get("scale_block")
    if (not topology or topology not in descriptor.decoder_meshes or block != 2 * topology
            or mapping["operation"] != "matmul" or min(m, n, k) <= 0 or m % 2 or n % 2 or k % block
            or mapping["transpose_weights"]
            or operand.get("name") != operand_name or not encoding.matches(operand)
            or not all(BF16.matches(design.numerics["formats"][reduction[role]]) for role in ("accumulator", "result"))
            or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or (scale.get("codec"), scale.get("bias"), scale.get("elements"), scale.get("nonfinite_code"))
            != ("E8M0", 127, block, 255)
            or len(lanes) != topology or lanes[-1] != [8, 7]
            or any(lane not in ([4, 4], [4, 5], [4, 6], [8, 7]) for lane in lanes)
            or not required <= roles):
        return None
    if not _fits_window(design, name, (m, n, k)):
        return None
    return VirtualTileSignature((m, n, k), False, "i8", "bf16", tuple(map(tuple, lanes)), fmt, codebook=tile)


def virtual_tile_signatures(design: "Design") -> dict[str, VirtualTileSignature]:
    """Derive the set of pure reduction ops eligible for virtual dialect generation."""
    signatures = {}
    for name, mapping in design.software["mappings"].items():
        signature = (_dense_tile_signature(design, name, mapping)
                     or _anchored_signature(design, name, mapping)
                     or mx_fp8_tile_signature(design, name)
                     or _mx_packed_signature(design, name, mapping))
        if signature is None:
            continue
        if not name.isascii() or not name.isidentifier():
            raise ValueError("invalid virtual mapping identifier")
        signatures[name] = signature
    return signatures


def with_tile_reduction(design, mappings, depth):
    """Extend existing tile mappings to a physical K admitted by the same contract."""
    declared = dict(design.software["mappings"])
    names = {}
    for name in mappings:
        mapping = declared[name]
        rows, columns, native_depth = mapping["tile"]
        selected = f"{name}_k{depth}" if depth != native_depth else name
        updated = {**mapping, "tile": [rows, columns, depth]}
        if selected in declared and declared[selected] != updated:
            raise ValueError(f"{selected} already declares a different mapping")
        declared[selected] = updated
        names[name] = selected
    expanded = replace(design, software={**design.software, "mappings": declared})
    allowed = virtual_tile_signatures(expanded)
    if any(name not in allowed or allowed[name].mnk[-1] != depth for name in names.values()):
        raise ValueError(f"physical K{depth} does not fit the selected tile contracts")
    return expanded, names


def is_anchored(design, mapping):
    return design.reduction_policy(mapping).get("model") == {"engine": "anchored_integer_dot", "version": 47}


def _finite_binary_domain(arithmetic):
    """The executable reference accepts complete normal ranges, including the high fraction bits."""
    if not isinstance(arithmetic, dict) or not isinstance(arithmetic.get("operand_domain"), dict):
        return False
    policy = arithmetic.copy()
    domain = policy.pop("operand_domain").copy()
    if policy != {"addend_domain": "finite_normal_or_zero", "output_overflow": "finite_bf16_clamp"}:
        return False
    # The original reference ABI only carried the exponent interval.
    maximum = domain.pop("max_magnitude_code", 126)
    if type(maximum) is not int or maximum > 126 or domain.get("signed_zero") is not True:
        return False
    for interval in PROVED_EXPONENT_RANGES:
        if domain == {"exponent_range": interval, "signed_zero": True}:
            last = ((interval[1] + 1) << E4M3.fraction_bits) - 1
            return maximum >= min(last, 126)
    return False


def _dense_tile_signature(design, name, mapping):
    """Admit signed integer and ordered finite FP8/BF16 tensor products."""
    policy = design.reduction_policy(name)
    integer = policy.get("model") == {"engine": "integer_reference"}
    if not integer and (policy.get("model") != {"engine": "finite_binary_reference"}
            or not _finite_binary_domain(policy.get("internal_arithmetic"))
            or policy.get("subnormal_operand_flush") is not True
            or [policy.get(key) for key in ("operand_dtype", "accumulator_dtype", "readout_dtype", "product_rounding",
                                            "rounding", "reduction_order", "reduction_cadence")]
            != ["fp8_e4m3", "bf16", "bf16", "accumulator_format", "rne", "index_sequential", "per_step"]
            or any(policy.get(key) != {"nonfinite": "forbid"} for key in ("input_domain", "output_domain"))):
        return None
    roles = [] if integer else [s["role"] for s in mapping["stages"]]
    seeded = roles == ["load_weights", "load_seed", "first_product", "next_product", "readout"]
    element, result = ("i8", "i32") if integer else ("f8E4M3FN", "bf16")
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = [design.numerics["formats"][reduction[r]] for r in ("operand", "partial_sum", "accumulator", "result")]
    if integer:
        if (mapping["result"].get("readout") != {"dtype": "sint", "bits": 32}
                or not bounded_signed_dot(design, name, mapping["tile"][2])):
            return None
    elif (not E4M3.matches(formats[0]) or not all(BF16.matches(f) for f in formats[1:])
          or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
          or not seeded and roles != ["load_weights", "first_product", "next_product", "readout"]):
        return None
    high = 0 if integer else policy["internal_arithmetic"]["operand_domain"]["exponent_range"][1]
    return VirtualTileSignature(tuple(mapping["tile"]), mapping["transpose_weights"], element, result,
                                seeded=seeded, max_exponent=high)


def _implementation(signature):
    m, n, k = signature.mnk
    if signature.packed_format:
        return mx_block.mx_packed_block_product, (m, n, signature.lane_precision, signature.packed_format, k)
    if signature.lane_precision:
        return mx_block.mx_fp8_block_product, (m, n, signature.lane_precision)
    function = integer_tile_product if signature.element == "i8" else tile_product
    return function, (m, n, k, signature.transposed)


def _domain(signature):
    """The operand domain of an FP8 product, which the other tiles do not take."""
    return {"high": signature.max_exponent} if signature.max_exponent else {}


def evaluate_virtual_tile(design, mapping, left: bytes, right: bytes, *seed: bytes) -> bytes:
    """Evaluate bytes using the executable virtual contract selected by the design."""
    signature = virtual_tile_signatures(design).get(mapping)
    if signature is None:
        raise ValueError(f"no executable virtual tile for {design.name}/{mapping}")
    if is_anchored(design, mapping):
        m, n, k = signature.mnk
        return anchored.anchored_tile(left, right, *seed, m=m, n=n, k=k)
    if seed and not signature.seeded:
        raise ValueError(f"{design.name}/{mapping} has no seeded virtual tile")
    evaluate, configuration = _implementation(signature)
    return evaluate(left, right, *configuration, *seed, **_domain(signature))


def evaluate_panels(design, mapping, panels) -> bytes:
    """Compute one output tile over successive panels of k. The sums continue from panel to panel."""
    signature = virtual_tile_signatures(design)[mapping]
    m, n, _ = signature.mnk
    if signature.lane_precision:
        return mx_block.mx_fp8_panels(panels, m, n, signature.lane_precision)
    sums = bytes(m * n * 2)
    for left, right in panels:
        sums = evaluate_virtual_tile(design, mapping, left, right, sums)
    return sums


def sample_virtual_tile(design, mapping, rng):
    """Sample operands for a block-scaled tile, or return None to keep the caller's input policy.

    The block-scaled references (:mod:`merlin.contracts.numerics.mx_block`) are defined on a bounded domain and
    raise outside it, so their tiles cannot be exercised with uniform bytes. ``rng`` is a
    ``numpy.random.Generator``; the arrays have the tile's operand shapes and its ``i8`` element type.
    """
    signature = virtual_tile_signatures(design).get(mapping)
    if signature is None or signature.seeded or not signature.lane_precision:
        return None
    m, n, k = signature.mnk
    bias = design.numerics["policy"]["operand_scale"]["bias"]
    if signature.packed_format:
        operands = mx_block.mx_packed_block_operands(rng, m, n, signature.lane_precision, signature.packed_format,
                                                     k, bias)
    else:
        operands = mx_block.mx_fp8_block_operands(rng, m, n, signature.lane_precision, bias)
    return [operand.reshape(shape).view("int8") for operand, shape in zip(operands, signature.shapes[:2], strict=True)]


def _embed_reference(module, reference):
    """Preserve source and comments, placing future imports before generated code."""
    source = inspect.getsource(reference)
    lines = source.splitlines(keepends=True)
    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            module.insert(0, ast.unparse(stmt))
            lines[stmt.lineno - 1:stmt.end_lineno] = [""] * (stmt.end_lineno - stmt.lineno + 1)
    module.append("".join(lines))


def virtual_files(design):
    signatures = virtual_tile_signatures(design)
    if not signatures:
        return {}
    dialect = design.name + "_tile"
    anchored_names = {name for name in signatures if is_anchored(design, name)}
    implementations = {_implementation(sig)[0] for name, sig in signatures.items() if name not in anchored_names}
    helpers = []
    if integer_tile_product in implementations:
        helpers.append(integer_tile_product)
    if tile_product in implementations:
        helpers.extend((_fp8_units, _bf16_units, _round_acc, _bf16_word, tile_product))
    elements = {dtype for signature in signatures.values() for dtype in (signature.element, signature.result)}
    module = [
        f'from xdsl.dialects.builtin import TensorType, {", ".join(sorted(elements))}',
        'from xdsl.ir import Dialect',
        'from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, opt_operand_def, result_def, traits_def',
        'from xdsl.traits import Pure',
        'from xdsl.interpreter import InterpreterFunctions, impl, register_impls',
        *(inspect.getsource(f) for f in helpers),
    ]
    if {mx_block.mx_fp8_block_product, mx_block.mx_packed_block_product} & implementations:
        _embed_reference(module, mx_block)
    if anchored_names:
        _embed_reference(module, anchored)
    td = [
        'include "mlir/IR/OpBase.td"',
        'include "mlir/Interfaces/SideEffectInterfaces.td"',
        f'def Tile : Dialect {{ let name = "{dialect}"; let cppNamespace = "::{dialect}"; }}',
    ]
    classes, impls, files = [], [], {}
    for name, signature in signatures.items():
        element, result = signature.element, signature.result
        shapes = signature.shapes
        cls = "Tile_" + name
        classes.append(cls)
        module.extend(["@irdl_op_definition", f"class {cls}(IRDLOperation):", f'    name = "{dialect}.{name}"',
                       f'    lhs = operand_def(TensorType({element}, {shapes[0]}))',
                       f'    rhs = operand_def(TensorType({element}, {shapes[1]}))'])
        if signature.seeded:
            module.append(f'    seed = opt_operand_def(TensorType({result}, {shapes[2]}))')
        module.extend([f'    value = result_def(TensorType({result}, {shapes[2]}))', '    traits = traits_def(Pure())'])
        if name in anchored_names:
            m, n, k = signature.mnk
            expression = f"anchored_tile(*args, m={m}, n={n}, k={k})"
        else:
            evaluate, configuration = _implementation(signature)
            expression = (f"{evaluate.__name__}(*args[:2], *{configuration!r}, *args[2:], **{domain!r})"
                          if (domain := _domain(signature)) else f"{evaluate.__name__}(*args, *{configuration!r})")
        impls.extend([f"    @impl({cls})", f"    def eval_{name}(self, interpreter, op, args):",
                      f"        return ({expression},)"])
        types = []
        for index, ((rows, cols), dtype) in enumerate(zip(shapes, [element.upper(), element.upper(), result.upper()], strict=True)):
            ty = f"{cls}_T{index}"
            ranked = "::llvm::cast<::mlir::RankedTensorType>($_self)"
            constraint = f"!{ranked}.getEncoding() && {ranked}.getShape() == ::llvm::ArrayRef<int64_t>({{{rows}, {cols}}})"
            td.append(f'def {ty} : RankedTensorOf<[{dtype}], [CPred<"{constraint}">]>;')
            types.append(ty)
        seed_td = f", Optional<{types[2]}>:$seed" if signature.seeded else ""
        td.extend([f'def {cls} : Op<Tile, "{name}", [Pure]> {{',
                   f'  let arguments = (ins {types[0]}:$lhs, {types[1]}:$rhs{seed_td});',
                   f'  let results = (outs {types[2]}:$value);', '}'])
        lhs, rhs, out = [f'tensor<{r}x{c}x{t}>' for (r, c), t in zip(shapes, [element, element, result], strict=True)]
        files[f"tests/tile/{name}.mlir"] = (
            f'module {{\n  func.func @{name}(%a: {lhs}, %w: {rhs}) -> {out} {{\n'
            f'    %v = "{dialect}.{name}"(%a, %w) : ({lhs}, {rhs}) -> {out}\n    func.return %v : {out}\n  }}\n}}'
        )
        files[f"tests/tile/test_{name}.py"] = _witness(name, signature)
    module.extend([f'Tile = Dialect("{dialect}", [{", ".join(classes)}], [])',
                   '@register_impls', 'class TileFunctions(InterpreterFunctions):', *impls])
    source = "\n".join(module)
    compile(source, "dialect/tile/tile.py", "exec", dont_inherit=True)
    files["dialect/tile/tile.py"] = source
    files["dialect/tile/Tile.td"] = "\n".join(td)
    return files


def _witness(name, signature):
    # A single nonzero pair gives an independently known output cell.
    m, n, k = signature.mnk
    (a_rows, a_cols), (b_rows, b_cols), _ = signature.shapes
    integer = signature.result == "i32"
    positive_one, negative_two = (1, 0xfe) if integer else (0x38, 0xc0)
    expected_word = (-2).to_bytes(4, "little", signed=True) if integer else (0xc000).to_bytes(2, "little")
    scales = ""
    if signature.packed_format:
        # Keep the only nonzero product at output [0,0] and exercise both scale buffers.
        a_data, b_data = m * k // 2, n * k // 2
        groups = k // (2 * len(signature.lane_precision))
        payloads = [f"activation, weight = bytearray({a_rows * a_cols}), bytearray({b_rows * b_cols})",
                    f"activation[{a_data}:{a_data + groups * m}] = bytes([127]) * {groups * m}",
                    f"weight[{b_data}:{b_data + groups * n}] = bytes([127]) * {groups * n}",
                    f"activation[{a_data + (groups - 1) * m}] = 128"]
        lane = (groups - 1) * 2 * len(signature.lane_precision)
        if signature.packed_format == "fp6_lut":
            payloads.extend([f"activation[{lane}] = weight[{lane * n // 2}] = 1",
                             f"activation[{a_data + groups * m + 1}] = 3  # +1 in entry 1",
                             f"weight[{b_data + groups * n + 1}] = 12  # -2 in entry 1"])
        else:
            payloads.append(f"activation[{lane}], weight[{lane * n // 2}] = 2, 12  # E2M1 +1 and -2")
        return _witness_source(name, "\n    ".join(payloads),
                               f"out.read_bytes() == bytes.fromhex('80c0') + bytes({2 * (m * n - 1)})")
    if signature.lane_precision:
        # Non-identity scale for the active row makes this exercise both E8M0 buffers.
        scales = f"\n    activation[{k}::{a_cols}] = bytes([127]) * {m}\n"
        scales += f"    weight[{k * n}:] = bytes([127]) * {n}\n    activation[-1] = 128"
        expected_word = (0xc080).to_bytes(2, "little")
    payloads = (f"activation, weight = bytearray({a_rows * a_cols}), bytearray({b_rows * b_cols})\n"
                f"    activation[{(m - 1) * a_cols}] = {hex(positive_one)}  # +1\n"
                f"    weight[{(n - 1) * k if signature.transposed else n - 1}] = {hex(negative_two)}  # -2{scales}")
    return _witness_source(name, payloads, f"out.read_bytes() == bytes({len(expected_word) * (m * n - 1)}) + {expected_word!r}")


def _witness_source(name, payloads, assertion):
    return f'''import subprocess
import sys
from pathlib import Path


def test_product(tmp_path):
    root = Path(__file__).resolve().parents[2]
    {payloads}
    a, w, out = [tmp_path / f for f in ("a.bin", "w.bin", "result.bin")]
    a.write_bytes(activation)
    w.write_bytes(weight)
    subprocess.run([sys.executable, root / "tools/run_tile.py",
                    root / "tests/tile/{name}.mlir", "{name}", a, w, out], check=True)
    assert {assertion}
'''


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
