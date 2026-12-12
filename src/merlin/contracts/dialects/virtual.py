"""Generate typed, pre-allocation contraction ops from a mapping and its numerical contract."""

import inspect
from dataclasses import dataclass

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


def _previous_accumulator(word):
    """Recover the exact 2^-18 units of a BF16 value produced by earlier FP8 panels."""
    if word == 0:
        return 0
    exponent = (word >> 7) & 255
    units = ((128 + (word & 127)) << exponent) >> (127 + 7 - 18)
    if word & 0x8000:
        units = -units
    if exponent == 255 or _bf16_word(units) != word:
        raise ValueError("seed is not a finite BF16 sum on the FP8 product grid")
    return units


def tile_product(activation, weight, m, n, k, transposed, previous=None):
    """Raw FP8 input bytes to row-major little-endian BF16 output bytes."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected raw FP8 bytes for both operands")
    if len(activation) != m * k or len(weight) != k * n:
        raise ValueError("operand byte counts differ from the declared tiles")
    if previous is not None and (not isinstance(previous, bytes) or len(previous) != 2 * m * n):
        raise ValueError("expected a complete prior BF16 tile")
    lhs = [_fp8_units(x) for x in activation]
    rhs = [_fp8_units(x) for x in weight]
    result = bytearray()
    for row in range(m):
        for col in range(n):
            offset = len(result)
            acc = 0 if previous is None else _previous_accumulator(int.from_bytes(previous[offset:offset + 2], "little"))
            for i in range(k):
                w = rhs[col * k + i if transposed else i * n + col]
                acc = _round_acc(acc + lhs[row * k + i] * w)
            result.extend(_bf16_word(acc).to_bytes(2, "little"))
    return bytes(result)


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


def virtual_files(design):
    signatures = virtual_tile_signatures(design)
    if not signatures:
        return {}
    first = next(iter(signatures.values()))
    element, result = first.element, first.result
    integer = element == "i8"
    dialect = design.name + "_tile"
    impl = integer_tile_product if integer else tile_product
    helpers = (integer_tile_product,) if integer else (_fp8_units, _round_acc, _bf16_word, _previous_accumulator, tile_product)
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
        types = []
        for index, ((rows, cols), dtype) in enumerate(zip(shapes, [element.upper(), element.upper(), result.upper()], strict=True)):
            ty = f"{cls}_T{index}"
            ranked = "::llvm::cast<::mlir::RankedTensorType>($_self)"
            constraint = f"!{ranked}.getEncoding() && {ranked}.getShape() == ::llvm::ArrayRef<int64_t>({{{rows}, {cols}}})"
            td.append(f'def {ty} : RankedTensorOf<[{dtype}], [CPred<"{constraint}">]>;')
            types.append(ty)
        stages = design.software["mappings"][name]["stages"]
        continuation = not integer and any(stage["role"] == "next_product" for stage in stages)
        for suffix in ("", "_acc") if continuation else ("",):
            operation = cls + suffix
            classes.append(operation)
            module.extend(["@irdl_op_definition", f"class {operation}(IRDLOperation):",
                           f'    name = "{dialect}.{name}{suffix}"',
                           f'    lhs = operand_def(TensorType({element}, {shapes[0]}))',
                           f'    rhs = operand_def(TensorType({element}, {shapes[1]}))'])
            if suffix:
                module.append(f'    previous = operand_def(TensorType({result}, {shapes[2]}))')
            module.extend([f'    value = result_def(TensorType({result}, {shapes[2]}))', '    traits = traits_def(Pure())'])
            args = f"args[0], args[1], {m}, {n}, {k}, {transposed}" + (", args[2]" if suffix else "")
            impls.extend([f"    @impl({operation})", f"    def eval_{name}{suffix}(self, interpreter, op, args):",
                          f"        return ({impl.__name__}({args}),)"])
            seed = f", {types[2]}:$previous" if suffix else ""
            td.extend([f'def {operation} : Op<Tile, "{name}{suffix}", [Pure]> {{',
                       f'  let arguments = (ins {types[0]}:$lhs, {types[1]}:$rhs{seed});',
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
