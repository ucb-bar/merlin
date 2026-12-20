"""Generate typed, pre-allocation contraction ops from a mapping and its numerical contract."""

import inspect
from dataclasses import dataclass

from ..numerics import anchored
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


def tile_product(activation, weight, m, n, k, transposed, *, previous=None):
    """Reduce raw FP8 bytes, optionally continuing a prior little-endian BF16 tile."""
    if not isinstance(activation, bytes) or not isinstance(weight, bytes):
        raise ValueError("expected raw FP8 bytes for both operands")
    if len(activation) != m * k or len(weight) != k * n:
        raise ValueError("operand byte counts differ from the declared tiles")
    if previous is not None and (not isinstance(previous, bytes) or len(previous) != 2 * m * n):
        raise ValueError("expected one previous BF16 tile")
    lhs = [_fp8_units(x) for x in activation]
    rhs = [_fp8_units(x) for x in weight]
    result = bytearray()
    for row in range(m):
        for col in range(n):
            acc = 0
            if previous is not None:
                # Restore the previous word on the same exact 2^-18 grid as the products.
                word = int.from_bytes(previous[len(result):len(result) + 2], "little")
                exponent = (word >> 7) & 255
                acc = ((128 + (word & 127)) << exponent) >> (127 + 7 - 18)
                if word & 0x8000:
                    acc = -acc
                if exponent == 255 or _bf16_word(acc) != word:
                    raise ValueError("previous BF16 value is outside the finite product grid")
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
    seeded: bool = False

    @property
    def shapes(self):
        m, n, k = self.mnk
        return (m, k), (n, k) if self.transposed else (k, n), (m, n)


def virtual_tile_signatures(design):
    """Derive the set of pure reduction ops eligible for virtual dialect generation."""
    signatures = {}
    for name, mapping in design.software["mappings"].items():
        signature = (_anchored_signature(design, name, mapping) or _dense_tile_signature(design, name, mapping))
        if signature is None:
            continue
        if not name.isascii() or not name.isidentifier():
            raise ValueError("invalid virtual mapping identifier")
        signatures[name] = signature
    return signatures


def _anchored_signature(design, name, mapping):
    policy = design.reduction_policy(name)
    if policy.get("model") != {"engine": "anchored_integer_dot", "version": 47}:
        return None
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = [design.numerics["formats"][reduction[role]]
               for role in ("operand", "partial_sum", "accumulator", "result")]
    if (mapping["operation"] != "matmul" or mapping["tile"] != [32, 32, 32]
            or not mapping["transpose_weights"]
            or [(item["kind"], item.get("name"), item["bits"]) for item in formats]
                != [("floating", "fp8.e4m3.raw", 8)] + [("floating", "bf16.raw", 16)] * 3
            or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or [policy.get(key) for key in ("operand_dtype", "accumulator_dtype", "readout_dtype",
                                            "reduction_cadence", "reduction_order")]
                != ["fp8_e4m3", "bf16", "bf16", "per_instruction", "index_sequential"]
            or [stage["role"] for stage in mapping["stages"]]
                != ["load_weights", "load_seed", "first_product", "next_product", "readout"]
            or policy.get("accumulation") != {
                "alignment": "truncating", "continuation": "seed_previous_bf16", "instruction_k": 32,
                "normalization": "short_sum", "overflow": "wrap_i32", "readout": "bf16_rne", "tail": "positive_zero",
            }
            or policy.get("encoding") != {
                "admitted_codes": [[0, 0], [8, 126], [136, 254]], "finite_max": 448, "rounding": "rne",
                "underflow": "flush_after_rounding", "zero": "positive",
            }
            or policy.get("scale") != {
                "kind": "power_of_two", "exponent": [-127, 127], "sum": [-133, 127],
                "constant_over": "reduction", "restore": "after_last_readout",
                "restored_domain": "finite_normal_or_zero", "bias": "after_output_cast",
            }):
        return None
    return VirtualTileSignature((32, 32, 32), True, "f8E4M3FN", "bf16", seeded=True)


def _dense_tile_signature(design, name, mapping):
    """Admit signed integer and ordered finite FP8/BF16 tensor products."""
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
        return None
    element, result = ("i8", "i32") if integer else ("f8E4M3FN", "bf16")
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = [design.numerics["formats"][reduction[r]] for r in ("operand", "partial_sum", "accumulator", "result")]
    if integer:
        if (mapping["result"].get("readout") != {"dtype": "sint", "bits": 32}
                or not bounded_signed_dot(design, name, mapping["tile"][2])):
            return None
    elif ([(f["kind"], f.get("name"), f["bits"]) for f in formats] !=
          [("floating", "fp8.e4m3.raw", 8)] + [("floating", "bf16.raw", 16)] * 3
          or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
          or [s["role"] for s in mapping["stages"]] !=
             ["load_weights", "first_product", "next_product", "readout"]):
        return None
    return VirtualTileSignature(tuple(mapping["tile"]), mapping["transpose_weights"], element, result)


def _implementation(signature):
    m, n, k = signature.mnk
    function = integer_tile_product if signature.element == "i8" else tile_product
    return function, (m, n, k, signature.transposed)


def evaluate_virtual_tile(design, mapping, left: bytes, right: bytes, *seed: bytes) -> bytes:
    """Evaluate bytes using the executable virtual contract selected by the design."""
    signature = virtual_tile_signatures(design).get(mapping)
    if signature is None:
        raise ValueError(f"no executable virtual tile for {design.name}/{mapping}")
    if signature.seeded:
        m, n, k = signature.mnk
        return anchored.anchored_tile(left, right, *seed, m=m, n=n, k=k)
    if seed:
        raise ValueError(f"{design.name}/{mapping} has no seeded virtual tile")
    evaluate, configuration = _implementation(signature)
    return evaluate(left, right, *configuration)


def virtual_files(design):
    signatures = virtual_tile_signatures(design)
    if not signatures:
        return {}
    dialect = design.name + "_tile"
    implementations = {_implementation(signature)[0] for signature in signatures.values() if not signature.seeded}
    helpers = []
    if integer_tile_product in implementations:
        helpers.append(integer_tile_product)
    if tile_product in implementations:
        helpers.extend((_fp8_units, _round_acc, _bf16_word, tile_product))
    elements = {dtype for signature in signatures.values() for dtype in (signature.element, signature.result)}
    module = [
        f'from xdsl.dialects.builtin import TensorType, {", ".join(sorted(elements))}',
        'from xdsl.ir import Dialect',
        'from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, opt_operand_def, result_def, traits_def',
        'from xdsl.traits import Pure',
        'from xdsl.interpreter import InterpreterFunctions, impl, register_impls',
        *(inspect.getsource(f) for f in helpers),
    ]
    if any(signature.seeded for signature in signatures.values()):
        module.append(inspect.getsource(anchored))
    td = [
        'include "mlir/IR/OpBase.td"',
        'include "mlir/Interfaces/SideEffectInterfaces.td"',
        f'def Tile : Dialect {{ let name = "{dialect}"; let cppNamespace = "::{dialect}"; }}',
    ]
    classes, impls, files = [], [], {}
    for name, signature in signatures.items():
        m, n, k = signature.mnk
        transposed = signature.transposed
        integer = signature.result == "i32"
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
        if signature.seeded:
            expression = f"anchored_tile(*args, m={m}, n={n}, k={k})"
        else:
            evaluate, configuration = _implementation(signature)
            expression = f"{evaluate.__name__}(*args, *{configuration!r})"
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
