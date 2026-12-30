import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX, ArrayAttr, DenseArrayBase, IntegerAttr, StringAttr, TensorType, i32, i64,
)
from xdsl.dialects.tensor import (
    CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp, SplatOp,
)
from xdsl.ir import Block

from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_math import clamp_before_rounding, move_bf16_as_integers, widen_strict_exp
from merlin.runtime.host_phase import HostProfile, compile_host, outline_host
from merlin.runtime import toolchain
from merlin.runtime.toolchain import NativeToolchain, Tools

_LINKER_SCRIPT = "SECTIONS { .startup : { *(.startup) } } INSERT AFTER .text;\n"


@pytest.fixture
def cc():
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    return compiler


def test_strict_host_exp_uses_wider_math_only_for_scalar_f32():
    from merlin.compiler.frontend import ir

    module = ir.parse("""
    builtin.module {
      func.func @forward(%x: f32, %y: f64) -> (f32, f32, f64) {
        %strict = "math.exp"(%x) {test.source = "strict"} : (f32) -> f32
        %fast = math.exp %x fastmath<afn> : f32
        %wide = math.exp %y : f64
        return %strict, %fast, %wide : f32, f32, f64
      }
    }
    """)
    assert widen_strict_exp(module) == 1
    module.verify()
    assert widen_strict_exp(module) == 0
    extend, strict, narrow, fast, wide, ret = ir.entry_function(module).body.block.ops
    assert [op.name for op in (extend, strict, narrow)] == ["arith.extf", "math.exp", "arith.truncf"]
    assert strict.attributes["test.source"].data == "strict"
    assert strict.operands[0] is extend.results[0]
    assert narrow.operands[0] is strict.results[0]
    assert tuple(ret.operands) == (narrow.results[0], fast.results[0], wide.results[0])


def test_compile_host_uses_wide_exponential_at_rounding_boundary(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    source = tmp_path / "source.mlir"
    source.write_text("""
    module {
      func.func @forward(%x: f32) -> f32 {
        %value = math.exp %x : f32
        return %value : f32
      }
    }
    """)
    artifact = compile_host(source, tmp_path, None, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
    #include <math.h>
    #include <stdint.h>
    #include <string.h>
    extern float forward(float);
    double __wrap_exp(double);
    double __real_exp(double);
    static int calls;
    double __wrap_exp(double x) {
        ++calls;
        return __real_exp(x);
    }
    int main(void) {
        const uint32_t bits = 0x3ec3ef42;
        float input;
        memcpy(&input, &bits, sizeof(bits));
        const float output = forward(input);
        uint32_t result;
        memcpy(&result, &output, sizeof(result));
        if (result != 0x3fbbacf5) return 1;
        if (forward(-INFINITY) != 0.0f || forward(INFINITY) != INFINITY) return 2;
        if (forward(-0.0f) != 1.0f || !isnan(forward(NAN))) return 3;
        return calls != 5;
    }
    """)
    exe = tmp_path / "run"
    subprocess.run([cc, runner, artifact, "-Wl,--wrap=exp", "-lm", "-o", exe], check=True, capture_output=True)
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


def _quantize(zero, low, high):
    return f"""
    module {{
      func.func @forward(%x: f32) -> i8 {{
        %zero = arith.constant {zero} : i64
        %low = arith.constant {low} : f32
        %high = arith.constant {high} : f32
        %none = arith.constant 0.0 : f32
        %rounded = math.roundeven %x : f32
        %offset = arith.sitofp %zero : i64 to f32
        %moved = arith.addf %rounded, %offset : f32
        %above = arith.maximumf %moved, %low : f32
        %inside = arith.minimumf %above, %high : f32
        %ordered = arith.cmpf ord, %inside, %inside : f32
        %number = arith.select %ordered, %inside, %none : f32
        %code = arith.fptosi %number : f32 to i8
        return %code : i8
      }}
    }}
    """


@pytest.mark.parametrize("zero", [0, -128, 5])
def test_a_quantized_value_keeps_its_code_when_it_is_clamped_first(zero, tmp_path, cc):
    from merlin.compiler.frontend import ir

    for low, count in ((-128.0, 1), (-127.5, 0)):  # rounding moves a bound that is not whole
        assert clamp_before_rounding(ir.parse(_quantize(zero, low, 127.0))) == count
    source = tmp_path / "source.mlir"
    source.write_text(_quantize(zero, -128.0, 127.0))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    try:
        artifact = compile_host(source, tmp_path, None, 30, profile=HostProfile(target_triple=triple))
    except (ToolNotFound, ValueError) as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds, with a backend for this host: {error}")
    values = [sign * (whole + part) for sign in (-1, 1) for whole in (0, 1, 2, 122, 123, 126, 127, 128, 255, 256, 2**24, 2**40)
              for part in (0, 0.25, 0.5, 0.75)]
    codes = [max(-128, min(127, round(value) + zero)) for value in values]
    values = [f"{float(value)!r}f" for value in values]
    runner = tmp_path / "runner.c"
    runner.write_text(f"""
    #include <math.h>
    extern signed char forward(float);
    int main(void) {{
        const float in[] = {{{", ".join([*values, "INFINITY", "-INFINITY", "NAN"])}}};
        const signed char out[] = {{{", ".join(map(str, [*codes, 127, -128, 0]))}}};
        for (unsigned i = 0; i < sizeof out; ++i) if (forward(in[i]) != out[i]) return 1;
        return 0;
    }}
    """)
    subprocess.run([cc, runner, artifact, "-lm", "-o", tmp_path / "run"], check=True, capture_output=True)
    subprocess.run([tmp_path / "run"], check=True, timeout=30)


def test_outlined_host_phase_preserves_borrowed_destination(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    block = Block(arg_types=[TensorType(i32, (1,)), TensorType(i32, (3,))])
    update, original = block.args
    insert = InsertSliceOp.from_static_parameters(update, original, [1], [1])
    block.add_op(insert)
    source = tmp_path / "source.mlir"
    source.write_text(outline_host(block.args, [insert.result], [insert]))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    artifact = compile_host(source, tmp_path, 3, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
extern void forward(const int32_t *, const int32_t *, int32_t *);
int main(void) {
  int32_t update = 9, original[] = {1, 2, 3}, result[3] = {0};
  forward(&update, original, result);
  return !(update == 9 && original[0] == 1 && original[1] == 2 && original[2] == 3
      && result[0] == 1 && result[1] == 9 && result[2] == 3);
}
""")
    executable = tmp_path / "run"
    subprocess.run([cc, runner, artifact, "-o", executable], check=True, capture_output=True)
    subprocess.run([executable], check=True, capture_output=True, timeout=30)


def _tools(*names):
    try:
        for name in names:
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")


def _buffers(source, *, join_in_place=False):
    """The host module after bufferization, before the buffers are freed."""
    pipeline = tensor_to_llvm(bare_pointers=True, join_in_place=join_in_place).split(",buffer-deallocation-pipeline,", 1)[0] + ")"
    return subprocess.run([llvm_tool("mlir-opt"), f"--pass-pipeline={pipeline}"], input=source,
                          check=True, capture_output=True, text=True).stdout


def _run(link, executable):
    copy = Path(toolchain.__file__).with_name("memref_copy.c")
    subprocess.run([*link, copy, "-o", executable], check=True, capture_output=True)
    subprocess.run([executable], check=True, timeout=30)


def test_outlined_host_phase_writes_each_part_of_a_nested_join_once(tmp_path, cc):
    _tools("mlir-opt", "mlir-translate", "llc")
    tile, strip, whole = (TensorType(i32, shape) for shape in ((2, 3), (2, 6), (4, 6)))
    block = Block(arg_types=[tile] * 4)
    strips = [ConcatOp(block.args[i:i + 2], 1, strip) for i in (0, 2)]
    join = ConcatOp([part.result for part in strips], 0, whole)
    join.attributes["prov.original_sites"] = ArrayAttr([StringAttr("join")])
    block.add_ops([*strips, join])
    source = tmp_path / "source.mlir"
    source.write_text(outline_host(block.args, [join.result], [*strips, join], join_in_place=True))
    assert source.read_text().count('prov.original_sites = ["join"]') == 2
    text = _buffers(source.read_text(), join_in_place=True)
    assert (text.count("memref.copy"), text.count("memref.alloc")) == (4, 0)

    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    artifact = compile_host(source, tmp_path, 5, 30, profile=HostProfile(target_triple=triple, join_in_place=True))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
extern void forward(const int32_t *, const int32_t *, const int32_t *, const int32_t *, int32_t *);
int main(void) {
  int32_t tiles[4][2][3], result[4][6];
  for (int i = 0; i < 24; ++i) tiles[i / 6][i / 3 % 2][i % 3] = i;
  forward(&tiles[0][0][0], &tiles[1][0][0], &tiles[2][0][0], &tiles[3][0][0], &result[0][0]);
  for (int row = 0; row < 4; ++row)
    for (int column = 0; column < 6; ++column)
      if (result[row][column] != tiles[row / 2 * 2 + column / 3][row % 2][column % 3]) return 1;
  return 0;
}
""")
    _run([cc, runner, artifact], tmp_path / "run")


def _groups(*sizes):
    numbers = iter(range(sum(sizes)))
    return ArrayAttr(ArrayAttr(IntegerAttr(next(numbers), i64) for _ in range(size)) for size in sizes)


def _collapse(value, sizes, shape):
    return CollapseShapeOp.build(operands=[value], result_types=[TensorType(i32, shape)],
                                 properties={"reassociation": _groups(*sizes)})


def _expand(value, sizes, shape):
    return ExpandShapeOp(value, [], _groups(*sizes), shape, TensorType(i32, shape))


@pytest.mark.parametrize("shapes", [1, 3])
def test_outlined_host_phase_joins_the_parts_of_a_reshaped_result_in_its_memory(tmp_path, cc, shapes):
    _tools("mlir-opt", "mlir-translate", "llc")

    tile, strip, whole = (TensorType(i32, shape) for shape in ((2, 3), (2, 6), (4, 6)))
    block = Block(arg_types=[tile] * 4)
    strips = [ConcatOp(block.args[i:i + 2], 1, strip) for i in (0, 2)]
    join = ConcatOp([part.result for part in strips], 0, whole)
    cut = ExtractSliceOp.from_static_parameters(join.result, (0, 0), (4, 5))
    flat = _collapse(cut.result, [2], (20,))
    result = _expand(flat.result, [3], (2, 5, 2))
    ops = [*strips, join, cut, flat, result]
    block.add_ops(ops)
    source = tmp_path / "source.mlir"
    # A join that is also returned as it is stays in that result, and the reshaped ones are copied from it.
    source.write_text(outline_host(block.args, [result.result, flat.result, cut.result][:shapes], ops, join_in_place=True))
    text = _buffers(source.read_text(), join_in_place=True)
    assert (text.count("memref.copy"), text.count("memref.alloc")) == ({1: 4, 3: 6}[shapes], 0)

    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    artifact = compile_host(source, tmp_path, 4 + shapes, 30, profile=HostProfile(target_triple=triple, join_in_place=True))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
#if SHAPES == 1
extern void forward(const int32_t *, const int32_t *, const int32_t *, const int32_t *, int32_t *);
#else
extern void forward(const int32_t *, const int32_t *, const int32_t *, const int32_t *,
                    int32_t *, int32_t *, int32_t *);
#endif
int main(void) {
  int32_t tiles[4][2][3], results[SHAPES][20];
  for (int i = 0; i < 24; ++i) tiles[i / 6][i / 3 % 2][i % 3] = i;
#if SHAPES == 1
  forward(&tiles[0][0][0], &tiles[1][0][0], &tiles[2][0][0], &tiles[3][0][0], results[0]);
#else
  forward(&tiles[0][0][0], &tiles[1][0][0], &tiles[2][0][0], &tiles[3][0][0], results[0], results[1], results[2]);
#endif
  for (int shape = 0; shape < SHAPES; ++shape)
    for (int row = 0; row < 4; ++row)
      for (int column = 0; column < 5; ++column)
        if (results[shape][5 * row + column] != tiles[row / 2 * 2 + column / 3][row % 2][column % 3]) return 1;
  return 0;
}
""")
    _run([cc, f"-DSHAPES={shapes}", runner, artifact], tmp_path / "run")


@pytest.mark.parametrize(("steps", "temporaries"), [
    pytest.param([(_collapse, [3, 1], (6, 2))], 0, id="collapse"),
    pytest.param([(_collapse, [4], (12,)), (_expand, [5], (1, 1, 4, 3, 1))], 0, id="collapse-expand"),
    pytest.param([(_collapse, [1, 3], (1, 12)), (_expand, [1, 4], (1, 1, 1, 4, 3)), (_collapse, [1, 1, 3], (1, 1, 12)),
                  (_collapse, [2, 1], (1, 12)), (_expand, [1, 4], (1, 1, 1, 12, 1))],
                 1, id="longer-chain")])
def test_outlined_host_phase_copies_no_reshaped_result_onto_itself(tmp_path, steps, temporaries):
    _tools("mlir-opt")
    block = Block(arg_types=[TensorType(i32, (1, 1, 3, 2))] * 2)
    ops = [ConcatOp(block.args, 2, TensorType(i32, (1, 1, 6, 2)))]
    for reshape, sizes, shape in steps:
        ops.append(reshape(ops[-1].results[0], sizes, shape))
    block.add_ops(ops)
    text = _buffers(outline_host(block.args, ops[-1].results, ops, join_in_place=True), join_in_place=True)
    views = dict(re.findall(r"(%\w+) = memref\.(?:subview|cast|expand_shape|collapse_shape|reinterpret_cast) (%\w+)", text))

    def memory(value):
        while value in views:
            value = views[value]
        return value

    copies = re.findall(r"memref\.copy (%\w+), (%\w+)", text)
    assert (len(copies), text.count("memref.alloc")) == (2 + temporaries, temporaries)
    assert all(memory(source) != memory(target) for source, target in copies)


@pytest.mark.parametrize(("size", "live"), [
    pytest.param(DYNAMIC_INDEX, False, id="dynamic"), pytest.param(12, True, id="written-over-an-input")])
def test_outlined_host_phase_keeps_the_place_of_a_reshaped_insert(size, live):
    part, whole = TensorType(i32, (2, 3)), TensorType(i32, (4, 3))
    block = Block(arg_types=[part, whole])
    empty = EmptyOp((), whole)
    insert = InsertSliceOp.from_static_parameters(block.args[0], block.args[1] if live else empty.results[0], (0, 0), (2, 3))
    flat = CollapseShapeOp.build(operands=[insert.result], result_types=[TensorType(i32, (size,))],
                                 properties={"reassociation": ArrayAttr([ArrayAttr(IntegerAttr(i, i64) for i in range(2))])})
    block.add_ops([empty, insert, flat])
    assert "tensor.expand_shape" not in outline_host(block.args, [flat.result], [empty, insert, flat], join_in_place=True)


def test_outlined_host_phase_keeps_a_join_with_a_dynamic_result():
    part = TensorType(i32, (2, 3))
    block = Block(arg_types=[part] * 2)
    join = ConcatOp(block.args, 0, TensorType(i32, (DYNAMIC_INDEX, 3)))
    block.add_op(join)
    text = outline_host(block.args, [join.result], [join], join_in_place=True)
    assert "tensor.concat" in text and "tensor.insert_slice" not in text


def test_outlined_host_phase_reads_tiles_of_a_padded_tensor_from_its_parts(tmp_path, cc):
    _tools("mlir-opt", "mlir-translate", "llc")
    part, whole = TensorType(i32, (2, 2)), TensorType(i32, (4, 6))
    block = Block(arg_types=[part, part])
    nine = ConstantOp.from_int_and_width(9, i32)
    fill = SplatOp(nine.result, [], whole)
    first = InsertSliceOp.from_static_parameters(block.args[0], fill.result, (1, 2), (2, 2))
    second = InsertSliceOp.from_static_parameters(block.args[1], first.result, (0, 3), (2, 2))
    # The parts overlap. The tiles lie across both parts, in the padding, across padding and one part, and in the second part.
    places = (1, 2), (2, 0), (2, 1), (0, 3)
    tiles = [ExtractSliceOp.from_static_parameters(second.result, place, (2, 2)) for place in places]
    second.attributes["prov.original_sites"] = ArrayAttr([StringAttr("pad"), StringAttr("tile")])
    for tile in tiles:
        tile.attributes["prov.original_sites"] = ArrayAttr([StringAttr("tile")])
    strip = ExtractSliceOp.from_static_parameters(second.result, (2, 0), (2, 6))
    row = ExtractSliceOp.from_static_parameters(strip.result, (0, 1), (1, 2))
    patched = InsertSliceOp.from_static_parameters(row.result, tiles[0].result, (1, 0), (1, 2))
    ops = [nine, fill, first, second, *tiles, strip, row, patched]
    block.add_ops(ops)
    source = tmp_path / "source.mlir"
    source.write_text(outline_host(block.args, [patched.result, *(tile.result for tile in tiles[1:])], ops, join_in_place=True))
    text = _buffers(source.read_text())
    assert "4x6x" not in text and "2x6x" not in text and '["tile", "pad"]' in source.read_text()

    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    artifact = compile_host(source, tmp_path, 6, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stdint.h>
#include <string.h>
extern void forward(const int32_t *, const int32_t *, int32_t *, int32_t *, int32_t *, int32_t *);
int main(void) {
  const int32_t first[4] = {1, 2, 3, 4}, second[4] = {5, 6, 7, 8};
  const int32_t expected[4][4] = {{1, 7, 9, 3}, {9, 9, 9, 9}, {9, 3, 9, 9}, {5, 6, 7, 8}};
  int32_t tiles[4][4];
  forward(first, second, tiles[0], tiles[1], tiles[2], tiles[3]);
  return memcmp(tiles, expected, sizeof tiles) != 0;
}
""")
    _run([cc, runner, artifact], tmp_path / "run")


@pytest.mark.parametrize(("sizes", "strides", "kind", "live"), [
    pytest.param((2, 2), (1, 2), TensorType(i32, (2, 2)), False, id="strided"),
    pytest.param((1, 2), (1, 1), TensorType(i32, (2,)), False, id="rank-reduced"),
    pytest.param((2, 2), (1, 1), TensorType(i32, (2, 2), StringAttr("layout")), False, id="encoded"),
    pytest.param((2, 2), (1, 1), TensorType(i32, (2, 2)), True, id="whole-result-read"),
])
def test_outlined_host_phase_keeps_an_insert_that_its_slices_cannot_replace(sizes, strides, kind, live):
    block = Block(arg_types=[TensorType(i32, (2, 2)), TensorType(i32, (4, 6))])
    insert = InsertSliceOp.from_static_parameters(*block.args, (1, 2), (2, 2))
    tile = ExtractSliceOp.build(operands=[insert.result, [], [], []], result_types=[kind], properties={
        name: DenseArrayBase.from_list(i64, values)
        for name, values in (("static_offsets", (0, 1)), ("static_sizes", sizes), ("static_strides", strides))})
    block.add_ops([insert, tile])
    text = outline_host(block.args, [tile.result, insert.result][:1 + live], [insert, tile], join_in_place=True)
    assert (text.count("tensor.extract_slice"), text.count("tensor.insert_slice")) == (1, 1)


def test_outlined_host_phase_keeps_an_insert_with_equal_slices_in_two_blocks():
    from merlin.compiler.frontend import ir

    block = ir.entry_function(ir.parse("""
    builtin.module {
      func.func @forward(%part: tensor<4xf32>, %whole: tensor<6xf32>, %which: i1) -> tensor<2xf32> {
        %joined = tensor.insert_slice %part into %whole[1] [4] [1] : tensor<4xf32> into tensor<6xf32>
        %out = scf.if %which -> (tensor<2xf32>) {
          %slice = tensor.extract_slice %joined[0] [2] [1] : tensor<6xf32> to tensor<2xf32>
          scf.yield %slice : tensor<2xf32>
        } else {
          %slice = tensor.extract_slice %joined[0] [2] [1] : tensor<6xf32> to tensor<2xf32>
          %negated = arith.negf %slice : tensor<2xf32>
          scf.yield %negated : tensor<2xf32>
        }
        func.return %out : tensor<2xf32>
      }
    }
    """)).body.block
    *ops, end = block.ops
    phase = ir.parse(outline_host(block.args, end.operands, ops, join_in_place=True))
    phase.verify()
    assert [ir.op_name(op) for op in phase.walk()].count("tensor.extract_slice") == 2


def test_outlined_host_phase_shares_the_slices_of_a_tensor_that_is_inserted_twice():
    block = Block(arg_types=[TensorType(i32, (4,))])
    value, ops = block.args[0], []
    for size in range(4, 12):
        empty = EmptyOp((), TensorType(i32, (size + 1,)))
        first = InsertSliceOp.from_static_parameters(value, empty.results[0], (0,), (size,))
        ops += [empty, first, InsertSliceOp.from_static_parameters(value, first.result, (1,), (size,))]
        value = ops[-1].result
    ops.append(ExtractSliceOp.from_static_parameters(value, (0,), (12,)))
    block.add_ops(ops)
    assert outline_host(block.args, [ops[-1].result], ops, join_in_place=True).count("tensor.extract_slice") == 2


def test_bf16_values_between_blocks_need_no_conversion_helper(tmp_path):
    source, compiled = tmp_path / "source.mlir", tmp_path / "compile"
    source.write_text("""
module {
  func.func @forward(%in: tensor<1xf32>) -> tensor<64x64xbf16> {
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    %b = arith.truncf %x : f32 to bf16
    %empty = tensor.empty() : tensor<64x64xbf16>
    %out = linalg.fill ins(%b : bf16) outs(%empty : tensor<64x64xbf16>) -> tensor<64x64xbf16>
    return %out : tensor<64x64xbf16>
  }
}
""")
    compiled.mkdir()
    try:
        symbols = llvm_tool("llvm-nm")
        artifact = compile_host(source, compiled, 2, 30, profile=HostProfile(expand_bf16=True, optimize_host_ir=True))
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    assert "bf16" not in (compiled / "host.llvm.mlir").read_text()
    # LLVM 23 called __truncsfbf2 for the filled value. Other versions may not, so the line above checks the cause.
    assert "bf" not in subprocess.check_output([symbols, "-u", artifact], text=True)


def test_bf16_moves_keep_their_words():
    moved = """
  llvm.mlir.global private constant @__constant_4xbf16(dense<1.0> : tensor<4xbf16>) : !llvm.array<4 x bf16>
  %7 = llvm.mlir.addressof @__constant_4xbf16 : !llvm.ptr
  %0 = llvm.mlir.constant(0x7FC0 : bf16) : bf16
  %1 = llvm.mlir.constant(-3.140630e+00 : bf16) : bf16
  %2 = llvm.load %p : !llvm.ptr -> bf16
  %5 = llvm.select %c, %0, %2 : i1, bf16
  %6 = llvm.bitcast %w : i16 to bf16
  llvm.br ^bb1(%5 : bf16)
^bb1(%3: bf16):
  llvm.store %3, %p : bf16, !llvm.ptr
"""
    assert move_bf16_as_integers(moved) == """
  llvm.mlir.global private constant @__constant_4xbf16(dense<1.0> : tensor<4xbf16>) : !llvm.array<4 x bf16>
  %7 = llvm.mlir.addressof @__constant_4xbf16 : !llvm.ptr
  %0 = llvm.mlir.constant(32704 : i16) : i16
  %1 = llvm.mlir.constant(-16311 : i16) : i16
  %2 = llvm.load %p : !llvm.ptr -> i16
  %5 = llvm.select %c, %0, %2 : i1, i16
  %6 = llvm.bitcast %w : i16 to i16
  llvm.br ^bb1(%5 : i16)
^bb1(%3: i16):
  llvm.store %3, %p : i16, !llvm.ptr
"""
    for use in ("%4 = llvm.fadd %3, %3 : bf16", "%4 = llvm.fpext %3 : bf16 to f32", "llvm.call @f(%3) : (bf16) -> ()",
                "%4 = llvm.load %p : !llvm.ptr -> vector<4xbf16>"):
        assert move_bf16_as_integers(moved + use) == moved + use


def test_bf16_host_phase_uses_injected_allocator(tmp_path, cc):
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    source = tmp_path / "source.mlir"
    source.write_text("""
module {
  func.func private @touch(memref<131072xf32>)
  func.func @forward(%in: tensor<1xf32>) -> tensor<1xbf16> {
    %tmp = memref.alloc() : memref<131072xf32>
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    memref.store %x, %tmp[%zero] : memref<131072xf32>
    func.call @touch(%tmp) : (memref<131072xf32>) -> ()
    %a = memref.load %tmp[%zero] : memref<131072xf32>
    %b = arith.truncf %a : f32 to bf16
    %empty = tensor.empty() : tensor<1xbf16>
    %out = tensor.insert %b into %empty[%zero] : tensor<1xbf16>
    return %out : tensor<1xbf16>
  }
}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 2, 30, profile=HostProfile(expand_bf16=True, target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

extern void forward(const uint32_t *, uint16_t *);
static _Alignas(64) unsigned char memory[131072 * sizeof(float) + 64];
static unsigned allocs, frees;

void *__wrap_malloc(size_t size) {
  if (allocs != frees || size > sizeof(memory))
    abort();
  ++allocs;
  return memory;
}

void __wrap_free(void *ptr) {
  if (ptr != memory || allocs != frees + 1)
    abort();
  ++frees;
}

void touch(float *ptr) {
  if ((void *)ptr != memory)
    abort();
}

int main(void) {
  const uint32_t inputs[] = {0x3f808000, 0x3f818000, 0x80000000, 0x7f800000};
  const uint16_t wanted[] = {0x3f80, 0x3f82, 0x8000, 0x7f80};
  for (unsigned i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) {
    uint16_t out = 0xffff;
    forward(&inputs[i], &out);
    if (out != wanted[i] || allocs != i + 1 || frees != i + 1)
      return 1;
  }
  return 0;
}
""")
    exe = tmp_path / "program"
    subprocess.run([cc, runner, artifact, "-Wl,--wrap=malloc", "-Wl,--wrap=free", "-o", exe], check=True,
                   capture_output=True)
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


def test_compile_and_link_scalar_program_cli(tmp_path, cc):
    from merlin.cli import main

    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    objcopy = shutil.which("objcopy")
    if objcopy is None:
        pytest.skip("objcopy required to load a native toolchain")

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "cc").symlink_to(cc)
    (runtime / "objcopy").symlink_to(objcopy)
    (runtime / "script.ld").write_text(_LINKER_SCRIPT)
    (runtime / "cycle.h").touch()
    (runtime / "host.json").write_text(json.dumps({
        "target_triple": subprocess.check_output([cc, "-dumpmachine"], text=True).strip(),
        "cycle_reader": "cycle.h", "link_inputs": [], "device_link_inputs": [],
        "toolchain": {"cc": "cc", "objcopy": "objcopy", "bin_dir": "runtime", "runtime_root": "runtime",
                      "cflags": [], "includes": [], "startup": [], "linker_script": "script.ld"},
    }))
    source = tmp_path / "scalar.mlir"
    source.write_text("""
module {
  func.func private @device(i32) -> i32
  func.func @main() -> i32 {
    %mask = arith.constant true
    %x = arith.extsi %mask : i1 to i32
    %y = func.call @device(%x) : (i32) -> i32
    return %y : i32
  }
}
""")
    device = tmp_path / "device.c"
    device.write_text("int device(int value) { return value != -1; }\n")
    subprocess.run([cc, "-c", device, "-o", device.with_suffix(".o")], check=True)
    compiled = tmp_path / "compile"
    assert main(["runtime", "compile-host", str(source), "--repo", str(tmp_path), "--entry", "main",
                 "--out", str(compiled)]) == 0
    exe = tmp_path / "program.elf"
    assert main(["runtime", "link", str(compiled / "host.o"), str(device.with_suffix(".o")),
                 "--repo", str(tmp_path), "--out", str(exe)]) == 0
    subprocess.run([exe], check=True, capture_output=True, timeout=30)


@pytest.mark.parametrize(("suffix", "option", "link_only"), [
    (".c", "-include", False),
    (".c", "-specs", False),
    (".c", "--specs=", True),
    (".c++", None, False),
])
def test_provider_link_preserves_flags_and_compiles_sources(tmp_path, monkeypatch, suffix, option, link_only):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("GCC is required")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    for tool in ("cc", "objcopy"):
        (runtime / tool).symlink_to(gcc)
    (runtime / "script.ld").write_text(_LINKER_SCRIPT)
    (runtime / "cycle.h").touch()
    main = tmp_path / "main.c"
    main.write_text("int fixture(void); int main(void) { return fixture(); }\n")
    helper = runtime / f"helper{suffix}"
    flags, startup = [], []
    if option == "-include":
        (runtime / "defs.h").write_text("#define STARTUP_VALUE FIXTURE_VALUE\n#define HELPER_VALUE 5\n")
        (runtime / "startup.c").write_text("int startup = STARTUP_VALUE;\n")
        helper.write_text("extern int startup; int fixture(void) { return startup + HELPER_VALUE; }\n")
        flags, startup = ["-DFIXTURE_VALUE=18", option, "defs.h"], ["startup.c"]
        expected = 23
    elif option is not None:
        spec_file = runtime / "wrap.c"
        spec_file.write_text("*link:\n+ --wrap=fixture\n")
        flags = [f"{option}{spec_file.name}"] if link_only else [option, spec_file.name]
        helper.write_text("int fixture(void) { return 5; } int __wrap_fixture(void) { return 23; }\n")
        expected = 23
    else:
        helper.write_text('extern "C" int fixture(void) { return 19; }\n')
        expected = 19
    cflags, lflags = ([], flags) if link_only else (flags, [])
    (runtime / "host.json").write_text(json.dumps({
        "target_triple": "fixture-target", "cycle_reader": "cycle.h", "device_link_inputs": [],
        "link_inputs": [*lflags, "-Wl,--start-group", {"file": helper.name}, "-Wl,--end-group"],
        "toolchain": {"cc": "cc", "objcopy": "objcopy", "bin_dir": "runtime", "runtime_root": "runtime",
                      "cflags": cflags, "includes": [], "startup": startup, "linker_script": "script.ld"},
    }))
    profile = HostProfile.load(tmp_path)
    tools = Tools.find(profile.toolchain)
    assert "RISCV" not in tools.compile_env()
    commands = []
    run = subprocess.run

    def record(command, **kwargs):
        commands.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.chdir(runtime)
    elf = tmp_path / "program"
    assert tools.link([main], elf, link_inputs=profile.link_inputs) == ""
    assert run([elf], check=False).returncode == expected
    *compile_commands, link_command = commands
    objects = []
    for command, source in zip(compile_commands, [*startup, helper.name], strict=True):
        obj = command[-1]
        assert command[1:] == [*cflags, "-c", str(runtime / source), "-o", obj]
        objects.append(obj)
    assert link_command[1:-2] == [*cflags, "-T", str(runtime / "script.ld"), str(main),
                                 *objects[:-1], *lflags, "-Wl,--start-group", objects[-1], "-Wl,--end-group"]


def test_provider_startup_rebuilds_after_source_and_header_edits(tmp_path, cc):
    includes = tmp_path / "include"
    includes.mkdir()
    startup, header = tmp_path / "startup.c", includes / "value.h"
    startup.write_text('#include "value.h"\nint startup(void) { return VALUE; }\n')
    header.write_text("#define VALUE 1\n")
    (tmp_path / "script.ld").write_text(_LINKER_SCRIPT)
    main = tmp_path / "main.c"
    main.write_text("extern int startup(void); int main(void) { return startup(); }\n")
    compiler = Path(cc)
    profile = NativeToolchain(compiler.name, "objcopy", str(compiler.parent), str(tmp_path), (), (includes.name,),
                              (startup.name,), "script.ld")
    tools = Tools(compiler.parent, tmp_path, native=profile)

    def result(expected):
        executable = tmp_path / f"program-{expected}"
        assert tools.link([main], executable, link_inputs=()) == ""
        return subprocess.run([executable], check=False).returncode

    assert result(1) == 1
    startup.write_text(startup.read_text().replace("return VALUE", "return VALUE + 1"))
    assert result(2) == 2
    header.write_text("#define VALUE 2\n")
    assert result(3) == 3


def test_bare_metal_linker_accepts_clang_normalization_only_for_its_abi(tmp_path):
    from merlin.runtime.artifact import assemble_llvm

    try:
        clang = llvm_tool("clang")
        llvm_tool("mlir-translate")
        llvm_tool("llc")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    triple = subprocess.check_output([clang, "--target=riscv64-unknown-elf", "-print-target-triple"],
                                     text=True).strip()
    source = tmp_path / "final.mlir"
    output = tmp_path / "forward.o"

    def build(target):
        source.write_text(f'module attributes {{llvm.target_triple = "{target}"}} {{\n'
                          '  llvm.func @forward(%arg: !llvm.ptr) { llvm.return }\n}\n')
        assemble_llvm(source, output, parameter_count=1)

    for incompatible in ("riscv64-unknown-linux-gnu", "riscv32-unknown-unknown-elf"):
        with raises(ValueError, contains="incompatible"):
            build(incompatible)
        assert not output.exists()
    build(triple)
    header = output.read_bytes()[:20]
    assert header[:5] == b"\x7fELF\x02" and int.from_bytes(header[18:20], "little") == 243


def test_llvm_object_uses_provider_triple_aliases_and_flags(tmp_path, monkeypatch):
    from merlin.runtime import artifact

    commands = []
    triple = "fixture-alias"

    def run(command, **kwargs):
        commands.append(command)
        output = command[-1]
        if command[0] == "mlir-translate":
            output.write_text(f'target triple = "{triple}"\ndefine void @forward(ptr %arg) {{\n}}\n')
        else:
            output.write_bytes(b"object")

    monkeypatch.setattr(artifact, "llvm_tool", lambda name: name)
    monkeypatch.setattr(artifact, "run", run)
    compiled = tmp_path / "compile"
    compiled.mkdir()
    (compiled / "final.mlir").touch()
    record = {"abi": "merlin.c", "stages": [{"level": "llvm", "ir": "final.mlir"}]}
    options = {"parameter_count": 1, "target_triple": "fixture-target", "object_flags": ("-relocation-model=pic",)}
    with raises(ValueError, contains="incompatible"):
        artifact.link_input(compiled, record, **options)
    link_input = artifact.link_input(compiled, record, compatible_triples=(triple,), **options)
    assert link_input.read_bytes() == b"object"
    assert commands[-1][:5] == ["llc", "-O2", "-mtriple=fixture-target", "-relocation-model=pic", "-filetype=obj"]


def test_a_repository_asks_for_joins_in_place(tmp_path):
    assert not HostProfile().join_in_place and "eliminate-empty-tensors" not in tensor_to_llvm(bare_pointers=True)
    assert "eliminate-empty-tensors" in tensor_to_llvm(bare_pointers=True, join_in_place=True)
    (tmp_path / "runtime").mkdir()
    path = tmp_path / "runtime" / "host.json"
    path.write_text('{"join_in_place": true}')
    assert HostProfile.load(tmp_path).join_in_place
    path.write_text('{"join_in_place": 1}')
    with pytest.raises(ValueError, match="invalid host profile options"):
        HostProfile.load(tmp_path)


@pytest.mark.parametrize("name, exponent, fraction, bias, top", [
    ("f8E4M3FN", 4, 3, 7, 0x7F), ("f8E5M2", 5, 2, 15, 0x7C), ("f6E3M2FN", 3, 2, 3, 0x1F), ("f6E2M3FN", 2, 3, 1, 0x1F),
    ("f4E2M1FN", 2, 1, 1, 0x7),
])
def test_compile_host_rounds_small_float_casts_once(tmp_path, cc, name, exponent, fraction, bias, top):
    """The numbers halfway between two small floats and their f32 neighbors, all bf16 numbers, and every code back."""
    _run_casts(tmp_path, cc, name, f"""
enum {{ FRACTION = {fraction}, BIAS = {bias}, TOP = {top}, SIGN = 1 << {exponent} + FRACTION }};
""" + """
static float value(int code) {
  int exponent = code >> FRACTION, fraction = code & ((1 << FRACTION) - 1);
  return ldexpf((exponent ? 1 << FRACTION : 0) + fraction, (exponent ? exponent : 1) - BIAS - FRACTION);
}

int main(void) {
  for (int code = 0; code < TOP; ++code) {
    float here = value(code), half = (here + value(code + 1)) / 2;
    for (int sign = 0; sign < 2; ++sign) {
      float s = sign ? -1 : 1;
      int bit = sign * SIGN;
      if (bits(widen(code | bit)) != bits(s * here)) return 1;
      if (narrow(s * here) != (code | bit)) return 2;
      if (narrow(s * nextafterf(half, 0)) != (code | bit)) return 3;
      if (narrow(s * half) != (code + (code & 1) | bit)) return 4;
      if (narrow(s * nextafterf(half, INFINITY)) != (code + 1 | bit)) return 5;
    }
  }
  for (int code = TOP; code < SIGN; ++code)
    if (!(SIGN < 128 ? widen(code) == value(code) : code == 0x7C ? isinf(widen(code)) : isnan(widen(code)))) return 6;
  if (narrow(1e30f) != TOP || narrow(-INFINITY) != (TOP | SIGN)) return 7;
  if (SIGN == 128 && (narrow(NAN) & 127) != 127) return 8;
  return same_through_bf16(2 * SIGN) ? 0 : 9;
}
""")


def test_compile_host_casts_block_scales(tmp_path, cc):
    """Every scale to f32 and back, the f32 neighbors of the middle between two of them, and all bf16 numbers."""
    _run_casts(tmp_path, cc, "f8E8M0FNU", """
int main(void) {
  for (int code = 0; code < 255; ++code) {
    float here = ldexpf(1, code - 127), half = 1.5f * here;
    if (widen(code) != here || narrow(here) != code || narrow(-here) != code) return 1;
    if (code && (narrow(nextafterf(half, 0)) != code || narrow(half) != code + 1)) return 2;
  }
  if (narrow(0) != 0 || narrow(INFINITY) != 255 || narrow(NAN) != 255 || !isnan(widen(255))) return 3;
  return same_through_bf16(256) ? 0 : 4;
}
""")


def _run_casts(tmp_path, cc, name, main):
    """Compile the casts from f32 and bf16 to a small float and back, and call them from a C program."""
    try:
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(tool)
    except ToolNotFound as error:
        pytest.skip(str(error))
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    casts = [("wide", "truncf", "f32", name), ("brain", "truncf", "bf16", name),
             ("small", "extf", name, "f32"), ("small", "extf", name, "bf16")]
    body = "".join(f"""
    %x{i} = tensor.extract %{value}[%zero] : tensor<1x{start}>
    %y{i} = arith.{cast} %x{i} : {start} to {end}
    %e{i} = tensor.empty() : tensor<1x{end}>
    %r{i} = tensor.insert %y{i} into %e{i}[%zero] : tensor<1x{end}>"""
                   for i, (value, cast, start, end) in enumerate(casts))
    results = ", ".join(f"tensor<1x{end}>" for *_, end in casts)
    source = tmp_path / "source.mlir"
    source.write_text(f"""
module {{
  func.func @forward(%wide: tensor<1xf32>, %brain: tensor<1xbf16>, %small: tensor<1x{name}>) -> ({results}) {{
    %zero = arith.constant 0 : index{body}
    return %r0, %r1, %r2, %r3 : {results}
  }}
}}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 7, 30, profile=HostProfile(target_triple=triple))
    runner = tmp_path / "runner.c"
    runner.write_text("""
#include <math.h>
#include <stdint.h>
#include <string.h>
extern void forward(const float *, const uint16_t *, const uint8_t *, uint8_t *, uint8_t *, float *, uint16_t *);

typedef struct { uint8_t wide, brain; float to_wide; uint16_t to_brain; } Casts;
static Casts cast(float wide, uint16_t brain, uint8_t small) {
  Casts y;
  forward(&wide, &brain, &small, &y.wide, &y.brain, &y.to_wide, &y.to_brain);
  return y;
}
static uint8_t narrow(float x) { return cast(x, 0, 0).wide; }
static float widen(uint8_t code) { return cast(0, 0, code).to_wide; }
static uint32_t bits(float x) { uint32_t y; memcpy(&y, &x, 4); return y; }

static int same_through_bf16(int codes) {
  for (int code = 0; code < codes; ++code)
    if (cast(0, 0, code).to_brain != bits(widen(code)) >> 16) return 0;
  for (uint32_t code = 0; code < 1 << 16; ++code) {
    uint32_t wide = code << 16;
    float x;
    memcpy(&x, &wide, 4);
    if (cast(0, code, 0).brain != narrow(x)) return 0;
  }
  return 1;
}
""" + main)
    exe = tmp_path / "program"
    subprocess.run([cc, runner, artifact, "-lm", "-o", exe], check=True, capture_output=True)
    assert subprocess.run([exe], timeout=30).returncode == 0


def test_bf16_rounding_needs_no_library_function(tmp_path):
    """LLVM calls __truncsfbf2 on RISC-V, which the libgcc of GCC 13 does not have."""
    try:
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(tool)
    except ToolNotFound as error:
        pytest.skip(str(error))
    source = tmp_path / "source.mlir"
    source.write_text("""
module {
  func.func @forward(%in: tensor<1xf32>) -> tensor<1xbf16> {
    %zero = arith.constant 0 : index
    %x = tensor.extract %in[%zero] : tensor<1xf32>
    %y = arith.truncf %x : f32 to bf16
    %empty = tensor.empty() : tensor<1xbf16>
    %out = tensor.insert %y into %empty[%zero] : tensor<1xbf16>
    return %out : tensor<1xbf16>
  }
}
""")
    compiled = tmp_path / "compile"
    compiled.mkdir()
    artifact = compile_host(source, compiled, 2, 30, profile=HostProfile(target_triple="riscv64-unknown-elf"))
    assert b"__truncsfbf2" not in artifact.read_bytes()
