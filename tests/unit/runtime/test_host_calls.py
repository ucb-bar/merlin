import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.infra.processes import run
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import bufferize, finish_host_graph, merge_loops, replace_with_call
from merlin.runtime.host_phase import HostProfile
from merlin.verification import reference


def test_host_bufferization_preserves_a_broadcast_nested_reduction(tmp_path):
    from xdsl.dialects import memref

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    source = """
    module {
      func.func @forward(%x: tensor<2x7xf32>, %y: tensor<2x5xf32>) -> tensor<2x5xf32> {
        %e = tensor.empty() : tensor<2xf32>
        %sum = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>], iterator_types = ["parallel"]}
            outs(%e : tensor<2xf32>) {
        ^bb0(%out: f32):
          %i = linalg.index 0 : index
          %zero = arith.constant 0.0 : f32
          %c0 = arith.constant 0 : index
          %c1 = arith.constant 1 : index
          %c7 = arith.constant 7 : index
          %part = scf.for %j = %c0 to %c7 step %c1 iter_args(%acc = %zero) -> (f32) {
            %value = tensor.extract %x[%i, %j] : tensor<2x7xf32>
            %next = arith.addf %acc, %value : f32
            scf.yield %next : f32
          }
          linalg.yield %part : f32
        } -> tensor<2xf32>
        %dst = tensor.empty() : tensor<2x5xf32>
        %out = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i)>,
            affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]}
            ins(%sum, %y : tensor<2xf32>, tensor<2x5xf32>) outs(%dst : tensor<2x5xf32>) {
        ^bb0(%row: f32, %element: f32, %out: f32):
          %value = arith.mulf %row, %element : f32
          linalg.yield %value : f32
        } -> tensor<2x5xf32>
        return %out : tensor<2x5xf32>
      }
    }
    """
    bufferize(ir.parse(source), tmp_path / "host.mlir", tmp_path)
    buffered = ir.parse((tmp_path / "buffers.mlir").read_text(), dialects=(memref.MemRef,))
    reduction, broadcast = [op for op in buffered.walk() if ir.op_name(op) == "linalg.generic"]
    assert len(reduction.iterator_types) == 1
    assert any(ir.op_name(op) == "scf.for" for op in reduction.walk())
    assert len(broadcast.iterator_types) == 2
    assert not any(ir.op_name(op) == "scf.for" for op in broadcast.walk())


def test_host_code_rounds_to_fp8_without_the_type(tmp_path):
    """LLVM has no conversion to FP8, so the host code computes the byte itself."""
    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    final, _ = bufferize(ir.parse("""
    func.func @forward(%x: tensor<4xf32>) -> tensor<4xf8E4M3FN> {
      %e = tensor.empty() : tensor<4xf8E4M3FN>
      %y = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]}
          ins(%x : tensor<4xf32>) outs(%e : tensor<4xf8E4M3FN>) {
      ^bb0(%n: f32, %u: f8E4M3FN):
        %r = arith.truncf %n : f32 to f8E4M3FN
        linalg.yield %r : f8E4M3FN
      } -> tensor<4xf8E4M3FN>
      return %y : tensor<4xf8E4M3FN>
    }
    """), tmp_path / "host.mlir", tmp_path)
    assert "f8E4M3FN" not in final.read_text()


def test_pitched_copy_keeps_overlapping_views_in_order():
    from xdsl.dialects import memref
    from merlin.compiler.global_opt.host_views import lower_pitched_copies

    module = ir.parse("""
      func.func @forward() {
        %buf = memref.alloc() : memref<3x8xi32>
        %src = memref.subview %buf[0, 0] [3, 5] [1, 1]
          : memref<3x8xi32> to memref<3x5xi32, strided<[8, 1]>>
        %dst = memref.subview %buf[0, 1] [3, 5] [1, 1]
          : memref<3x8xi32> to memref<3x5xi32, strided<[8, 1], offset: 1>>
        "memref.copy"(%src, %dst) : (memref<3x5xi32, strided<[8, 1]>>,
                                      memref<3x5xi32, strided<[8, 1], offset: 1>>) -> ()
        return
      }
    """, dialects=(memref.MemRef,))
    module.verify()
    assert lower_pitched_copies(ir.entry_function(module)) == 0
    assert any(isinstance(op, memref.CopyOp) for op in module.walk())


def test_pitched_copy_preserves_row_gaps_between_calls(tmp_path):
    from merlin.runtime.host_calls import compile_host_graph

    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    module = ir.parse("""
    module {
      func.func @forward(%in: tensor<3x5xi32>, %base: tensor<5x9xi32>) -> tensor<5x9xi32> {
        %part = "test.first"(%in) : (tensor<3x5xi32>) -> tensor<3x5xi32>
        %pad = tensor.insert_slice %part into %base[1, 3] [3, 5] [1, 1]
            : tensor<3x5xi32> into tensor<5x9xi32>
        %out = "test.last"(%pad) : (tensor<5x9xi32>) -> tensor<5x9xi32>
        return %out : tensor<5x9xi32>
      }
    }
    """)
    for name in ("first", "last"):
        op = next(op for op in module.walk() if ir.op_name(op) == f"test.{name}")
        replace_with_call(module, op, name)
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    tools = SimpleNamespace(profile=HostProfile(target_triple=triple, reuse_host_temporaries=True), cc=cc, cflags=())
    stats = {}
    obj, _ = compile_host_graph(module, tmp_path, tools, stats=stats)
    assert stats["pitched_copies"] == 1
    source = tmp_path / "rows.c"
    source.write_text("""
#include <string.h>
extern void forward(const int *, const int *, int *);
void first(const int *x, int *y) { memcpy(y, x, 15 * sizeof(int)); }
void last(const int *x, int *y) { memcpy(y, x, 45 * sizeof(int)); }
int main(void) {
    int in[15], base[45], out[45];
    for (int i = 0; i < 15; ++i) in[i] = 100 + i;
    for (int i = 0; i < 45; ++i) base[i] = i;
    forward(in, base, out);
    for (int i = 0; i < 45; ++i) {
        int r = i / 9 - 1, c = i % 9 - 3;
        int expected = r >= 0 && r < 3 && c >= 0 && c < 5 ? 100 + r * 5 + c : i;
        if (out[i] != expected || base[i] != i) return 1;
    }
    return 0;
}
""")
    run([cc, "-no-pie", source, obj, "-o", tmp_path / "rows"])
    run([tmp_path / "rows"])


def test_a_sum_the_device_did_not_take_runs_as_one_loop():
    module = ir.parse("""
    #same = affine_map<(i, j) -> (i, j)>
    #turned = affine_map<(i, j) -> (j, i)>
    module {
      func.func @forward(%x: tensor<3x4xi8>, %y: tensor<3x4xi8>) -> (tensor<4x3xi8>, tensor<3x4xi32>) {
        %wide = tensor.empty() : tensor<3x4xi32>
        %narrow = tensor.empty() : tensor<4x3xi8>
        %offset = arith.constant -7 : i32
        %offsets = tensor.splat %offset : tensor<3x4xi32>
        %a = linalg.generic {indexing_maps = [#same, #same], iterator_types = ["parallel", "parallel"]}
            ins(%x : tensor<3x4xi8>) outs(%wide : tensor<3x4xi32>) {
        ^bb0(%v: i8, %o: i32):
          %w = arith.extsi %v : i8 to i32
          linalg.yield %w : i32
        } -> tensor<3x4xi32>
        %b = linalg.generic {indexing_maps = [#same, #same, #same], iterator_types = ["parallel", "parallel"]}
            ins(%y, %offsets : tensor<3x4xi8>, tensor<3x4xi32>) outs(%wide : tensor<3x4xi32>) {
        ^bb0(%v: i8, %k: i32, %o: i32):
          %w = arith.extsi %v : i8 to i32
          %s = arith.addi %w, %k : i32
          linalg.yield %s : i32
        } -> tensor<3x4xi32>
        %out = linalg.generic {indexing_maps = [#turned, #turned, #turned, #same],
                               iterator_types = ["parallel", "parallel"]}
            ins(%a, %b, %offsets : tensor<3x4xi32>, tensor<3x4xi32>, tensor<3x4xi32>)
            outs(%narrow : tensor<4x3xi8>) {
        ^bb0(%l: i32, %r: i32, %k: i32, %o: i8):
          %s = arith.subi %l, %r : i32
          %t = arith.muli %s, %k : i32
          %n = arith.trunci %t : i32 to i8
          linalg.yield %n : i8
        } -> tensor<4x3xi8>
        return %out, %offsets : tensor<4x3xi8>, tensor<3x4xi32>
      }
    }
    """)
    operands = [np.random.default_rng(seed).integers(-128, 128, (3, 4), np.int8) for seed in (1, 2)]
    before = reference.evaluate(module, operands)
    function = ir.entry_function(module)
    merge_loops(function)
    module.verify()
    loop, = [op for op in function.body.block.ops if op.name == "linalg.generic"]
    assert list(loop.inputs) == list(function.args)
    after = reference.evaluate(module, operands)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_native_host_calls_preserve_float_global_bits_and_ssa_edges(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    module = ir.parse("""
    module {
      func.func @forward(%data: tensor<2xf32>) -> tensor<2xf32> {
        %init = arith.constant dense<"0x000080FF"> : tensor<2xf32>
        %out = "test.device"(%data, %init) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
        func.return %out : tensor<2xf32>
      }
    }
    """)
    op = next(op for op in module.walk() if ir.op_name(op) == "test.device")
    replace_with_call(module, op, "device")
    final, scratch = bufferize(module, tmp_path / "host.mlir", tmp_path)
    llvm = tmp_path / "host.ll"
    obj = tmp_path / "host.o"
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    run([llvm_tool("mlir-translate"), "--mlir-to-llvmir", final, "-o", llvm])
    run([llvm_tool("llc"), f"-mtriple={triple}", "-relocation-model=pic", "-filetype=obj", llvm, "-o", obj])
    source = tmp_path / "test.c"
    extra = ", unsigned char *" if scratch else ""
    call = ", storage" if scratch else ""
    entry = "forward_with_scratch" if scratch else "forward"
    source.write_text(f"""
#include <stdint.h>
extern void {entry}(const uint32_t *, uint32_t *{extra});
void device(const uint32_t *data, const uint32_t *init, uint32_t *out) {{
  out[0] = data[1];
  out[1] = init[0];
}}
int main(void) {{
  static _Alignas(64) unsigned char storage[{max(scratch, 1)}];
  uint32_t data[] = {{1, 2}}, out[] = {{0, 0}};
  {entry}(data, out{call});
  return !(out[0] == 2 && out[1] == 0xFF800000u && data[0] == 1 && data[1] == 2);
}}
""")
    binary = tmp_path / "test"
    run([cc, source, obj, "-o", binary])
    run([binary])


@pytest.mark.parametrize("element,word", [("f16", "0xFFFF"), ("bf16", "0xFF80"), ("f32", "0x7F800001")])
def test_host_constants_keep_their_hex_words(tmp_path, element, word):
    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    module = ir.parse(f"""module {{
      func.func @forward(%data: tensor<2x{element}>) -> tensor<2x{element}> {{
        %init = arith.constant dense<[{word}, 1.0]> : tensor<2x{element}>
        %out = "test.device"(%data, %init) : (tensor<2x{element}>, tensor<2x{element}>) -> tensor<2x{element}>
        func.return %out : tensor<2x{element}>
      }}
    }}""")
    replace_with_call(module, next(op for op in module.walk() if ir.op_name(op) == "test.device"), "device")
    final, _ = bufferize(module, tmp_path / "host.mlir", tmp_path)
    assert f"dense<[{word}, 1.000000e+00]>" in final.read_text()


@pytest.mark.parametrize("device_format", ["object", "llvm"])
@pytest.mark.parametrize("optimize_host_ir", [False, True])
def test_mixed_host_entry_preserves_loop_values_and_i1_signed_casts(tmp_path, device_format, optimize_host_ir):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
        if optimize_host_ir:
            llvm_tool("opt")
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    source_text = """
    module {
      func.func @forward(%mask: tensor<2xi1>, %data: tensor<2xi32>) -> tensor<2xi32> {
        %sum = "test.device"(%data) : (tensor<2xi32>) -> tensor<2xi32>
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %out = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %sum) -> (tensor<2xi32>) {
          %flag = tensor.extract %mask[%i] : tensor<2xi1>
          %signed = arith.extsi %flag : i1 to i32
          %value = tensor.extract %acc[%i] : tensor<2xi32>
          %next = arith.addi %value, %signed : i32
          %updated = tensor.insert %next into %acc[%i] : tensor<2xi32>
          scf.yield %updated : tensor<2xi32>
        }
        return %out : tensor<2xi32>
      }
    }
    """
    module = ir.parse(source_text)
    op = next(op for op in module.walk() if ir.op_name(op) == "test.device")
    replace_with_call(module, op, "device")
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    tools = SimpleNamespace(cc=cc, cflags=(),
                            profile=HostProfile(target_triple=triple, optimize_host_ir=optimize_host_ir))
    (tmp_path / "graph.mlir").write_text(ir.print_generic(module))
    record = {"abi": "merlin.c", "host_graph": "graph.mlir", "stages": [{"level": "llvm"}]}
    if device_format == "object":
        device = tmp_path / "device.c"
        device.write_text("""
#include <stdint.h>
void device(const int32_t *input, int32_t *output) {
    output[0] = input[0] + 10;
    output[1] = input[1] + 20;
}
""")
        run([cc, "-c", device, "-o", device.with_suffix(".o")])
        record["artifact"] = "device.o"
    else:
        record["stages"][0]["ir"] = "device.mlir"
        (tmp_path / "device.mlir").write_text("""
module {
  llvm.func @device(%src: !llvm.ptr, %dst: !llvm.ptr) {
    %src1 = llvm.getelementptr %src[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %dst1 = llvm.getelementptr %dst[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %x = llvm.load %src : !llvm.ptr -> i32
    %y = llvm.load %src1 : !llvm.ptr -> i32
    %ten = llvm.mlir.constant(10 : i32) : i32
    %twenty = llvm.mlir.constant(20 : i32) : i32
    %a = llvm.add %x, %ten : i32
    %b = llvm.add %y, %twenty : i32
    llvm.store %a, %dst : i32, !llvm.ptr
    llvm.store %b, %dst1 : i32, !llvm.ptr
    llvm.return
  }
}
""")
    finish_host_graph(tmp_path, record, tools, source_text=source_text, timeout=30)
    assert record["host_compilation"]["temporary_bytes"] > 0
    assert record["artifact"] == "host/linked.o"
    assert (tmp_path / "host/llvm-optimize.log").exists() is optimize_host_ir
    assert record["host_compilation"].get("llvm_opt_pipeline") == ("default<O2>" if optimize_host_ir else None)
    source = tmp_path / "test.c"
    source.write_text("""
#include <stdint.h>
extern void forward(const uint8_t *, const int32_t *, int32_t *);
int main(void) {
    const uint8_t mask[] = {1, 0};
    const int32_t input[] = {2, 3};
    int32_t output[] = {0, 0};
    forward(mask, input, output);
    return !(output[0] == 11 && output[1] == 23);
}
""")
    binary = tmp_path / "test"
    run([cc, "-no-pie", source, tmp_path / record["artifact"], "-o", binary])
    run([binary])


def test_layout_copies_between_device_calls_cancel_through_host_arithmetic():
    import numpy as np

    from merlin.runtime.host_calls import remove_layout_copies
    from merlin.verification.reference import evaluate

    def program(second):
        return ir.parse(f"""builtin.module {{
          func.func @forward(%a: tensor<2x3x4xi8>, %b: tensor<2x3x4xi8>) -> {second} {{
            %e = tensor.empty() : tensor<4x2x3xi8>
            %x = linalg.transpose ins(%a : tensor<2x3x4xi8>) outs(%e : tensor<4x2x3xi8>) permutation = [2, 0, 1]
            %y = linalg.transpose ins(%b : tensor<2x3x4xi8>) outs(%e : tensor<4x2x3xi8>) permutation = [2, 0, 1]
            %sum = linalg.generic {{indexing_maps = [affine_map<(i, j, k) -> (i, j, k)>,
                affine_map<(i, j, k) -> (i, j, k)>, affine_map<(i, j, k) -> (i, j, k)>],
                iterator_types = ["parallel", "parallel", "parallel"]}}
                ins(%x, %y : tensor<4x2x3xi8>, tensor<4x2x3xi8>) outs(%e : tensor<4x2x3xi8>) {{
              ^bb0(%p: i8, %q: i8, %o: i8):
                %r = arith.addi %p, %q : i8
                linalg.yield %r : i8
            }} -> tensor<4x2x3xi8>
            %f = tensor.empty() : tensor<2x3x4xi8>
            %z = linalg.transpose ins(%sum : tensor<4x2x3xi8>) outs(%f : tensor<2x3x4xi8>) permutation = [1, 2, 0]
            func.return {"%z : tensor<2x3x4xi8>" if second == "tensor<2x3x4xi8>" else "%sum : tensor<4x2x3xi8>"}
          }}
        }}""")

    def copies(module):
        return sum(op.name == "linalg.transpose" for op in module.walk())

    values = [np.random.default_rng(seed).integers(-60, 60, (2, 3, 4), dtype=np.int8) for seed in (0, 1)]
    source = program("tensor<2x3x4xi8>")
    cleaned = remove_layout_copies(source)
    assert (copies(source), copies(cleaned)) == (3, 0)
    np.testing.assert_array_equal(evaluate(cleaned, values)[0], evaluate(source, values)[0], strict=True)
    needed = program("tensor<4x2x3xi8>")
    assert copies(remove_layout_copies(needed)) == 2


@pytest.mark.parametrize("flat, merged, remaining", [
    ("4x6", "[[0, 1], [2, 3]]", 0),   # channels, then pixels: the last transpose undoes the first
    ("8x3", "[[0, 1, 2], [3]]", 1),   # channels and rows, then columns: one transpose does the work of two
])
def test_a_transpose_moves_through_a_reshape_that_merges_whole_axes(flat, merged, remaining):
    from merlin.runtime.host_calls import remove_layout_copies

    m, n = flat.split("x")
    module = ir.parse(f"""builtin.module {{
      func.func @forward(%x: tensor<1x2x3x4xi8>) -> tensor<{n}x{m}xi8> {{
        %e = tensor.empty() : tensor<1x4x2x3xi8>
        %first = linalg.transpose ins(%x : tensor<1x2x3x4xi8>) outs(%e : tensor<1x4x2x3xi8>) permutation = [0, 3, 1, 2]
        %flat = tensor.collapse_shape %first {merged} : tensor<1x4x2x3xi8> into tensor<{flat}xi8>
        %f = tensor.empty() : tensor<{n}x{m}xi8>
        %z = linalg.transpose ins(%flat : tensor<{flat}xi8>) outs(%f : tensor<{n}x{m}xi8>) permutation = [1, 0]
        func.return %z : tensor<{n}x{m}xi8>
      }}
    }}""")
    values = [np.arange(24, dtype=np.int8).reshape(1, 2, 3, 4)]
    cleaned = remove_layout_copies(module)
    assert sum(op.name == "linalg.transpose" for op in cleaned.walk()) == remaining
    np.testing.assert_array_equal(reference.evaluate(cleaned, values)[0], reference.evaluate(module, values)[0], strict=True)


def test_a_conversion_writes_its_result_in_the_order_the_device_reads():
    module = ir.parse("""
    #same = affine_map<(i, j, k) -> (i, j, k)>
    module {
      func.func @forward(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xi8> {
        %e = tensor.empty() : tensor<2x3x4xi8>
        %codes = linalg.generic {indexing_maps = [#same, #same], iterator_types = ["parallel", "parallel", "parallel"]}
            ins(%x : tensor<2x3x4xf32>) outs(%e : tensor<2x3x4xi8>) attrs = {prov.int8_conversion = 0 : i64} {
        ^bb0(%v: f32, %o: i8):
          %code = arith.fptosi %v : f32 to i8
          linalg.yield %code : i8
        } -> tensor<2x3x4xi8>
        %f = tensor.empty() : tensor<3x4x2xi8>
        %last = linalg.transpose ins(%codes : tensor<2x3x4xi8>) outs(%f : tensor<3x4x2xi8>) permutation = [1, 2, 0]
        return %last : tensor<3x4x2xi8>
      }
    }
    """)
    values = [np.arange(-12, 12, dtype=np.float32).reshape(2, 3, 4)]
    before = reference.evaluate(module, values)[0]
    function = ir.entry_function(module)
    merge_loops(function)
    module.verify()
    loop, = [op for op in function.body.block.ops if op.name.startswith("linalg.")]
    assert list(loop.inputs) == list(function.args)
    np.testing.assert_array_equal(reference.evaluate(module, values)[0], before, strict=True)


@pytest.mark.parametrize("repeat", [2, 3, 7])
@pytest.mark.parametrize("transpose", [False, True])
def test_read_repeated_axis_preserves_visible_broadcast(repeat, transpose):
    from merlin.compiler.global_opt.host_views import fold_repeated_reads

    rows = 2 * repeat
    shape = f"2x{repeat}x4xi32"
    view = f"{rows}x4xi32"
    read = f"%v = tensor.extract %merged[%r, %c] : tensor<{view}>"
    if transpose:
        read = f"""
        %init = tensor.empty() : tensor<4x{rows}xi32>
        %t = linalg.transpose ins(%merged : tensor<{view}>) outs(%init : tensor<4x{rows}xi32>)
                              permutation = [1, 0]
        %v = tensor.extract %t[%c, %r] : tensor<4x{rows}xi32>"""
    text = f"""
    module {{
      func.func @forward(%a: tensor<2x1x4xi32>) -> (tensor<1xi32>, tensor<{shape}>) {{
        %dest = tensor.empty() : tensor<{shape}>
        %copies = linalg.generic {{
          indexing_maps = [affine_map<(i,j,k) -> (i,0,k)>, affine_map<(i,j,k) -> (i,j,k)>],
          iterator_types = ["parallel", "parallel", "parallel"]
        }} ins(%a : tensor<2x1x4xi32>) outs(%dest : tensor<{shape}>) {{
        ^bb0(%x: i32, %y: i32):
          linalg.yield %x : i32
        }} -> tensor<{shape}>
        %flat = tensor.collapse_shape %copies [[0,1,2]] : tensor<{shape}> into tensor<{4*rows}xi32>
        %merged = tensor.expand_shape %flat [[0,1]] output_shape [{rows},4]
            : tensor<{4*rows}xi32> into tensor<{view}>
        %r = arith.constant {repeat} : index
        %c = arith.constant 2 : index
        {read}
        %out = tensor.from_elements %v : tensor<1xi32>
        return %out, %copies : tensor<1xi32>, tensor<{shape}>
      }}
    }}
    """
    module = ir.parse(text)
    function = ir.entry_function(module)
    merge_loops(function)
    assert fold_repeated_reads(function) == 1
    module.verify()
    a = np.arange(8, dtype=np.int32).reshape(2, 1, 4)
    value, live = reference.evaluate(module, [a])
    np.testing.assert_array_equal(value, [6])
    np.testing.assert_array_equal(live, np.repeat(a, repeat, axis=1))

    modified = ir.parse(text.replace("linalg.yield %x", "%z = arith.addi %x, %x : i32\n          linalg.yield %z"))
    assert fold_repeated_reads(ir.entry_function(modified)) == 0
