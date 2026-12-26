import shutil
import subprocess
from types import SimpleNamespace

import pytest

from merlin.compiler.frontend import ir
from merlin.infra.processes import run
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import bufferize, finish_host_graph, replace_with_call
from merlin.runtime.host_phase import HostProfile


def test_host_bufferization_preserves_a_broadcast_nested_reduction(tmp_path):
    from xdsl.dialects import memref

    try:
        llvm_tool("mlir-opt")
    except ToolNotFound as error:
        pytest.skip(str(error))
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


def test_native_host_calls_preserve_float_global_bits_and_ssa_edges(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(str(error))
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
        pytest.skip(str(error))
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
        pytest.skip(str(error))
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
