import shutil
import subprocess

import pytest

from merlin.compiler.frontend import ir
from merlin.infra.processes import run
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import bufferize, replace_with_call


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
