"""Programs whose results share one buffer must lower through ``merlin.infra.mlir.tensor_to_llvm``.

Before llvm/llvm-project#220232 (on LLVM main, absent from a47bddcce), ``buffer-results-to-out-params{hoist-static-allocs}``
replaces a returned allocation with the first result's out-param and erases it, then reaches the erased
allocation again for the second result, and ``mlir-opt`` segfaults.
"""

import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.cse import eliminate_common
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import compile_host_graph
from merlin.runtime.host_phase import HostProfile, compile_host
from merlin.verification.native import compile_program, execute

DOUBLE = """
    %{v}_init = tensor.empty() : tensor<4xf32>
    %{v} = linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
                           iterator_types = ["parallel"]}}
        ins(%x : tensor<4xf32>) outs(%{v}_init : tensor<4xf32>) {{
    ^bb0(%in: f32, %out: f32):
      %sum = arith.addf %in, %in : f32
      linalg.yield %sum : f32
    }} -> tensor<4xf32>"""


def forward(body: str, results: str) -> str:
    types = "tensor<4xf32>, tensor<4xf32>"
    return f"func.func @forward(%x: tensor<4xf32>) -> ({types}) {{{body}\n    func.return {results} : {types}\n}}\n"


def merged_by_normalize(text: str) -> str:
    module = ir.parse(text)
    assert eliminate_common(ir.entry_function(module)) == 2  # the tensor.empty and the linalg.generic
    return ir.print_generic(module)


PROGRAMS = {
    # One value returned twice, as model2MLIR captures a Hugging Face model called with
    # output_hidden_states=True (hidden_states[-1] is last_hidden_state).
    "same-value": forward(DOUBLE.format(v="y"), "%y, %y"),
    # Two values that bufferize to one allocation: a reshape round trip folds back onto %y,
    # as in one step of a single-layer nn.GRU (output and h_n are views of the last state).
    "same-buffer": forward(DOUBLE.format(v="y") + """
    %row = tensor.expand_shape %y [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
    %flat = tensor.collapse_shape %row [[0, 1]] : tensor<1x4xf32> into tensor<4xf32>""", "%y, %flat"),
    # Two identical computations, which normalize's eliminate_common merges into `return %y, %y`.
    "merged-by-normalize": merged_by_normalize(forward(DOUBLE.format(v="y") + DOUBLE.format(v="z"), "%y, %z")),
    "whole-slice": forward(DOUBLE.format(v="y") + """
    %all = tensor.extract_slice %y[0] [4] [1] : tensor<4xf32> to tensor<4xf32>""", "%y, %all"),
    "whole-insert": forward(DOUBLE.format(v="y") + """
    %e = tensor.empty() : tensor<4xf32>
    %all = tensor.insert_slice %y into %e[0] [4] [1] : tensor<4xf32> into tensor<4xf32>""", "%y, %all"),
    # The host graph pipeline canonicalizes first, which folds this copy onto %y.
    "copied-value": forward(DOUBLE.format(v="y") + """
    %e = tensor.empty() : tensor<4xf32>
    %copy = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
                            iterator_types = ["parallel"]}
        ins(%y : tensor<4xf32>) outs(%e : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<4xf32>""", "%y, %copy"),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_native_execution_of_results_sharing_a_buffer(name, tmp_path):
    """The compile path of ``merlin verify --native`` (``merlin.verification.native``)."""
    try:
        for tool in ("mlir-opt", "mlir-translate", "clang"):
            resolve(tool)
    except ToolNotFound as missing:
        pytest.skip(f"needs mlir-opt, mlir-translate and clang from the LLVM that third_party/build-llvm.sh builds on PATH: {missing}")

    compiled = compile_program(PROGRAMS[name], tmp_path)
    x = np.arange(4, dtype=np.float32)
    outputs, _ = execute(compiled, [x], repeats=1)
    assert len(outputs) == 2 and all(np.array_equal(out, 2 * x) for out in outputs)


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("route", ["host phase", "host graph"])
def test_host_execution_of_results_sharing_a_buffer(name, route, tmp_path):
    """Compile through the host runtime and check both caller-owned outputs."""
    try:
        cc = resolve("cc").path
        for tool in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(tool)
    except ToolNotFound as missing:
        pytest.skip(f"needs a host C compiler (cc on PATH) and the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {missing}")

    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    profile = HostProfile(target_triple=triple)
    if route == "host phase":
        source = tmp_path / "source.mlir"
        source.write_text(PROGRAMS[name])
        artifact = compile_host(source, tmp_path, 3, 30, profile=profile)
    else:
        tools = SimpleNamespace(cc=cc, cflags=(), profile=profile)
        artifact, _ = compile_host_graph(ir.parse(PROGRAMS[name]), tmp_path, tools, timeout=30)
    runner = tmp_path / "runner.c"
    runner.write_text("""\
extern void forward(const float *, float *, float *);

int main(void) {
  const float input[] = {1, 2, 3, 4};
  float first[4] = {0}, second[4] = {0};
  forward(input, first, second);
  for (int i = 0; i < 4; ++i)
    if (first[i] != 2 * input[i] || second[i] != first[i])
      return 1;
  return 0;
}
""")
    executable = tmp_path / "run"
    subprocess.run([cc, "-no-pie", runner, artifact, "-o", executable], check=True, capture_output=True)
    subprocess.run([executable], check=True, capture_output=True, timeout=30)
