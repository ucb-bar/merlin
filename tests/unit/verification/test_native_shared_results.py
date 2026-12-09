"""Programs whose results share one buffer must lower through ``merlin.infra.mlir.tensor_to_llvm``.

Before llvm/llvm-project#220232 (on LLVM main, absent from a47bddcce), ``buffer-results-to-out-params{hoist-static-allocs}``
replaces a returned allocation with the first result's out-param and erases it, then reaches the erased
allocation again for the second result, and ``mlir-opt`` segfaults.
"""

import os
import subprocess

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.cse import eliminate_common
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.verification.native import compile_program, execute

try:
    for _tool in ("mlir-opt", "mlir-translate", "clang"):
        resolve(_tool)
except ToolNotFound as missing:  # pragma: no cover - depends on the machine
    pytest.skip(f"native execution needs {missing}", allow_module_level=True)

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
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_native_execution_of_results_sharing_a_buffer(name, tmp_path):
    """The compile path of ``merlin verify --native`` (``merlin.verification.native``)."""
    compiled = compile_program(PROGRAMS[name], tmp_path)
    x = np.arange(4, dtype=np.float32)
    outputs, _ = execute(compiled, [x], repeats=1)
    assert len(outputs) == 2 and all(np.array_equal(out, 2 * x) for out in outputs)


@pytest.mark.parametrize("name", PROGRAMS)
def test_host_phase_lowering_of_results_sharing_a_buffer(name):
    """The pipeline ``merlin.runtime.host_phase.compile_host`` runs (bare-pointer convention)."""
    done = subprocess.run([resolve("mlir-opt").path, "-", f"--pass-pipeline={tensor_to_llvm(bare_pointers=True)}",
                           "-o", os.devnull], input=PROGRAMS[name], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"mlir-opt exited with {done.returncode}\n{done.stderr}"
