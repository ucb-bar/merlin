import shutil
import subprocess
from types import SimpleNamespace

import pytest
from xdsl.dialects import scf

from merlin.compiler.frontend import ir
from merlin.compiler.global_opt.host_contraction import HostContractions, block_host_contractions
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import compile_host_graph
from merlin.runtime.host_phase import HostProfile


def source(m, n, k, *, extra="", noncontiguous=False):
    rhs_shape, rhs_indices = (f"{n}x{k}", "%j, %r") if noncontiguous else (f"{k}x{n}", "%r, %j")
    return f"""
module {{
  func.func @forward(%a: tensor<{m}x{k}xf64>, %b: tensor<{rhs_shape}xf64>,
                     %init: tensor<{m}x{n}xf64>) -> tensor<{m}x{n}xf64> {{
    %out = linalg.generic {{indexing_maps = [affine_map<(j, i) -> (i, j)>],
        iterator_types = ["parallel", "parallel"]}} outs(%init : tensor<{m}x{n}xf64>) {{
    ^bb0(%value: f64):
      %j = linalg.index 0 : index
      %i = linalg.index 1 : index
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %limit = arith.constant {k} : index
      %result = scf.for %r = %zero to %limit step %one iter_args(%acc = %value) -> (f64) {{
        %left = tensor.extract %a[%i, %r] : tensor<{m}x{k}xf64>
        %right = tensor.extract %b[{rhs_indices}] : tensor<{rhs_shape}xf64>
        {extra}
        %fma = math.fma %left, %right, %acc : f64
        scf.yield %fma : f64
      }}
      linalg.yield %result : f64
    }} -> tensor<{m}x{n}xf64>
    return %out : tensor<{m}x{n}xf64>
  }}
}}
"""


def matmul(m, n, k):
    return f"""
module {{
  func.func @forward(%a: tensor<{m}x{k}xf64>, %b: tensor<{k}x{n}xf64>,
                     %init: tensor<{m}x{n}xf64>) -> tensor<{m}x{n}xf64> {{
    %out = linalg.matmul ins(%a, %b : tensor<{m}x{k}xf64>, tensor<{k}x{n}xf64>)
        outs(%init : tensor<{m}x{n}xf64>) -> tensor<{m}x{n}xf64>
    return %out : tensor<{m}x{n}xf64>
  }}
}}
"""


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize(("m", "n", "k", "lanes"), [(3, 11, 7, 4), (2, 6, 9, 2), (2, 3, 5, 4), (1, 1, 5, 8)])
def test_blocked_host_preserves_rounding(tmp_path, m, n, k, lanes, fused):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("C compiler unavailable")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")

    module = ir.parse((source if fused else matmul)(m, n, k))
    update = "fma(a[i*K+k], b[k*N+j], exact)" if fused else "a[i*K+k] * b[k*N+j] + exact"
    for mode in (1, lanes):
        folder = tmp_path / str(mode)
        folder.mkdir()
        triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
        tools = SimpleNamespace(profile=HostProfile(target_triple=triple, contraction_lanes=mode), cc=cc, cflags=(),
                                child_env=lambda: None)
        stats = HostContractions()
        obj, _ = compile_host_graph(module.clone(), folder, tools, contractions=stats)
        blocked = int(min(mode, n) > 1)
        assert stats == HostContractions(1, m * n * k, n, blocked, blocked * m * n * k)
        runner = folder / "runner.c"
        runner.write_text(f"""
#include <math.h>
#include <stdio.h>
#include <string.h>
enum {{ M = {m}, N = {n}, K = {k} }};
extern void forward(double*, double*, double*, double*);
int main(void) {{
    double a[M*K], b[K*N], initial[M*N], output[M*N];
    for (int i = 0; i < M*K; ++i) a[i] = (i % 2 ? -1.0 : 1.0) * (1.0 + i * 0x1p-47);
    for (int i = 0; i < K*N; ++i) b[i] = (i % 3 ? 0.5 : 0x1p-50) * (1.0 + i * 0x1p-47);
    for (int i = 0; i < M*N; ++i) initial[i] = (i + 1) / 100.0;
    forward(a, b, initial, output);
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {{
        double exact = (i*N + j + 1) / 100.0;
        for (int k = 0; k < K; ++k) exact = {update};
        if (memcmp(&exact, &output[i*N+j], sizeof(exact))) return 2;
    }}
    return fwrite(output, sizeof(*output), M*N, stdout) != M*N;
}}
""")
        binary = folder / "run"
        subprocess.run([cc, "-ffp-contract=off", runner, obj, "-lm", "-o", binary], check=True, capture_output=True)
        (folder / "result").write_bytes(subprocess.check_output([binary]))

    assert (tmp_path / "1/result").read_bytes() == (tmp_path / f"{lanes}/result").read_bytes()
    transformed = ir.parse((tmp_path / f"{lanes}/host.mlir").read_text())
    loop_sizes = {len(op.res) for op in transformed.walk() if isinstance(op, scf.ForOp)}
    width = min(n, lanes)
    assert loop_sizes == ({1, width, n % width} - {0} if width > 1 else {1} if fused else set())


@pytest.mark.parametrize("options", [dict(extra="%extra = arith.addf %left, %right : f64"),
                                     dict(noncontiguous=True)])
def test_unproven_body_or_lane_map_stays_intact(options):
    module = ir.parse(source(3, 11, 7, **options))
    before = ir.print_generic(module)
    stats = HostContractions()
    assert block_host_contractions(ir.entry_function(module), lanes=4, stats=stats) == 0
    assert stats == HostContractions()
    assert ir.print_generic(module) == before


def test_unproven_reduction_extent_stays_intact():
    text = source(3, 11, 7).replace("arith.constant 7 : index", "arith.constant 8 : index")
    module = ir.parse(text)
    assert block_host_contractions(ir.entry_function(module), lanes=4) == 0


def test_host_profile_reads_contraction_lanes(tmp_path):
    assert HostProfile.load(tmp_path).contraction_lanes == 1
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    profile = runtime / "host.json"
    profile.write_text('{"contraction_lanes": 4}')
    assert HostProfile.load(tmp_path).contraction_lanes == 4
    profile.write_text('{"contraction_lanes": 0}')
    with pytest.raises(ValueError, match="invalid host profile options"):
        HostProfile.load(tmp_path)
