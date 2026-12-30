import ctypes
import json
import shutil
import subprocess

import numpy as np
import pytest

from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import DataCache, HostProfile, compile_host

CACHE = DataCache(16384, 64)


def source(shape, order, body="linalg.yield %x : bf16"):
    """A bufferized permute, in which result axis i is source axis order[i]."""
    loops = [f"d{axis}" for axis in range(len(shape))]
    domain = ", ".join(loops)
    read = ", ".join(loops[order.index(axis)] for axis in range(len(shape)))
    before = "x".join(map(str, shape))
    after = "x".join(str(shape[axis]) for axis in order)
    return f"""func.func @forward(%a: memref<{before}xbf16>, %b: memref<{after}xbf16>) {{
      linalg.generic {{indexing_maps = [affine_map<({domain}) -> ({read})>, affine_map<({domain}) -> ({domain})>],
          iterator_types = [{', '.join(['"parallel"'] * len(shape))}]}}
          ins(%a : memref<{before}xbf16>) outs(%b : memref<{after}xbf16>) {{
      ^bb0(%x: bf16, %old: bf16):
        {body}
      }}
      return
    }}"""


def run(directory, text, shape, order, cache):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("a native C compiler is required")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    directory.mkdir()
    (directory / "host.mlir").write_text(text)
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    profile = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",), data_cache=cache)
    artifact = compile_host(directory / "host.mlir", directory, 2, 60, profile=profile)
    library = directory / "host.so"
    subprocess.run([cc, "-shared", artifact, "-o", library], check=True)
    # Random words hold every kind of BF16 value, including NaNs with a payload.
    values = np.random.default_rng(7).integers(0, 1 << 16, shape, dtype=np.uint16)
    result = np.zeros([shape[axis] for axis in order], np.uint16)
    pointer = ctypes.c_void_p
    ctypes.CDLL(str(library)).forward(pointer(values.ctypes.data), pointer(result.ctypes.data))
    np.testing.assert_array_equal(result, values.transpose(order))
    return json.loads((directory / "compile.json").read_text())


@pytest.mark.parametrize(("shape", "order", "sizes"), [
    ((1, 288, 625), (0, 2, 1), [0, 32, 32]),
    ((1, 25, 25, 32), (0, 3, 1, 2), [0, 0, 2, 0]),
    ((1, 17, 5, 3, 10, 32), (0, 5, 3, 1, 4, 2), [0, 0, 1, 1, 7, 0]),
])
def test_a_permute_larger_than_the_cache_moves_the_same_words_in_blocks(tmp_path, shape, order, sizes):
    text = source(shape, order)
    assert "blocked_permutes" not in run(tmp_path / "plain", text, shape, order, None)
    assert run(tmp_path / "blocked", text, shape, order, CACHE)["blocked_permutes"] == 1
    assert f"tile_sizes {sizes}" in (tmp_path / "blocked/block_permutes.mlir").read_text()
    assert (tmp_path / "blocked/host-blocked.mlir").read_text().count('"scf.for"') == sum(map(bool, sizes))


@pytest.mark.parametrize(("shape", "order"), [
    ((1, 64, 49), (0, 2, 1)),          # both operands fit the cache
    ((1, 25, 10000), (0, 2, 1)),       # one line of each source row fits, so the loops already reuse every line
    ((64, 8, 64), (1, 0, 2)),          # both operands run along the same axis
    ((100, 32, 32), (0, 2, 1)),        # each step of the outer loop fits the cache
    ((64, 517), (1, 0)),               # so do the 64 lines that one pass of the inner loop reads
])
def test_a_permute_that_already_reuses_its_lines_stays_as_it_is(tmp_path, shape, order):
    text = source(shape, order)
    plain = run(tmp_path / "plain", text, shape, order, None)
    assert run(tmp_path / "cached", text, shape, order, CACHE) == plain
    assert (tmp_path / "cached/host.llvm.mlir").read_bytes() == (tmp_path / "plain/host.llvm.mlir").read_bytes()


def test_only_the_move_beside_an_equally_shaped_computation_is_blocked(tmp_path):
    shape, order = (288, 625), (1, 0)
    text = source(shape, order)
    start, end = text.index("linalg.generic"), text.index("return")
    twice = text[start:end].replace("linalg.yield %x", "%y = arith.addf %x, %x : bf16\n        linalg.yield %y")
    record = run(tmp_path / "both", text[:start] + twice + text[start:], shape, order, CACHE)
    assert record["blocked_permutes"] == 1
    computed, moved = (tmp_path / "both/host-blocked.mlir").read_text().split('"arith.addf"')
    assert '"scf.for"' not in computed and moved.count('"scf.for"') == 2


def test_only_a_pure_move_is_blocked():
    from merlin.compiler.frontend import ir
    from merlin.compiler.global_opt.host_permute import _permute

    shape, order = (288, 625), (1, 0)
    move, add = (next(op for op in ir.parse(source(shape, order, *body)).walk() if op.name == "linalg.generic")
                 for body in ((), ("%y = arith.addf %x, %x : bf16\n        linalg.yield %y : bf16",)))
    assert _permute(move) == ([625, 288], [[1, 0], [0, 1]], 2)
    assert _permute(add) is None


@pytest.mark.parametrize("cache", [16384, {"bytes": 16384}, {"bytes": 16384, "line_bytes": 0}, {}])
def test_a_host_profile_refuses_an_incomplete_cache(tmp_path, cache):
    path = tmp_path / "runtime/host.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"data_cache": {"bytes": 16384, "line_bytes": 64}}))
    assert HostProfile.load(tmp_path).data_cache == CACHE
    path.write_text(json.dumps({"data_cache": cache}))
    with pytest.raises(ValueError, match="invalid host profile options"):
        HostProfile.load(tmp_path)


@pytest.mark.parametrize(("add_bias", "cache", "tiles"), [
    (False, CACHE, 1),
    (True, CACHE, 1),
    (True, DataCache(2048, 64), 0),  # two 16x16 tiles fit only if we ignore the bias
    (False, DataCache(2048, 2), 0),  # a line cannot hold one element
])
def test_mixed_graph_tiles_the_move_before_the_device_call(tmp_path, add_bias, cache, tiles):
    from types import SimpleNamespace

    from merlin.compiler.frontend import ir
    from merlin.runtime.host_calls import compile_host_graph, replace_with_call

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("a native C compiler is required")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    add = """
        %adjusted = linalg.generic {
          indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,0)>, affine_map<(i,j) -> (i,j)>],
          iterator_types = ["parallel", "parallel"]}
          ins(%a, %bias : tensor<193x257xi32>, tensor<193x1xi32>) outs(%e : tensor<193x257xi32>) {
        ^bb0(%v: i32, %b: i32, %unused: i32):
          %sum = arith.addi %v, %b : i32
          linalg.yield %sum : i32
        } -> tensor<193x257xi32>"""
    module = ir.parse(f"""
    module {{
      func.func @forward(%x: tensor<257x193xi32>, %bias: tensor<193x1xi32>) -> tensor<193x257xi32> {{
        %e = tensor.empty() : tensor<193x257xi32>
        %a = linalg.transpose ins(%x : tensor<257x193xi32>) outs(%e : tensor<193x257xi32>)
             permutation = [1, 0]
        {add if add_bias else ""}
        %y = "test.call"({"%adjusted" if add_bias else "%a"}) : (tensor<193x257xi32>) -> tensor<193x257xi32>
        return %y : tensor<193x257xi32>
      }}
    }}
    """)
    call, = [op for op in module.walk() if ir.op_name(op) == "test.call"]
    replace_with_call(module, call, "copy_words")
    triple = subprocess.check_output([cc, "-dumpmachine"], text=True).strip()
    profile = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",), data_cache=cache)
    tools = SimpleNamespace(profile=profile, cc=cc, cflags=("-fPIC",))
    stats = {}
    obj, _ = compile_host_graph(module, tmp_path, tools, stats=stats)
    assert stats.get("blocked_permutes", 0) == tiles
    provider = tmp_path / "device.c"
    provider.write_text("""
    #include <string.h>
    void copy_words(const int *x, int *out) { memcpy(out, x, 257 * 193 * sizeof(int)); }
    """)
    lib = tmp_path / "host.so"
    subprocess.run([cc, "-shared", "-fPIC", provider, obj, "-o", lib], check=True)
    forward = ctypes.CDLL(str(lib)).forward
    forward.argtypes = [ctypes.c_void_p] * 3
    forward.restype = None
    x = np.arange(257 * 193, dtype=np.int32).reshape(257, 193)
    bias = np.arange(-96, 97, dtype=np.int32).reshape(193, 1)
    out = np.zeros((193, 257), dtype=np.int32)
    forward(x.ctypes.data, bias.ctypes.data, out.ctypes.data)
    np.testing.assert_array_equal(out, x.T + bias if add_bias else x.T)
