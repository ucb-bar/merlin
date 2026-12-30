"""Pin and run the two external scalar definitions and one decoded processor extension."""

import ctypes as c
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts.authored import load_systems
from merlin.testgen.qualification.tiles import replay_tile
from tests.integration.contracts.test_native_streams import pinned

HARNESS = Path(__file__).with_name("tile_reference")
PTR = c.c_void_p


def geometry(name):
    (system,), _ = load_systems(Path("examples/designs") / name / "spec")
    return system.component("matrix").tile


def scalar(root, name, tmp_path):
    # Extract only the literal C function. Do not import an external compiler.
    if name == "kodiak":
        text = (root / "src/kodiak/lower/opu_kernel.py").read_text()
        signature = "void {func_name}"
        dimensions = 3
    else:
        text = (root / "src/iris/lower/vme_kernel.py").read_text()
        signature = "static void merlin_vme_scalar"
        dimensions = 7
    start = text.index(signature)
    stop = text.index("\n}}", start) + 3
    code = (
        text[start:stop]
        .replace(signature, "void oracle")
        .replace("{{", "{")
        .replace("}}", "}")
    )
    path = tmp_path / "oracle.c"
    path.write_text("#include <stdint.h>\n#include <stddef.h>\n" + code)
    out = tmp_path / "oracle.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Werror",
            "-shared",
            "-fPIC",
            path,
            "-o",
            out,
        ],
        check=True,
    )
    fn = c.CDLL(str(out)).oracle
    fn.argtypes = [PTR] * 4 + [c.c_size_t] * dimensions
    fn.restype = None
    return fn


@pytest.mark.parametrize("name", ["iris", "kodiak"])
def test_pinned_k_major_matrices(tmp_path, name):
    root = pinned(f"MERLIN_TEST_{name.upper()}_SRC", name, f"{name}-mlir")
    fn = scalar(root, name, tmp_path)
    tile = geometry(name)
    rng = np.random.default_rng(921)
    for k in (1, 3, 4, 5, 9, 17):
        for seeded in (False, True):
            m, n = (31, 17) if name == "iris" and k % 2 else (tile.edge, tile.edge)
            a = rng.integers(-128, 128, (k, m), dtype=np.int8)
            b = rng.integers(-128, 128, (k, n), dtype=np.int8)
            seed = rng.integers(-(2**31), 2**31, n, dtype=np.int32) if seeded else None
            if seeded:
                seed[0] = 2**31 - 1
                a[:, 0] = b[:, 0] = -128
            expected = np.empty((m, n), np.int32)
            limits = () if name == "kodiak" else (0, 0, m, n)
            fn(
                expected.ctypes.data,
                a.ctypes.data,
                b.ctypes.data,
                seed.ctypes.data if seeded else None,
                m,
                n,
                k,
                *limits,
            )
            # The second reference adds bias with a separate vector operation after readout.
            actual, _ = replay_tile(
                tile, tile.unit.slots[0], a, b, seed if tile.unit.broadcast else None
            )
            if seeded and not tile.unit.broadcast:
                actual += seed
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("registers,max_group", [(2, 1), (4, 2), (8, 4), (16, 8)])
def test_decoded_extension_with_unknown_file_size(tmp_path, registers, max_group):
    root = pinned("MERLIN_TEST_KODIAK_SRC", "kodiak", "kodiak-mlir")
    tile = geometry("kodiak")
    out = tmp_path / "decoded.so"
    # No generated header or register-count attestation for this revision.
    # Vary the missing counts and restrict the trace to the referenced slot.
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O1",
            "-Wall",
            "-shared",
            "-fPIC",
            "-I",
            HARNESS,
            "-I",
            root / "spike",
            f"-DOPU_MATRIX_REGS={registers}",
            f"-DOPU_MAX_LMUL={max_group}",
            HARNESS / "decoded.cc",
            "-o",
            out,
        ],
        check=True,
    )
    fn = c.CDLL(str(out)).decoded
    fn.argtypes = [PTR] * 4 + [c.c_uint, c.c_bool]
    fn.restype = None
    rng = np.random.default_rng(902)
    for k in (1, 3, 7):
        a = rng.integers(-128, 128, (k, 64), dtype=np.int8)
        b = rng.integers(-128, 128, (k, 64), dtype=np.int8)
        seed = np.full(64, 2**31 - 1, dtype=np.int32)
        a[:, 0] = b[:, 0] = -128
        observed, _ = replay_tile(tile, 1, a, b, seed)
        expected = np.empty((64, 2, 64), dtype=np.int32)
        for rows in (False, True):
            fn(
                expected.ctypes.data,
                a.ctypes.data,
                b.ctypes.data,
                seed.ctypes.data,
                k,
                rows,
            )
            np.testing.assert_array_equal(observed, expected[:, 0])
            # rd[4] changes the readout. A row claim for the same indices is invalid.
            assert not np.array_equal(observed, expected[:, 1])
            i, j = np.indices((64, 64))
            np.testing.assert_array_equal(
                observed[(i & 31) | (j & 32), (j & 31) | (i & 32)], expected[:, 1]
            )
            with pytest.raises(ValueError, match="orientation"):
                tile.row_group(16)


def test_pinned_matrix_extension_on_live_vector_state(tmp_path):
    from merlin.contracts import load_design
    from merlin.testgen.qualification.systems import qualify_system

    root = pinned("MERLIN_TEST_KODIAK_SRC", "kodiak", "kodiak-mlir")
    out = tmp_path / "control.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O1",
            "-Wall",
            "-shared",
            "-fPIC",
            "-I",
            HARNESS,
            "-I",
            root / "spike",
            HARNESS / "decoded.cc",
            "-o",
            out,
        ],
        check=True,
    )
    execute = c.CDLL(str(out)).gated
    execute.argtypes = [c.c_uint, c.c_uint, c.c_bool, c.c_bool, c.c_uint]
    execute.restype = c.c_int
    # Include an unrelated implementation first to exercise source selection before mode binding.
    sources = [load_design("examples/designs/muon/spec")]
    (system,), _ = load_systems(
        Path("examples/designs/kodiak/spec"), components=sources
    )
    result = qualify_system(system, sources)
    samples = [
        c["outer_accumulator"]["issue"]
        for c in result["components"].values()
        if "outer_accumulator" in c
    ]
    assert len(samples) == 2 and samples[0] == samples[1]
    issue = samples[0]
    assert issue["status"] == "checked_cpu" and not issue["tile_encoding_checked"]
    assert [r["length"] for r in issue["cases"]] == [0, 1, 8, 64]
    for row in issue["cases"]:
        assert row["last_element"] == execute(row["length"], 0, False, True, 512)
    assert issue["refused"] == ["restart", "disabled", "illegal"]
    assert execute(64, 2, False, True, 512) == -1
    assert execute(64, 0, False, False, 512) == -1
    assert execute(64, 0, True, True, 512) == -1
    assert execute(64, 0, False, True, 256) == -1


# Counter initialization and output digest follow Merlin c7beec8ad0 matrix_kernel_test.py.
def tensor(seed, stream, dims, amp):
    x = np.arange(np.prod(dims), dtype=np.uint64) ^ np.uint64(seed << 40 | stream << 32)
    x += np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> 31)
    return ((x >> 32) % (amp * 2 + 1)).astype(np.int32).reshape(dims) - amp


def test_archived_integer_tiles():
    root = pinned("MERLIN_TEST_IRIS_FRAME", "iris", "iris-mlir-frames")
    ev = root / "evidence/zvt_three_case_20261106"
    receipt = json.loads((ev / "receipt.json").read_bytes())
    tile = geometry("iris")
    total = 0
    for model in ("spike", "rtl"):
        assert (
            receipt[model + "_rc"] == 0
            and "KT DONE" in (ev / (model + ".log")).read_text()
        )
    for case in receipt["cases"]:
        s = case["shape"]
        k, m, n, amp = [s[l] for l in ["k", "m", "n", "amplitude"]]
        h = 0xCBF29CE484222325
        rows = 0
        for batch in range(s["batch"]):
            seed = s["seed"] + batch
            a, b = [
                tensor(seed, st, (k, len_), amp).astype(np.int8)
                for st, len_ in [(1, m), (2, n)]
            ]
            bias = (
                tensor(seed, 3, (n,), 1000)
                if s["bias"]
                else np.zeros(n, dtype=np.int32)
            )
            out = np.empty((m, n), dtype=np.int32)
            for i in range(0, m, tile.edge):
                for j in range(0, n, tile.edge):
                    part, _ = replay_tile(
                        tile,
                        rows % 4,
                        a[:, i : i + tile.edge],
                        b[:, j : j + tile.edge],
                        None,
                    )
                    out[i : i + tile.edge, j : j + tile.edge] = part
                    rows += 1
            out += bias
            assert np.array_equal(out, a.T.astype(np.int32) @ b + bias)
            for byte in out.astype("<i4").tobytes():
                h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        total += m * n * s["batch"]
        for model in ("rtl", "spike"):
            r = case[model]
            assert h == int(r["digest"], 0)
            assert r["mismatches"] == r["unwritten"] == r["guard_bad"] == 0
            assert (
                f"KT CASE {s['name']} 0 0 -1 -1 0 0 0 {h:#018x} {r['kernel_cycles']}"
                in (ev / (model + ".log")).read_text()
            )
    assert total == 6397
