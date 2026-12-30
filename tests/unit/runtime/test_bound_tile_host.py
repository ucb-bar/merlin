import ctypes
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.tiles import SOURCE, TILE, reference_recipe, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.infra.toolchains import ToolNotFound
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_calls import compile_host_graph
from merlin.runtime.host_phase import HostProfile
from merlin.verification.reference import evaluate, parse, storage_dtype


def tile_inputs(signature):
    rng = np.random.default_rng(310)
    m, n, k = signature.mnk
    args = []
    for shape, extent in zip(signature.shapes[:2], (m, n), strict=True):
        if signature.packed_format:
            raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
            codes = extent // 2 * k
            scales = codes + extent * (k // (2 * len(signature.lane_precision)))
            raw.flat[codes:scales] = rng.integers(123, 132, size=scales - codes, dtype=np.uint8)
            if signature.packed_format == "fp6_lut":
                for pair in range(extent // 2):
                    entries = rng.choice([0, 1, 6, 9, 11, 13, 32, 37, 40, 43, 45], size=16)
                    codebook = sum(int(entry) << (i * 6) for i, entry in enumerate(entries))
                    start = scales + pair * 12
                    raw.flat[start:start + 12] = np.frombuffer(codebook.to_bytes(12, "little"), np.uint8)
        elif signature.lane_precision:
            raw = rng.choice(np.array([0, 8, 24, 46, 54, 65, 71, 73, 74, 136, 162, 184, 198], np.uint8), shape)
            scale = (slice(None), -1) if not args else (-1, slice(None))
            raw[scale] = rng.integers(123, 132, size=(extent,), dtype=np.uint8)
        elif signature.element == "i8":
            raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
        else:
            raw = rng.choice(np.array([0, 8, 13, 23, 54, 62, 73, 113, 119, 136, 172, 207, 247], np.uint8), shape)
        args.append(raw)
    return args


@pytest.mark.parametrize(("target", "mapping", "seeded"), [
    ("gemmini", "matmul", False), ("atlas", "mxu0_matmul", False), ("atlas", "mxu1_matmul", False),
    ("atlas", "mxu0_matmul", True), ("atlas", "mxu1_matmul", True), ("mx_gemmini", "projection", False),
    ("mx_gemmini", "matmul_fp4", False), ("mx_gemmini", "matmul_fp6_lut", False),
])
def test_verified_tile_host_body_matches_independent_words(tmp_path, target, mapping, seeded):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    try:
        for name in ("mlir-opt", "mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    target_path = Path(__file__).resolve().parents[3] / "examples/designs" / target / "spec"
    design = load_design(target_path)
    signature = virtual_tile_signatures(design)[mapping]
    source = tile_program(design, mapping, seeded=seeded).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"bound_tiles": "host"}},
                             tile_recipe=reference_recipe(design, mapping))
    (tmp_path / "placed.mlir").write_text(lowered.text)
    triple = subprocess.check_output([compiler, "-dumpmachine"], text=True).strip()
    profile = HostProfile(target_triple=triple, object_flags=("-relocation-model=pic",))
    toolchain = SimpleNamespace(profile=profile, cc=compiler, cflags=(), child_env=lambda: None)
    obj, _ = compile_host_graph(ir.parse(lowered.text), tmp_path, toolchain)
    binary = tmp_path / "host.so"
    subprocess.run([compiler, "-shared", "-Wl,--no-undefined", obj, "-lm", "-o", binary], check=True, capture_output=True)
    module = ctypes.CDLL(str(binary))
    module.forward.argtypes = [ctypes.c_void_p] * (3 + seeded)
    module.forward.restype = None
    raw = tile_inputs(signature)
    if seeded:
        values = np.arange(np.prod(signature.shapes[-1]), dtype=np.int32) % 15 - 7
        raw.append(values.astype(storage_dtype("bf16")).reshape(signature.shapes[-1]))
        if mapping == "mxu0_matmul":
            raw[0][0] = 0
            raw[2][0, 0] = -0.0
    cases = [raw]
    if not seeded:
        zero_lhs = raw[0].copy()
        if signature.packed_format:
            extent, _, k = signature.mnk
            zero_lhs.flat[:extent // 2 * k] = 0
            if signature.packed_format == "fp6_lut":
                metadata = extent // 2 * k + extent * (k // (2 * len(signature.lane_precision)))
                zero_lhs.flat[metadata:] = 0
        elif signature.lane_precision:
            zero_lhs[:, :-1] = 0
        else:
            zero_lhs.fill(0)
        cases.append([zero_lhs, raw[1]])
        if signature.packed_format == "fp6_lut":
            # The first products are 28 x 10 = 280, below the 448 limit, and 28 x 28 = 784, above it.
            large = [np.zeros(shape, np.uint8) for shape in signature.shapes[:2]]
            for operand in large:
                operand[0, 512:544] = 127
            large[0][0, 15], large[1][0, 15 * 16] = 1, 0x21  # lane 15 holds sums above 256
            large[0][0, 544:556] = np.frombuffer((31 << 6).to_bytes(12, "little"), np.uint8)
            large[1][0, 544:556] = np.frombuffer(((25 << 6) | (31 << 12)).to_bytes(12, "little"), np.uint8)
            cases.append(large)

    for case in cases:
        expected = evaluate_virtual_tile(design, mapping, *(arr.tobytes() for arr in case))
        args = [value.view(storage_dtype(signature.element)) for value in case[:2]] + case[2:]
        interpreted, = evaluate(parse(lowered.text), args)
        assert interpreted.tobytes() == expected
        result = np.empty(signature.shapes[-1], dtype=storage_dtype(signature.result))
        module.forward(*(argument.ctypes.data for argument in args), result.ctypes.data)
        assert result.tobytes() == expected
