"""Capture three MXU0 cases and execute the selected tile and row-packing alternatives."""

import argparse
import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
from mxu0 import golden
from xdsl.dialects import tensor
from xdsl.parser import Parser

from merlin.contracts import load_design
from merlin.contracts.dialects.tile_runner import load_tile_dialect
from merlin.oot.engines import declarations
from merlin.oot.grading.atlas_capsule import execute_row_plan, execute_tile
from merlin.testgen.eqsat import generate
from merlin.testgen.quantization.floating import capture

DESIGN = Path(__file__).resolve().parents[1]
MAPPING = "mxu0_matmul"
TAIL_MNK = (7, 11, 17)


def cases(seed=27, *, pad_tail=True):
    yield "basic", None
    # Exact small integers give this logical tail a simple unpadded reference.
    rng = np.random.default_rng(seed)
    m, n, k = TAIL_MNK
    a = rng.integers(-2, 3, size=(m, k)).astype(np.float32)
    w = rng.integers(-2, 3, size=(k, n)).astype(np.float32)
    if pad_tail:
        a = np.pad(a, ((0, 32 - m), (0, 32 - k)))
        w = np.pad(w, ((0, 32 - k), (0, 32 - n)))
    yield "tail", (a, w)
    a, w = np.zeros((2, 32, 32), np.float32)
    a[0, :3] = 16
    w[:3, 0] = [16, 0.0625, -16]  # products 256, 1, -256
    w[:3, 1] = [16, -16, 0.0625]  # products 256, -256, 1
    yield "rounding", (a, w)


def check_boundary(name, logical, words):
    if name == "tail":
        m, n, k = TAIL_MNK
        expected = logical[0][:m, :k] @ logical[1][:k, :n]
        np.testing.assert_array_equal(words, np.pad(expected.astype(ml_dtypes.bfloat16).view(np.uint16),
                                                   ((0, words.shape[0] - m), (0, words.shape[1] - n))))
    if name == "rounding":
        np.testing.assert_array_equal(words[0, :2], [0, 0x3f80])


def row_dialect(repo):
    return load_tile_dialect(repo / "dialect/tile/tile.py", (tensor.Tensor,))


def run_rows(tile, program, args, binary, folder):
    return execute_row_plan(tile, program, args, binary, folder, DESIGN)


def fusion(design, capsule, binary, out, a, w):
    out.mkdir()
    other = np.frombuffer(a, np.uint8).reshape(32, 32)[::-1, ::-1].tobytes()
    for name, raw in zip(("a0.bin", "a1.bin", "weight.bin"), (a, other, w), strict=True):
        (out / name).write_bytes(raw)
    rows = out / "rows"
    candidates = generate(design, rows, mapping=MAPPING, rule="tile-rows", inputs=out)
    if candidates["alternatives"] != [2, 1] or not candidates["distinct_weights_refused"]:
        raise ValueError("expected both shared-weight alternatives and refusal for distinct weights")

    tile, ctx = row_dialect(capsule)

    # Original source returns the last 16 rows of A0.W and the first 16 of A1.W.
    expected = golden(a, w)[1024:] + golden(other, w)[:1024]
    result = {}
    for name, count in zip(("two-tiles", "row-packed"), candidates["alternatives"], strict=True):
        folder = out / name
        folder.mkdir()
        module = Parser(ctx, (rows / f"{name}.mlir").read_text()).parse_module()
        module.verify()
        actual, runs = run_rows(tile, module, (a, other, w), binary, folder)
        if actual != expected or len(runs) != count:
            raise ValueError(f"{name} changed the source result or dispatch count")
        result[name] = runs
    return {**result, "distinct_weights_refused": True}


def study(atlas_bin, out):
    from quantized_tile import lower_tile

    design = load_design(DESIGN / "spec")
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, logical in cases():
        case = out / name
        capsule = case / "capsule"
        capture(design, MAPPING, capsule, logical_inputs=logical)
        machine = case / "machine"
        _, _, instructions, stages = lower_tile(design, capsule, machine, atlas_bin, pipeline=["--atlas-compile"])
        binary = machine / "program.bin"
        binary.write_bytes(struct.pack(f"<{len(instructions)}I", *instructions))
        with np.load(capsule / "tensors.npz", allow_pickle=False) as data:
            a, w = (data[k].tobytes() for k in ("lhs_fp8", "rhs_fp8"))
            actual, report = execute_tile(binary, case / "penguin", a, w, golden(a, w), DESIGN)
            if actual != data["result_bf16"].astype("<u2").tobytes():
                raise ValueError(f"{name}: machine result differs from captured framework result")
        words = np.frombuffer(actual, "<u2").reshape(32, 32)
        check_boundary(name, logical, words)
        results[name] = report | {"stages": stages, "source_sha256": declarations.sha256(capsule / "program.mlir")}
        if name == "basic":
            results["fusion"] = fusion(design, capsule, binary, out / "fusion", a, w)
    results["compiler_sha256"] = {tool: declarations.sha256(atlas_bin / tool) for tool in ("atlas-opt", "atlas-emit")}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    study(args.atlas_bin, args.out)
