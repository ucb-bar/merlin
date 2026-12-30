"""Replay every bound tile through its recorded bytes without importing the OOT checker."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from merlin.common.digest import sha256_bytes, sha256_file
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.runtime.device_image import load_image
from merlin.testgen.qualification.device import bound_cases
from merlin.verification.numerical import load_program


def _pack(slot, array):
    dtype, layout = slot["dtype"], slot["layout"]
    if dtype == "fp8_e4m3fn":
        assert layout == "row_major"
        return array.tobytes()
    assert (dtype, layout) == ("bf16", "bf16_column_halves")
    # The two matrix registers hold left and right halves of the logical tile.
    return array.reshape(32, 2, 16).transpose(1, 0, 2).tobytes()


def _frame(abi, program, signature):
    first = min(slot["address"] for slot in abi["inputs"])
    last = max(slot["address"] + slot["bytes"] for slot in abi["outputs"]) + 32
    frame = bytearray([0x5A]) * (last - first)
    used = set()
    high = 0
    for group, arrays in (("inputs", program.arguments), ("outputs", program.goldens)):
        if group == "outputs":
            expected = frame[:]
        for slot, array in zip(abi[group], arrays, strict=True):
            data = _pack(slot, array)
            if signature is not None and slot["dtype"] == "fp8_e4m3fn":
                signature.check_finite_operand(data)
                high += sum((value & 120) == 120 for value in data)
            start = slot["address"] - first
            end = start + len(data)
            assert slot["bytes"] == len(data) and 0 <= start < end <= len(frame)
            assert used.isdisjoint(range(start, end))
            used.update(range(start, end))
            if group == "outputs":
                expected[start:end] = data
                data = bytes(byte ^ 255 for byte in data)
            frame[start:end] = data
    return first, frame, expected, high


def test_fresh_bound_panel_against_full_memory(tmp_path):
    if not os.environ.get("MERLIN_TEST_TILE_CAPTURE"):
        pytest.skip("set MERLIN_TEST_TILE_CAPTURE to the captured bound tiles, MERLIN_TEST_TILE_IMAGES to their compiled "
                    "device images (verification.json), MERLIN_IMAGE_RUNNER and MERLIN_IMAGE_RUNNER_SHA256")
    root = Path(os.environ["MERLIN_TEST_TILE_CAPTURE"])
    images = Path(os.environ["MERLIN_TEST_TILE_IMAGES"]).resolve()
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    digest = sha256_file(runner)
    assert digest == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    design = load_design("examples/designs/atlas/spec")
    signatures = virtual_tile_signatures(design)
    report = json.loads((images / "verification.json").read_text())
    seen = set()
    high = words = size = 0
    for case, interface, bundle, name in bound_cases(design, root):
        prior = report["cases"][case]
        assert prior["runner_sha256"] == digest and prior["interlocked"] is False
        compiled = images / case / "compiled"
        image = load_image(compiled / "compile.json", design, digest=prior["compile_sha256"])
        assert sha256_bytes(image.code) == prior["image_sha256"]
        assert image.record["input_sha256"] == sha256_file(interface)
        mapping = image.record["mapping"]
        assert case == f"{mapping}-{name}"
        finite = design.reduction_policy(mapping)["model"]["engine"] == "finite_binary_reference"
        program = load_program(bundle, name, io_only=True)
        base, frame, expected, upper = _frame(image.abi, program, signatures[mapping] if finite else None)
        assert frame == (images / case / "execution" / "initial.bin").read_bytes()
        work = tmp_path / case
        work.mkdir()
        (work / "input.bin").write_bytes(frame)
        (work / "program.bin").write_bytes(image.code)
        subprocess.run([runner, "program.bin", "--json", "status.json", "--max-cycles", "1000000",
                        "--dram", f"input.bin@{base}", "--dump-dram", f"output.bin@{base}:{len(frame)}"],
                       check=True, cwd=work, capture_output=True, timeout=15)
        result = json.loads((work / "status.json").read_text())
        assert result["halt"] == "ecall" and result["numerics"] == "rtl"
        assert (work / "output.bin").read_bytes() == expected
        high += upper
        words += sum(x.size for x in program.goldens)
        size += len(frame)
        seen.add(case)
    assert seen == report["cases"].keys()
    assert (len(seen), size, words, high) == (32, 209920, 33792, 362)
