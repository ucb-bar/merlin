"""Standalone signed ternary products for the archived 32-row image ABI."""

import json
import os
import struct
import subprocess
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_file
from merlin.tools.cca.images import load_image
from merlin.tools.cca.lifting import lift
from merlin.tools.cca.word_image import _disjoint, _dma_schedule

SPEC = Path("examples/designs/atlas/spec")
PINS = json.loads((SPEC.parent / "provenance/sources.json").read_bytes())["sources"]["bank_qualification"]


@dataclass(frozen=True)
class Frame:
    address: int
    initial: bytes
    expected: bytes
    alternate: bytes | None


def frame(item):
    """The exact integer sum and every intermediate must fit in BF16."""
    def pack(result):
        bits = result.astype("<f4").view("<u4")
        assert not np.any(bits & 65535)
        return (bits >> 16).astype("<u2").reshape(32, 2, 16).transpose(1, 0, 2).tobytes()

    rng = np.random.default_rng(int(item.digest[:16], 16))
    base = min(p["address"] for p in item.inputs)
    output, = item.outputs
    assert output["layout"] == "bf16_column_halves" and output["bytes"] == 2048
    offset = output["address"] - base
    data = bytearray([0x5A]) * (offset + output["bytes"] + 64)
    pairs, seed = divmod(len(item.inputs), 2)
    answer = np.zeros((32, 32), dtype=np.int32)
    if seed:
        answer[:] = np.arange(1024).reshape(32, 32) % 37 - 14
    args = []
    alternate = None
    alphabet = np.array([0xB8, 0, 0x38], dtype=np.uint8)
    for _ in range(pairs):
        a, b = rng.integers(-1, 2, (2, 32, 32), dtype=np.int32)
        args.extend([alphabet[a + 1].tobytes(), alphabet[b + 1].tobytes()])
        answer += a @ b.T
        assert np.abs(answer).max() < 256
        if pairs == 1 and not seed:
            alternate = pack(b @ b.T)
    if seed:
        args.append(pack(np.arange(1024).reshape(32, 32) % 37 - 14))
    for port, values in zip(item.inputs, args, strict=True):
        start = port["address"] - base
        assert port["bytes"] == len(values) and 0 <= start < start + len(values) <= offset
        data[start:start + len(values)] = values
    initial = bytes(data)
    data[offset:offset + 2048] = pack(answer)
    expected = bytes(data)
    if alternate:
        data[offset:offset + 2048] = alternate
    return Frame(base, initial, expected, bytes(data) if alternate else None)


def recover(item, target):
    program = load_image(item.binary)
    trace = lift(program, target, entry=0)
    buffers = {f"{side}[{p['index']}]": {"address": p["address"], "bytes": p["bytes"]}
               for side, ports in (("inputs", item.inputs), ("outputs", item.outputs)) for p in ports}
    _disjoint(buffers)
    transfers, _ = _dma_schedule(trace["events"], buffers, target.spec["word_image"])
    for name, buf in buffers.items():
        parts = [t for t in transfers if t["tensor"] == name]
        assert all((t["direction"] == "read") == name.startswith("inputs") for t in parts)
        intervals = sorted(t["bytes"] for t in parts)
        assert intervals[0][0] == 0 and intervals[-1][1] == buf["bytes"]
        assert all(a[1] == b[0] for a, b in pairwise(intervals))
    trace["program"]["buffers"] = buffers
    assert trace["status"]["steps"] == len(program.words) and trace["status"]["reason"] == "ecall"
    return program.words, trace


def emit(path, words):
    path.write_bytes(struct.pack(f"<{len(words)}I", *words))
    return path


def model(folder, code, data, *, interlocked=False):
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"])
    assert sha256_file(runner) == PINS["issue_model_sha256"]
    folder.mkdir()
    source, dump, result = (folder / n for n in ("initial.bin", "dram.bin", "result.json"))
    source.write_bytes(data.initial)
    args = [runner, code, "--dram", f"{source}@{data.address}", "--dump-dram",
            f"{dump}@{data.address}:{len(data.initial)}", "--json", result,
            "-o", folder / "schedule.log", "--max-cycles", "50000000"]
    if interlocked:
        args.append("--interlocked")
    run = subprocess.run(args, capture_output=True, timeout=30, check=False)
    row = json.loads(result.read_bytes())
    assert row["numerics"] == "rtl"
    if not row["error"]:
        assert run.returncode == 0 and row["halt"] == "ecall"
    return row, dump.read_bytes()


def padded(words, report, isa):
    """Insert the exact conflict gaps in these straight-line controls only."""
    from merlin.contracts.isa.encoding import encode

    gaps = {r["pc"]: r["stalls"] for r in report["checks"] if r["bank"]["blocked_by"]}
    result = []
    for pc, word in enumerate(words):
        if pc in gaps:
            result.append(encode(isa["instructions"], "DELAY", {"cycles": gaps[pc] - 1}))
        result.append(word)
    return result


def overwrite(words):
    """Keep both waits and both transfers. Read the second loaded tile twice."""
    assert len(words) == 38 and words[2] == 0x313 and words[5] == words[11] == 0x200007F
    assert words[6] == 0x30007 and words[13] == 0x30087 and words[14] == 0x2101067
    return [*words[:6], words[2], *words[8:12], words[6], words[14], words[13], *words[14:]]
