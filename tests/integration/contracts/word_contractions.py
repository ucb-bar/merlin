"""Run the fixed, ordered FP8 reduction images bound to an archived contraction."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts.numerics.anchored import anchored_tile
from tests.integration.contracts.word_replay import PINS


def quantize(tensor):
    """Independent FP32 -> BF16 RNE -> scaled E4M3 RNE. Preserve the tensor scale."""
    bits = np.ascontiguousarray(tensor, dtype="<f4").view("<u4")
    rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
    exponent = ((rounded >> 7) & 255).astype(np.int32)
    assert exponent.max() < 255
    scale = int(exponent.max()) - 127 - 8
    significand = (rounded & 127) | 128
    mantissa = ((significand + 7 + ((significand >> 4) & 1)) >> 4).astype(np.int32)
    e = exponent - 127 - scale + (mantissa == 16)
    magnitude = np.minimum(126, ((e + 7) << 3) | (mantissa & 7))
    return np.where((exponent == 0) | (e < -6), 0, magnitude | ((rounded >> 8) & 128)).astype("u1"), scale


def _run(runner, code, address, initial, work):
    source, result, dump = (work / name for name in ("in.bin", "run.json", "out.bin"))
    source.write_bytes(initial)
    subprocess.run([runner, code, "--dram", f"{source}@{address}", "--dump-dram",
                    f"{dump}@{address}:{len(initial)}", "--json", result, "--interlocked",
                    "--max-cycles", "50000000"], check=True, capture_output=True, timeout=30, cwd=work)
    receipt = json.loads(result.read_bytes())
    assert not receipt["error"] and receipt["halt"] == "ecall" and receipt["numerics"] == "rtl"
    return dump.read_bytes(), receipt["cycles"]


def _tile(runner, images, a, b, m, n, work):
    k = 0
    prior = None
    check = m == n == 0
    oracle = None
    rows = []
    with TemporaryDirectory(dir=work) as scratch:
        for image in images:
            base = min(port["address"] for port in image.inputs)
            output, = image.outputs
            offset = output["address"] - base
            assert output["bytes"] == 2048 and output["layout"] == "bf16_column_halves"
            initial = bytearray([0x5A]) * (offset + 2048 + 64)
            count, seeded = divmod(len(image.inputs), 2)
            assert count > 0 and seeded == (prior is not None)
            args = []
            for _ in range(count):
                x = a[m:m+32, k:k+32].tobytes()
                y = b[n:n+32, k:k+32].tobytes()
                args.extend((x, y))
                k += 32
                if check:
                    oracle = anchored_tile(x, y, *((oracle,) if oracle else ()), m=32, n=32, k=32)
            if prior is not None:
                args.append(prior)
            for port, arg in zip(image.inputs, args, strict=True):
                start = port["address"] - base
                assert len(arg) == port["bytes"] and 0 <= start < start + len(arg) <= offset
                initial[start:start+len(arg)] = arg
            actual, cycles = _run(runner, image.binary, base, initial, Path(scratch))
            assert actual[:offset] == initial[:offset] and actual[offset+2048:] == initial[offset+2048:]
            prior = actual[offset:offset+2048]
            assert len(prior) == 2048
            tile = np.frombuffer(prior, "<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
            if check:
                assert tile.tobytes() == oracle
            rows.append({"m": m, "n": n, "end_k": k, "image": image.digest, "cycles": cycles,
                         "input": sha256_bytes(initial), "output": sha256_bytes(actual)})
    assert k == a.shape[1]
    return tile, rows


def contraction(images, call, operands, folder, workers):
    """Preserve all physical padding until output reconstruction. Carry the exact seed bytes."""
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == PINS["issue_model_sha256"]
    a, b = operands
    m, k, n = call["mkn"]
    assert a.shape == (m, k) and b.shape == (n, k) and a.dtype == b.dtype == np.uint8
    assert [sha256_bytes(v.tobytes()) for v in operands] == call["operand_sha256"]
    a = np.pad(a, ((0, -m % 32), (0, -k % 32)))
    b = np.pad(b, ((0, -n % 32), (0, -k % 32)))
    coords = [(i, j) for i in range(0, m, 32) for j in range(0, n, 32)]
    programs = [images[p["program_sha256"]] for p in call["programs"]]
    assert programs and all(p["launches"] == len(coords) for p in call["programs"])
    assert all(sha256_file(p.binary) == p.digest for p in programs)
    result = np.empty((len(a), len(b)), dtype="<u2")
    folder.mkdir()
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = pool.map(lambda ij: _tile(runner, programs, a, b, *ij, folder), coords)
        for (i, j), (tile, records) in zip(coords, chunks, strict=True):
            result[i:i+32, j:j+32] = tile
            rows.extend(records)
    assembled = result[:m, :n].copy()
    assert sha256_bytes(assembled.tobytes()) == call["output_sha256"]
    write_pretty_json(folder / "launches.json", {"output": call["output_sha256"], "launches": rows})
    (folder / "raw.bin").write_bytes(assembled.tobytes())
    return assembled
