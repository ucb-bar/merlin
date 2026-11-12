#!/usr/bin/env python3
"""Audit a complete projection receipt against compiled files and scalar FP8 witnesses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MODEL_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def physical_output(m: int, n: int, variant: int) -> bytes:
    """Scalar E4M3 witness dots encoded as BF16 in Atlas pair-half tiles."""
    n_tiles = (n + 31) // 32
    result = bytearray(((m + 31) // 32) * n_tiles * 2048)
    for row in range(m):
        for col in range(n):
            value = 2 * (1 + variant) * (-1 if col % 2 else 1)
            bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
            tile = (row // 32) * n_tiles + col // 32
            lane = ((col % 32) // 16) * 512 + (row % 32) * 16 + col % 16
            struct.pack_into("<H", result, tile * 2048 + lane * 2, bits)
    return bytes(result)


def first_panel_operand(rows: int, k: int, *, activation: bool) -> bytes:
    """Pack the first panel without importing the runtime's materializer."""
    tiles_k = (k + 31) // 32
    short_head = k % 32
    result = bytearray(((rows + 31) // 32) * tiles_k * 1024)
    offset = 0
    for tile_row in range(0, rows, 32):
        for tile_index in range(tiles_k):
            count = short_head if short_head and tile_index == 0 else 32
            if tile_index == 0:
                start = 0
            elif short_head:
                start = short_head + (tile_index - 1) * 32
            else:
                start = tile_index * 32
            head_pad = 32 - count
            for row in range(tile_row, tile_row + 32):
                for inner in range(32):
                    logical = start + inner - head_pad
                    if row < rows and inner >= head_pad and logical in (0, k - 1):
                        result[offset] = 0x38 if activation or row % 2 == 0 else 0xB8
                    offset += 1
    return bytes(result)


def check_fixture(
    fixture: Path, binary: bytes, execution: dict, m: int, n: int, k: int, body_m: int, body_n: int, receipt: dict
) -> None:
    properties = dict(
        line.split("=", 1) for line in (fixture / "manifest.properties").read_text().splitlines() if "=" in line
    )
    expect(properties.get("schema") == "atlas.rtl_tile_fixture.v3", "fixture schema differs")
    expect((fixture / "program.bin").read_bytes() == binary, "fixture binary differs from measured program")
    expect(properties["program_sha256"] == digest(binary), "fixture binary hash differs")
    expect(receipt["rtl_fixture"]["program_sha256"] == digest(binary), "receipt fixture hash differs")
    expect(int(properties["output.address"], 0) == execution["output_addresses"][0], "fixture output address differs")
    expected = physical_output(body_m, min(body_n, n), 0)
    expect((fixture / "expected.bin").read_bytes() == expected, "fixture output differs from scalar reference")
    expect(int(properties["output_count"]) * 2048 == len(expected), "fixture output tile count differs")
    lhs = first_panel_operand(body_m, k, activation=True)
    rhs = first_panel_operand(body_n, k, activation=False)
    expect(
        len(lhs) == execution["input_buffer_bytes"][0] and len(rhs) == execution["input_buffer_bytes"][1],
        "fixture input size differs",
    )
    widths = [(len(lhs) + 2047) // 2048, (len(rhs) + 2047) // 2048]
    expect(int(properties["input_count"]) == sum(widths) <= 128, "fixture input count differs")
    base_address = min(*execution["input_addresses"], execution["output_addresses"][0]) - 64
    window_end = (
        max(
            execution["output_addresses"][0] + execution["output_bytes"],
            *(
                address + size
                for address, size in zip(execution["input_addresses"], execution["input_buffer_bytes"], strict=True)
            ),
        )
        + 64
    )
    initial = bytearray((index * 13 + 71) % 256 for index in range(window_end - base_address))
    for address, payload in zip(execution["input_addresses"], (lhs, rhs), strict=True):
        initial[address - base_address : address - base_address + len(payload)] = payload
    staged_hashes = []
    for index, (address, payload) in enumerate(zip(execution["input_addresses"], (lhs, rhs), strict=True)):
        base = sum(widths[:index])
        padded_size = widths[index] * 2048
        next_boundary = min(
            other for other in (*execution["input_addresses"], execution["output_addresses"][0]) if other > address
        )
        expect(address + padded_size <= next_boundary, "fixture padding overlaps a declared buffer")
        staged = bytes(initial[address - base_address : address - base_address + padded_size])
        staged_hashes.append(digest(staged))
        for chunk in range(widths[index]):
            number = base + chunk
            expect(
                int(properties[f"input.{number}.address"], 0) == address + chunk * 2048, "fixture input address differs"
            )
            expect(
                (fixture / f"input-{number}.bin").read_bytes() == staged[chunk * 2048 : (chunk + 1) * 2048],
                "fixture input bytes differ from scalar witness",
            )
    expect(receipt["rtl_fixture"]["input_sha256"] == [digest(lhs), digest(rhs)], "receipt fixture input hashes differ")
    if "staged_input_sha256" in receipt["rtl_fixture"]:
        expect(
            receipt["rtl_fixture"]["staged_input_sha256"] == staged_hashes,
            "receipt padded fixture input hashes differ",
        )
        expect(
            receipt["rtl_fixture"]["input_padding"] == "original_guard_bytes_to_2048_boundary",
            "fixture padding policy differs",
        )


def check_receipt(receipt_path: Path, compiled: Path, fixture: Path) -> dict:
    receipt = json.loads(receipt_path.read_text())
    execution_bytes = (compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_bytes)
    source = json.loads((compiled / "source-request.json").read_text())
    binary = (compiled / "program.bin").read_bytes()
    manifest = json.loads((compiled / "manifest.json").read_text())
    m, k = source["nodes"][0]["type"]["shape"]
    n, other_k = source["nodes"][1]["type"]["shape"]
    expect(other_k == k and source["nodes"][2]["type"]["shape"] == [m, n], "source GEMM shape differs")
    expect(
        receipt["schema"] == "atlas.complete_projection_profile.v1" and receipt["scope"] == "complete_source_shape",
        "receipt scope differs",
    )
    expect(
        receipt["source_shape"] == [m, n, k] and receipt["operand_shapes"] == [[m, k], [n, k]],
        "source or operand shape differs",
    )
    expect(receipt["operand_scales"] == [1.0, 1.0], "synthetic scale contract differs")
    expect(
        receipt["persistent_core"] is True and receipt["launch_order"] == ["m", "n"],
        "persistent core or launch order differs",
    )
    expect(receipt["program_sha256"] == manifest["binary_sha256"] == digest(binary), "program hash differs")
    expect(receipt["execution_plan_sha256"] == digest(execution_bytes), "execution plan hash differs")
    expect(receipt["model_revision"] == MODEL_REVISION, "model revision differs")
    memory = receipt["memory_contract"]
    expect(
        memory["backend"] == "CurveMemoryBackend"
        and memory["numerics"] == "rtl"
        and memory["curve_sha256"] == CURVE_SHA256,
        "memory or numerics contract differs",
    )
    expect(memory["dma_beat_bytes"] == 32 and memory["dma_max_transfer_bytes"] == 4096, "DMA geometry differs")
    body_m, body_n, body_k = receipt["body_shape"]
    expect(body_k == k and execution["shape"] == [body_m, body_n], "compiled body differs")
    counts = execution["streaming"]["launch_counts"]
    expect(receipt["launch_counts"] == counts and len(counts) == 2, "launch counts differ")
    expect(
        len(receipt["samples"]) >= 2 and receipt["correctness"].startswith("all panels"),
        "complete checked repetitions are missing",
    )
    expect(receipt["cold_setup_seconds"] >= 0, "cold setup time is missing")
    check_fixture(fixture, binary, execution, m, n, k, body_m, body_n, receipt)
    expected_order = [(mi, ni) for mi in range(counts[0]) for ni in range(counts[1])]
    cycles = []
    for sample in receipt["samples"]:
        variant = sample["variant"]
        expect(variant in (0, 1), "unsupported witness variant")
        launches = sample["launches"]
        expect(
            [(row["m_panel"], row["n_panel"]) for row in launches] == expected_order,
            "source panel launch order differs",
        )
        for row in launches:
            mi, ni = row["m_panel"], row["n_panel"]
            expect(
                row["valid_shape"] == [min(body_m, m - mi * body_m), min(body_n, n - ni * body_n), k],
                "panel valid shape differs",
            )
            expect(0 < row["resource_bound_cycles"] <= row["device_cycles"], "invalid panel bound")
        expect(
            sum(row["device_cycles"] for row in launches) == sample["device_cycles"], "complete-shape cycle sum differs"
        )
        for kind in ("load", "store"):
            expect(
                sum(row[f"dma_{kind}_bytes"] for row in launches) == sample[f"dma_{kind}_bytes"],
                f"DMA {kind} accounting differs",
            )
        expect(
            sum(row["resource_bound_cycles"] for row in launches) == sample["resource_bound_cycles"],
            "resource-bound sum differs",
        )
        by_operand = sample["dma_bytes_by_operand"]
        expect(
            by_operand["activation_load"] + by_operand["weight_load"] == sample["dma_load_bytes"]
            and by_operand["output_store"] == sample["dma_store_bytes"],
            "operand DMA accounting differs",
        )
        expect(
            sample["output_sha256"] == digest(physical_output(m, n, variant)),
            "full output hash differs from independent reference",
        )
        useful_flops = 2 * m * n * k
        expect(sample["useful_flops"] == useful_flops, "useful work differs")
        expect(
            math.isclose(sample["useful_flops_per_cycle"], useful_flops / sample["device_cycles"]),
            "FLOPs/cycle differs",
        )
        expect(
            sample["mxu0_peak_flops_per_cycle"] == 2048
            and math.isclose(sample["mxu0_peak_fraction"], useful_flops / sample["device_cycles"] / 2048),
            "MXU peak fraction differs",
        )
        expect(
            math.isclose(
                sample["dma_bytes_per_cycle"],
                (sample["dma_load_bytes"] + sample["dma_store_bytes"]) / sample["device_cycles"],
            ),
            "DMA throughput differs",
        )
        expect(
            math.isclose(
                sample["resource_bound_utilization"], sample["resource_bound_cycles"] / sample["device_cycles"]
            ),
            "resource utilization differs",
        )
        expect(sample["profile_wall_seconds_including_staging_and_checks"] > 0, "per-sample wall time is missing")
        cycles.append(sample["device_cycles"])
    spread = (max(cycles) - min(cycles)) / min(cycles)
    repeatability = receipt["repeatability"]
    expect(
        repeatability["passed"] is True and math.isclose(repeatability["relative_spread"], spread) and spread <= 1e-5,
        "complete-shape samples are not repeatable",
    )
    return {
        "source_shape": [m, n, k],
        "samples": cycles,
        "relative_spread": spread,
        "program_sha256": digest(binary),
        "fixture": str(fixture),
        "status": "verified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_receipt(args.receipt, args.compiled, args.fixture), indent=2))


if __name__ == "__main__":
    main()
