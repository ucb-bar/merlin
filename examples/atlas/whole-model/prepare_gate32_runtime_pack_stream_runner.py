#!/usr/bin/env python3
"""Prepare a reversible SoC runner for an exact, high-duty gate stream offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
FIXTURE_SHA = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
FIXTURE_RECEIPT_SHA = "f5429916ff747cc4f4d2214cef0e03a3d471671e8222e7f7a96ada516bd8cb24"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def words(raw: bytes) -> str:
    if len(raw) % 4:
        raise ValueError("word array must have a four-byte length")
    return " ".join(f"{value:08x}" for (value,) in struct.iter_unpack("<I", raw))


def checked_path(path: Path, root: Path) -> Path:
    path = path.resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"path outside managed task: {path}")
    return path


def prepare(args: argparse.Namespace) -> dict:
    fixture_path = checked_path(args.fixture, TASK)
    fixture_receipt_path = checked_path(args.fixture_receipt, TASK)
    source = checked_path(args.source, HERE)
    model_path = checked_path(args.model_receipt, HERE / "evidence")
    fixture = json.loads(fixture_receipt_path.read_text())
    if (
        sha(fixture_path.read_bytes()) != FIXTURE_SHA
        or sha(fixture_receipt_path.read_bytes()) != FIXTURE_RECEIPT_SHA
        or fixture.get("schema") != "smolvla.atlas_gate_panel.v1"
        or fixture.get("fixture_sha256") != FIXTURE_SHA
        or fixture.get("panel_mnk") != [32, 32, 32]
        or fixture.get("output_exponent") != -16
        or (fixture.get("activation_e8m0_code"), fixture.get("weight_e8m0_code")) != (122, 116)
        or fixture.get("target_domain") != "mxu0_capped"
        or not fixture["mxu0_fp8_domain"]["all_activation_codes_admitted"]
        or not fixture["mxu0_fp8_domain"]["all_weight_codes_admitted"]
    ):
        raise ValueError("source fixture, TorchAO scale, or MXU0 domain differs")
    with np.load(fixture_path, allow_pickle=False) as panel:
        source_bf16 = panel["source_activation_bf16_words"].copy()
        activation_fp8 = panel["activation_fp8"].copy()
        weight_fp8 = panel["weight_fp8"].copy()
        expected_bf16 = panel["expected_bf16_words"].copy()
    if (
        source_bf16.shape != (32, 32)
        or source_bf16.dtype != np.dtype("uint16")
        or any(value.shape != (32, 32) or value.dtype != np.dtype("uint8") for value in (activation_fp8, weight_fp8))
        or expected_bf16.shape != (32, 32)
        or expected_bf16.dtype != np.dtype("uint16")
        or any(
            sha(value.tobytes()) != fixture["arrays"][key]["sha256"]
            for key, value in (
                ("activation_fp8", activation_fp8),
                ("weight_fp8", weight_fp8),
                ("expected_bf16_words", expected_bf16),
            )
        )
    ):
        raise ValueError("fixture arrays differ from pinned shapes or hashes")
    physical_output = expected_bf16.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    outputs = physical_output * args.panels
    window_bytes = 3072 + len(outputs)
    if window_bytes + 8 > 1024 * 1024:
        raise ValueError("VMEM window plus guards exceeds 1 MiB")

    model_raw = model_path.read_bytes()
    model = json.loads(model_raw)
    entry = model["cases"][str(args.panels)]
    samples = entry["samples"]
    if (
        model.get("schema") != "merlin.gate32_runtime_pack_reuse_model.v1"
        or model.get("execution_tier") != "npu_model_only"
        or model.get("board_runs") != 0
        or model.get("fixture_sha256") != FIXTURE_SHA
        or model.get("source_bf16_sha256") != sha(source_bf16.astype("<u2").tobytes())
        or model.get("expected_fp8_sha256") != sha(activation_fp8.tobytes())
        or model.get("expected_bf16_sha256") != sha(expected_bf16.tobytes())
        or model.get("model_source", {}).get("revision") != MODEL_REVISION
        or model.get("requires_dram") is not False
        or model.get("vmem_guard_bytes") != 8
        or entry.get("source_sha256") != sha(source.read_bytes())
        or entry.get("vmem_window_bytes") != window_bytes
        or len(samples) != 2
        or samples[0] != samples[1]
    ):
        raise ValueError("model receipt does not bind the exact pinned candidate")
    sample = samples[0]
    cycles = sample["device_cycles"]
    busy = sample["unit_busy_cycles"]
    if (
        cycles <= 0
        or busy["MatrixExecutionUnitSystolic"] / cycles < 0.70
        or busy["VectorExecutionUnit"] / cycles < 0.70
        or sample.get("dma_bytes") != 0
        or busy["DmaExecutionUnit"] != 0
        or sample.get("cycle_csr_delta", 0) <= 0
        or sample.get("instruction_csr_delta", 0) <= 0
        or sample.get("all_outputs_sha256") != sha(outputs)
        or sample.get("packed_final_pair_sha256") != sha(activation_fp8.tobytes() * 2)
    ):
        raise ValueError("candidate has insufficient duty or failed exact model evidence")

    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", "/dev/null"],
        check=True,
    )
    emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in emitted)
    program = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    operations = Counter(row["operation"] for row in program["instructions"])
    if (
        len(image) > 65536
        or len(image) != entry["program_bytes"]
        or sha(image) != entry["program_sha256"]
        or program["selected_rtl_revision"] != RTL_REVISION
        or any(name.startswith("atlas.dma") for name in operations)
        or program["instructions"][-1]["operation"] != "atlas.trap"
        or any(
            operations[name] != count
            for name, count in (
                ("atlas.mxu_push", 1),
                ("atlas.mxu_matmul", args.panels),
                ("atlas.mxu_pop", args.panels),
                ("atlas.vpu_pack", args.panels),
                ("atlas.vpu_binary", args.panels),
                ("atlas.vstore", args.panels * 2),
            )
        )
    ):
        raise ValueError("emitted image, target, or required operation counts differ")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != RTL_REVISION:
        raise ValueError("selected RTL inventory changed")

    replacement = {
        "@@CASE_NAME@@": f"mxu0_runtime_pack_{args.panels}",
        "@@SOURCE_WORDS@@": words(source_bf16.astype("<u2").tobytes()),
        "@@WEIGHT_WORDS@@": words(weight_fp8.tobytes()),
        "@@EXPECTED_WORDS@@": words(outputs),
        "@@IMAGE_WORDS@@": " ".join(emitted),
        "@@SAVE_WORD_COUNT@@": str((window_bytes + 8) // 4),
        "@@OUTPUT_WORD_COUNT@@": str(len(outputs) // 4),
        "@@FIXTURE_SHA256@@": FIXTURE_SHA,
        "@@IMAGE_SHA256@@": sha(image),
        "@@MODEL_RECEIPT_SHA256@@": sha(model_raw),
        "@@MODEL_CYCLE_CSR@@": str(sample["cycle_csr_delta"]),
        "@@MODEL_INSTRET_CSR@@": str(sample["instruction_csr_delta"]),
    }
    runner = (HERE / "gate32_runtime_pack_stream_runner.openocd.tcl.in").read_text()
    for token, value in replacement.items():
        if runner.count(token) != 1:
            raise ValueError(f"template token count differs: {token}")
        runner = runner.replace(token, value)
    if "@@" in runner:
        raise ValueError("unresolved runner template token")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.openocd.tcl").write_text(runner)
    (args.out / "program.bin").write_bytes(image)
    prepared = {
        "schema": "merlin.gate32_runtime_pack_stream_board_preparation.v1",
        "case": f"mxu0_runtime_pack_{args.panels}",
        "fixture_sha256": FIXTURE_SHA,
        "fixture_receipt_sha256": FIXTURE_RECEIPT_SHA,
        "model_receipt_sha256": sha(model_raw),
        "source_sha256": sha(source.read_bytes()),
        "image_sha256": sha(image),
        "image_bytes": len(image),
        "vmem_window_bytes": window_bytes,
        "vmem_guard_bytes": 8,
        "vmem_save_words": (window_bytes + 8) // 4,
        "imem_save_words": len(emitted),
        "output_sha256": sha(outputs),
        "output_words": len(outputs) // 4,
        "model_cycle_csr_delta": sample["cycle_csr_delta"],
        "model_instret_csr_delta": sample["instruction_csr_delta"],
        "model_mxu0_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
        "model_vpu_busy_fraction": busy["VectorExecutionUnit"] / cycles,
        "requires_dram": False,
        "board_ready": True,
        "board_executed": False,
    }
    (args.out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, choices=(8, 16, 32), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() or not args.out.is_relative_to((TASK / ".tmp").resolve()):
        parser.error("output must be a fresh folder in this managed task's .tmp")
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
