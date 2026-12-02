#!/usr/bin/env python3
"""Prepare bounded reversible OpenOCD runners; this never opens JTAG."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
FIXTURE_SHA = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
FIXTURE_RECEIPT_SHA = "f5429916ff747cc4f4d2214cef0e03a3d471671e8222e7f7a96ada516bd8cb24"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
CASES = {
    "mxu0_8": {
        "source": "gate32_reuse_8_interleaved.mlir",
        "source_sha": "d61282b4e84e354520353e466ababeac291f92eab0a2414bd33dbfcf9581fca8",
        "model": "smolvla-gate32-reuse-sweep-model-v1.json",
        "model_sha": "bf0d5fe4c23c3f555f82b9f8a3fc9a93734f10056f260c59b5554560df1581d8",
        "image_sha": "37356122041741dd9c2c45b76261a716c85ba4269f8ba6dc7a9eede7e2eba3c9",
        "model_schema": "merlin.gate32_reuse_stream_model.v1",
        "units": (0,) * 8,
        "model_case": "8-interleaved",
    },
    "mxu1_8": {
        "source": "gate32_reuse_mxu1_8_interleaved.mlir",
        "source_sha": "aed9fa360125eb814f1eb5dca5f8ad3c73a8c3db610606bce0f07ebb37676ee2",
        "model": "smolvla-gate32-reuse-mxu1-sweep-model-v1.json",
        "model_sha": "70fdeb8d9b27db4f6b1f8a60973d80df653231d35111479bc10a4b122c3cbaea",
        "image_sha": "6e1acd2f7f9b743bff25cf4bb5d923c546a7d782a896c7e711f5823c1efe5c42",
        "model_schema": "merlin.gate32_reuse_mxu1_stream_model.v1",
        "units": (1,) * 8,
        "model_case": "8-interleaved",
    },
    "mixed_pair": {
        "source": "gate32_mixed_mxu0_mxu1_vmem.mlir",
        "source_sha": "5266db07a538fb5472d18219103de64bb65dd4bbc372eb36686742c7c2891bc6",
        "model": "smolvla-gate32-mixed-mxu0-mxu1-model-v1.json",
        "model_sha": "ca0162dd0bb1d494437a7075935883e9e725e54c37708b87305798210dc54767",
        "image_sha": "fed4444a213d56f8e632e9453b6d5940b34922299520c0fb974f7515c534e8a3",
        "model_schema": "merlin.gate32_mixed_mxu0_mxu1_vmem_model.v1",
        "units": (0, 1),
        "model_case": None,
    },
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def words(raw: bytes) -> list[str]:
    if len(raw) % 4:
        raise ValueError("board word array must be a multiple of four bytes")
    return [f"{word:08x}" for (word,) in struct.iter_unpack("<I", raw)]


def physical_bf16(logical: np.ndarray) -> bytes:
    return logical.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def checked_panel(fixture_path: Path, receipt_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    receipt = json.loads(receipt_path.read_text())
    if (
        sha(fixture_path.read_bytes()) != FIXTURE_SHA
        or sha(receipt_path.read_bytes()) != FIXTURE_RECEIPT_SHA
        or receipt["schema"] != "smolvla.atlas_gate_panel.v1"
        or receipt["fixture_sha256"] != FIXTURE_SHA
        or receipt["panel_mnk"] != [32, 32, 32]
        or receipt["output_exponent"] != -16
        or (receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]) != (122, 116)
        or receipt.get("target_domain") != "mxu0_capped"
    ):
        raise ValueError("fixture/receipt is not the pinned pretrained 122/116 gate tile")
    domain = receipt["mxu0_fp8_domain"]
    if not domain["all_activation_codes_admitted"] or not domain["all_weight_codes_admitted"]:
        raise ValueError("fixture contains MXU0-unadmitted E4M3 codes")
    with np.load(fixture_path, allow_pickle=False) as panel:
        arrays = {key: panel[key].copy() for key in ("activation_fp8", "weight_fp8", "expected_bf16_words")}
    for key, dtype in (
        ("activation_fp8", np.dtype("uint8")),
        ("weight_fp8", np.dtype("uint8")),
        ("expected_bf16_words", np.dtype("uint16")),
    ):
        array = arrays[key]
        if array.shape != (32, 32) or array.dtype != dtype or sha(array.tobytes()) != receipt["arrays"][key]["sha256"]:
            raise ValueError(f"fixture array differs: {key}")
    return receipt, arrays


def build(args: argparse.Namespace) -> dict:
    chosen = CASES[args.case]
    fixture, arrays = checked_panel(args.fixture, args.fixture_receipt)
    from atlas_mlir_native.reference import mxu1_cap448_lane

    activation, weight = arrays["activation_fp8"], arrays["weight_fp8"]
    mxu0 = arrays["expected_bf16_words"]
    dot1 = np.array(
        [
            mxu1_cap448_lane(tuple(map(int, activation[row])), tuple(map(int, weight[col])))
            for row in range(32)
            for col in range(32)
        ],
        dtype="<u2",
    ).reshape(32, 32)
    exponents = (dot1 >> 7) & 255
    if not np.all((exponents >= 17) & (exponents <= 254)):
        raise ValueError("MXU1 dot outside exact BF16 exponent-restoration domain")
    mxu1 = (dot1.astype(np.int32) - 0x800).astype("<u2")
    output_raw = b"".join(physical_bf16(mxu0 if unit == 0 else mxu1) for unit in chosen["units"])
    output_words = len(output_raw) // 4
    window_bytes = 2048 + len(output_raw)
    save_words = (window_bytes + 8) // 4
    if window_bytes + 8 > 1024 * 1024:
        raise ValueError("candidate exceeds conservative 1 MiB VMEM cap")

    model_path = HERE / "evidence" / chosen["model"]
    model = json.loads(model_path.read_text())
    if (
        sha(model_path.read_bytes()) != chosen["model_sha"]
        or model["schema"] != chosen["model_schema"]
        or model["fixture_sha256"] != fixture["fixture_sha256"]
        or model["model_source"]["revision"] != MODEL_REVISION
        or model["execution_tier"] != "npu_model_only"
        or model["requires_dram"] is not False
        or model["vmem_guard_bytes"] != 8
    ):
        raise ValueError("model receipt does not bind pinned fixture and target")
    entry = model["cases"][chosen["model_case"]] if chosen["model_case"] else model
    if (
        entry["source_sha256"] != chosen["source_sha"]
        or entry["program_sha256"] != chosen["image_sha"]
        or (chosen["model_case"] and entry["vmem_window_bytes"] != window_bytes)
    ):
        raise ValueError("selected model case does not bind source/image/VMEM")
    samples = entry["samples"]
    if len(samples) != 2 or samples[0] != samples[1]:
        raise ValueError("two identical model samples are required")
    sample = samples[0]
    if (
        sample["dma_bytes"] != 0
        or sample["unit_busy_cycles"]["DmaExecutionUnit"] != 0
        or sample["cycle_csr_delta"] <= 0
        or sample["instruction_csr_delta"] <= 0
    ):
        raise ValueError("model sample has DMA or invalid counters")
    if chosen["model_case"]:
        if sample["all_outputs_sha256"] != sha(output_raw):
            raise ValueError("model output differs from independent panel oracle")
    elif (
        sample["mxu0_output_sha256"] != sha(output_raw[:2048])
        or sample["mxu1_output_sha256"] != sha(output_raw[2048:])
        or sample["mxu0_mxu1_concurrent_busy_cycles"] <= 0
        or model["vmem_window_bytes"] != window_bytes
    ):
        raise ValueError("mixed model output/overlap differs from independent oracles")

    source = HERE / chosen["source"]
    if sha(source.read_bytes()) != chosen["source_sha"]:
        raise ValueError("pinned source changed")
    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", "/dev/null"],
        check=True,
    )
    image_words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in image_words)
    program = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if (
        sha(image) != chosen["image_sha"]
        or len(image) != entry["program_bytes"]
        or len(image) > 65536
        or program["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
        or any(row["operation"] == "atlas.dma" for row in program["instructions"])
        or program["instructions"][-1]["operation"] != "atlas.trap"
    ):
        raise ValueError("emitted image changed target or exceeds no-DMA limits")

    prepared = {
        "schema": "merlin.gate32_reversible_board_preparation.v1",
        "case": args.case,
        "fixture_sha256": FIXTURE_SHA,
        "fixture_receipt_sha256": FIXTURE_RECEIPT_SHA,
        "model_receipt_sha256": chosen["model_sha"],
        "source_sha256": chosen["source_sha"],
        "image_sha256": chosen["image_sha"],
        "image_bytes": len(image),
        "output_sha256": sha(output_raw),
        "output_words": output_words,
        "vmem_window_bytes": window_bytes,
        "vmem_guard_bytes": 8,
        "vmem_save_words": save_words,
        "imem_save_words": len(image_words),
        "selected_rtl_revision": program["selected_rtl_revision"],
        "model_cycle_csr_delta": sample["cycle_csr_delta"],
        "model_instret_csr_delta": sample["instruction_csr_delta"],
        "requires_dram": False,
        "board_ready": True,
        "board_executed": False,
    }
    template = (HERE / "gate32_reversible_runner.openocd.tcl.in").read_text()
    replacements = {
        "@@CASE_NAME@@": args.case,
        "@@ACTIVATION_WORDS@@": " ".join(words(activation.tobytes())),
        "@@WEIGHT_WORDS@@": " ".join(words(weight.tobytes())),
        "@@EXPECTED_WORDS@@": " ".join(words(output_raw)),
        "@@IMAGE_WORDS@@": " ".join(image_words),
        "@@SAVE_WORD_COUNT@@": str(save_words),
        "@@OUTPUT_WORD_COUNT@@": str(output_words),
        "@@FIXTURE_SHA256@@": FIXTURE_SHA,
        "@@IMAGE_SHA256@@": chosen["image_sha"],
        "@@MODEL_RECEIPT_SHA256@@": chosen["model_sha"],
        "@@MODEL_CYCLE_CSR@@": str(sample["cycle_csr_delta"]),
        "@@MODEL_INSTRET_CSR@@": str(sample["instruction_csr_delta"]),
    }
    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"template token count differs: {token}")
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("unresolved template token")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    (args.out / "program.bin").write_bytes(image)
    (args.out / "run.openocd.tcl").write_text(template)
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(TASK_TMP.resolve()) or args.out.exists():
        parser.error("output must be a fresh directory in this managed task's .tmp")
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
