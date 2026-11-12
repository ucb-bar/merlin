#!/usr/bin/env python3
"""Assemble eight independently measured π₀.₅ score GEMMs in source head order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_real_matrix_receipt import unpack_output


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--application-source-request", type=Path, required=True)
    parser.add_argument("--scale-constant", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.scores.exists() or args.scale_constant.exists():
        parser.error("fresh output paths required")
    top_raw = (args.operands.parent / (args.operands.name + ".json")).read_bytes()
    top = json.loads(top_raw)
    if top["schema"] != "merlin.atlas_pi05_attention_score_operands.v1" or len(top["heads"]) != 8:
        raise ValueError("score operand receipt differs")
    arrays = []
    head_records = []
    for head in range(8):
        entry = top["heads"][head]
        manifest_raw = (args.operands / f"head-{head:02d}/manifest.json").read_bytes()
        manifest = json.loads(manifest_raw)
        profile_raw = (args.profiles / f"pi05-attention-score-head{head:02d}-profile-v1.json").read_bytes()
        profile = json.loads(profile_raw)
        output = (args.profiles / f"pi05-attention-score-head{head:02d}-output-v1/sample-00.bin").read_bytes()
        repeated = (args.profiles / f"pi05-attention-score-head{head:02d}-output-v1/sample-01.bin").read_bytes()
        if (
            entry["head"] != head
            or digest(manifest_raw) != entry["manifest_sha256"]
            or manifest["head_index"] != head
            or manifest["program_sha256"] != top["program_sha256"]
            or profile["program_sha256"] != top["program_sha256"]
            or profile["real_operand_manifest_sha256"] != digest(manifest_raw)
            or len(profile["samples"]) != 2
            or digest(output) != profile["samples"][0]["output_sha256"]
            or output != repeated
            or digest(repeated) != profile["samples"][1]["output_sha256"]
        ):
            raise ValueError(f"head {head} model output provenance differs")
        arrays.append(unpack_output(output, 50, 1018))
        head_records.append(
            {
                "head": head,
                "profile_sha256": digest(profile_raw),
                "operand_manifest_sha256": digest(manifest_raw),
                "physical_output_sha256": digest(output),
            }
        )
    scores = np.ascontiguousarray(np.stack(arrays).reshape(1, 8, 50, 1018), dtype="<f4")
    raw = scores.tobytes()
    application_raw = args.application_source_request.read_bytes()
    application = json.loads(application_raw)
    scale = next(item for item in application["constants"] if item["node_id"] == "op180r0")
    scale_raw = bytes.fromhex(scale["data_hex"])
    if (
        scale["encoding"] != "f32-le-raw"
        or len(scale_raw) != len(raw)
        or not np.all(np.frombuffer(scale_raw, dtype="<u4") == 0x3D800000)
    ):
        raise ValueError("source score scale is not full-shape f32 1/16")
    args.scores.write_bytes(raw)
    args.scale_constant.write_bytes(scale_raw)
    receipt = {
        "schema": "merlin.pi05_measured_attention_scores.v1",
        "scope": "eight_separately_measured_qk_score_gemms_assembled_in_source_head_order",
        "shape": [1, 8, 50, 1018],
        "dtype": "float32_exact_widening_of_bf16_device_outputs",
        "score_bytes": len(raw),
        "score_sha256": digest(raw),
        "scale_constant_sha256": digest(scale_raw),
        "application_source_request_sha256": digest(application_raw),
        "operand_receipt_sha256": digest(top_raw),
        "heads": head_records,
        "source_layer_executed_on_device": False,
        "composed_attention_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"heads": 8, "score_sha256": digest(raw)}))


if __name__ == "__main__":
    main()
