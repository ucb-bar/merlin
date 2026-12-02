"""Correct a descriptive projection label in a completed Atlas model receipt.

The model run, program, operands, samples, cycles, and output hashes are
preserved byte-for-byte as JSON values. The original receipt SHA is retained.
This handles receipts produced before the profiler used the selected
projection's name in `operand_kind`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PROJECTION_SHAPES = {
    "k": [50, 256, 1024],
    "v": [50, 256, 1024],
    "o": [50, 1024, 2048],
    "gate": [50, 4096, 1024],
    "up": [50, 4096, 1024],
    "down": [50, 1024, 4096],
}
OLD_LABEL = "public_pi05_checkpoint_q_weight_and_seeded_source_activation_e4m3; not representative calibration"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", choices=tuple(PROJECTION_SHAPES), required=True)
    parser.add_argument("--raw-receipt", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    raw_bytes = args.raw_receipt.read_bytes()
    original = json.loads(raw_bytes)
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    compiled = json.loads((args.compiled / "manifest.json").read_text())
    projection = args.projection
    if (
        original["schema"] != "atlas.real_checkpoint_projection_profile.v1"
        or original["operand_kind"] != OLD_LABEL
        or original["scope"] != "one_real_checkpoint_projection_complete_shape"
        or original["source_shape"] != PROJECTION_SHAPES[projection]
        or original["real_operand_manifest_sha256"] != digest(manifest_bytes)
        or manifest["scope"]
        != f"pi05_expert_layer_0_{projection}_projection_real_checkpoint_weight_seeded_source_activation"
        or manifest["matrix_shape"] != PROJECTION_SHAPES[projection]
        or original["program_sha256"] != compiled["binary_sha256"]
        or original["program_sha256"] != digest((args.compiled / "program.bin").read_bytes())
        or original["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or original["memory_contract"]["numerics"] != "rtl"
        or original["memory_contract"]["backend"] != "CurveMemoryBackend"
    ):
        raise ValueError("raw receipt is not the expected mislabeled projection")
    corrected = dict(original)
    corrected["operand_kind"] = (
        f"public_pi05_checkpoint_{projection}_weight_and_seeded_source_activation_e4m3; not representative calibration"
    )
    corrected["descriptive_label_correction"] = {
        "raw_receipt_sha256": digest(raw_bytes),
        "field": "operand_kind",
        "old": OLD_LABEL,
        "new": corrected["operand_kind"],
        "measurement_fields_changed": False,
    }
    if any(original[key] != corrected[key] for key in original if key != "operand_kind"):
        raise ValueError("normalization changed a measurement field")
    args.out.write_text(json.dumps(corrected, indent=2, sort_keys=False) + "\n")
    print(json.dumps({"projection": projection, "raw_receipt_sha256": digest(raw_bytes)}))


if __name__ == "__main__":
    main()
