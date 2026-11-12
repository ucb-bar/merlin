#!/usr/bin/env python3
"""Compile the pretrained SmolVLA expert gate projection's complete shape.

This is shape-only diagnostic compilation. It does not stage checkpoint bytes,
execute the program, or establish a VMEM-only board path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from sweep_shapes import _compile_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-cases", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.first_cases.read_bytes()
    first = json.loads(raw)
    if first.get("schema") != "smolvla.atlas_first_cases.v1":
        raise ValueError("expected pinned SmolVLA first-case inventory")
    selected = [row for row in first["first_cases"] if row["id"] == "expert_gate_projection"]
    if len(selected) != 1 or selected[0]["quantization_boundary"]["ready_for_atlas_compile"] is not False:
        raise ValueError("gate projection inventory or qualification state changed")
    source = selected[0]["source"]
    shape = source["mnk"]
    if (
        source["op"] != "Linear"
        or source["input_shape"] != [1, shape[0], shape[2]]
        or source["output_shape"] != [1, shape[0], shape[1]]
        or not all(type(value) is int and value > 0 for value in shape)
    ):
        raise ValueError("gate projection source geometry differs")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    os.environ["ATLAS_OOT_BIN_DIR"] = str(args.atlas_bin.resolve(strict=True))
    case = {
        "shape": shape,
        "origin": "pretrained_smolvla_expert_gate_projection_shape",
        "calls": 1,
        "weighted_flops": 2 * shape[0] * shape[1] * shape[2],
        "source_roles": [source["stage"] + ":" + source["module"]],
    }
    result = _compile_case(
        case,
        0,
        snapshot=open_native_snapshot(args.snapshot),
        atlas_source=args.atlas_source,
        out=root,
    )
    receipt = {
        "schema": "merlin.smolvla_gate_shape_compile.v1",
        "first_cases_sha256": hashlib.sha256(raw).hexdigest(),
        "first_case": "expert_gate_projection",
        "scope": "shape-only diagnostic; no pretrained quantized execution or board admission",
        "case": result,
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "launch_count": result.get("launch_count")}))


if __name__ == "__main__":
    main()
