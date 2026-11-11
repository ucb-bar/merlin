#!/usr/bin/env python3
"""Compile the three separate shapes in pretrained SmolVLA expert attention.

This checks only shape admission. It does not compose QK, softmax, and PV or
qualify quantization, device-resident intermediates, numerical error, or time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from sweep_attention_conv import _compile_row
from sweep_shapes import _compile_case


def _shape(spelling: str) -> tuple[int, ...]:
    if not spelling.startswith("tensor<") or not spelling.endswith("xf32>"):
        raise ValueError(f"unexpected source tensor type: {spelling}")
    return tuple(int(part) for part in spelling[7:-5].split("x"))


def attention_cases(first_cases: dict) -> tuple[list[dict], dict]:
    if first_cases.get("schema") != "smolvla.atlas_first_cases.v1":
        raise ValueError("expected pinned SmolVLA first-case inventory")
    selected = [row for row in first_cases["first_cases"] if row["id"] == "expert_attention"]
    if len(selected) != 1 or selected[0]["quantization_boundary"]["ready_for_atlas_compile"] is not False:
        raise ValueError("expert attention inventory or qualification state changed")
    case = selected[0]
    qk, pv = case["qk"], case["pv"]
    q_lhs, q_rhs, q_out = (_shape(qk[name]) for name in ("lhs", "rhs", "result"))
    p_lhs, p_rhs, p_out = (_shape(pv[name]) for name in ("lhs", "rhs", "result"))
    heads, query, depth = q_lhs
    if (
        q_rhs != (heads, depth, q_out[2])
        or q_out[:2] != (heads, query)
        or p_lhs != q_out
        or p_rhs != (heads, q_out[2], depth)
        or p_out != (heads, query, depth)
        or type(qk["calls"]) is not int
        or qk["calls"] < 1
        or pv["calls"] != qk["calls"]
    ):
        raise ValueError("pretrained QK/PV head geometry differs")
    calls = heads * qk["calls"]
    matrix = []
    for name, shape in (("qk", (query, q_out[2], depth)), ("pv", (query, depth, q_out[2]))):
        matrix.append(
            {
                "name": name,
                "shape": list(shape),
                "origin": "pretrained_smolvla_expert_attention_per_head_body",
                "calls": calls,
                "weighted_flops": 2 * shape[0] * shape[1] * shape[2] * calls,
                "source_roles": [f"expert_attention:{name}"],
            }
        )
    row = {"columns": q_out[2], "calls": calls * query, "source_roles": ["expert_attention:softmax"]}
    return matrix, row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-cases", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.first_cases.read_bytes()
    matrix, row = attention_cases(json.loads(raw))
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    os.environ["ATLAS_OOT_BIN_DIR"] = str(args.atlas_bin.resolve(strict=True))
    snapshot = open_native_snapshot(args.snapshot)
    results = []
    for index, case in enumerate(matrix):
        results.append(
            {
                "name": case["name"],
                **_compile_case(case, index, snapshot=snapshot, atlas_source=args.atlas_source, out=root),
            }
        )
    results.append(
        {"name": "softmax", **_compile_row(row, 0, snapshot=snapshot, atlas_source=args.atlas_source, out=root)}
    )
    receipt = {
        "schema": "merlin.smolvla_expert_attention_shape_compile.v1",
        "first_cases_sha256": hashlib.sha256(raw).hexdigest(),
        "first_case": "expert_attention",
        "scope": "per-head QK/PV and one unmasked bounded BF16 softmax row compiled separately; no quantized source equivalence, connected attention execution, or board admission",
        "cases": results,
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({item["name"]: item["status"] for item in results}))


if __name__ == "__main__":
    main()
