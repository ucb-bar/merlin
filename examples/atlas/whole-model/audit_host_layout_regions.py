"""Audit generated host layout copies and candidate layout elimination.

Read the retained semantic request, application partition, and generated C.
Classification describes a candidate transformation, not a proven runtime
speedup or a valid replacement program.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DTYPE_BYTES = {"f32": 4, "f64": 8, "bf16": 2, "fp8_e4m3": 1, "i64": 8, "i32": 4, "i1": 1}
OPS = {"reshape", "gather", "transpose", "concat"}
FIELDS = (
    "region",
    "op",
    "input_ids",
    "input_shapes",
    "output_id",
    "output_shape",
    "dtype",
    "output_bytes",
    "nominal_read_write_bytes",
    "candidate",
    "consumer_ids",
    "consumer_ops",
    "generated_c",
)


def identity(rank: int) -> list[list[int]]:
    return [[int(row == col) for col in range(rank)] for row in range(rank)]


def gather_kind(node: dict, source: dict) -> str:
    mapping = node["index_maps"][0]
    output_shape = node["type"]["shape"]
    input_shape = source["type"]["shape"]
    if mapping["coefficients"] == identity(len(output_shape)):
        if input_shape == output_shape and not any(mapping["offsets"]):
            return "identity_view_candidate"
        return "affine_slice_view_candidate"
    if any(not any(row) for row in mapping["coefficients"]):
        return "broadcast_read_candidate"
    return "affine_indexing_requires_review"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    root = args.application.resolve()
    source = json.loads((root / "source-request.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    nodes = {node["id"]: node for node in source["nodes"]}
    users: dict[str, list[dict]] = defaultdict(list)
    for node in source["nodes"]:
        for input_id in node["inputs"]:
            users[input_id].append(node)
    regions = {region["outputs"][0]: region for region in manifest["regions"]}
    rows = []
    for number, region in enumerate(manifest["regions"]):
        if region["placement"] != "host":
            continue
        node = nodes[region["outputs"][0]]
        if node["op"] not in OPS:
            continue
        kind = node["op"]
        shape = node["type"]["shape"]
        dtype = node["type"]["dtype"]
        output_bytes = math.prod(shape) * DTYPE_BYTES[dtype]
        inputs = [nodes[key] for key in node["inputs"]]
        consumers = users[node["id"]]
        c_path = root / f"c-package/regions/region_{number:03d}/region_{number:03d}.c"
        c_text = c_path.read_text()
        if "__builtin_memcpy" not in c_text:
            raise ValueError(f"host region {number} has no retained copy implementation")
        if kind == "reshape":
            if (
                len(inputs) != 1
                or inputs[0]["type"]["dtype"] != dtype
                or math.prod(inputs[0]["type"]["shape"]) != math.prod(shape)
            ):
                raise ValueError(f"reshape region {number} is not a shape-only value")
            candidate = "metadata_view_with_alias_and_stride_proof"
        elif kind == "gather":
            if len(inputs) != 1 or len(node["index_maps"]) != 2 or node["attrs"]:
                raise ValueError(f"gather region {number} is not one static affine read")
            candidate = gather_kind(node, inputs[0])
        elif kind == "transpose":
            following = [regions.get(user["id"]) for user in consumers]
            cancels = (
                len(inputs) == len(consumers) == 1
                and inputs[0]["op"] == "input"
                and consumers[0]["op"] == "source_f32_matmul_unqualified"
                and consumers[0]["inputs"].index(node["id"]) == 1
                and following[0] is not None
                and following[0]["placement"] == "accelerator"
                and any(
                    item["source_role"] == "rhs" and item["target_axes_from_source"] == [1, 0]
                    for item in following[0]["description"]["precision_plan"]["inputs"]
                )
            )
            candidate = "compose_parameter_transpose_with_fp8_pack" if cancels else "propagate_runtime_layout_or_retile"
        else:
            candidate = "write_into_final_destination_or_device_buffer"
        rows.append(
            {
                "region": f"{number:03d}",
                "op": kind,
                "input_ids": json.dumps(node["inputs"]),
                "input_shapes": json.dumps([item["type"]["shape"] for item in inputs]),
                "output_id": node["id"],
                "output_shape": json.dumps(shape),
                "dtype": dtype,
                "output_bytes": output_bytes,
                "nominal_read_write_bytes": 2 * output_bytes,
                "candidate": candidate,
                "consumer_ids": json.dumps([item["id"] for item in consumers]),
                "consumer_ops": json.dumps([item["op"] for item in consumers]),
                "generated_c": str(c_path),
            }
        )
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "counts_by_op": dict(Counter(row["op"] for row in rows)),
                "counts_by_candidate": dict(Counter(row["candidate"] for row in rows)),
                "output_bytes_by_op": {
                    op: sum(row["output_bytes"] for row in rows if row["op"] == op) for op in sorted(OPS)
                },
                "nominal_read_write_bytes": sum(row["nominal_read_write_bytes"] for row in rows),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
