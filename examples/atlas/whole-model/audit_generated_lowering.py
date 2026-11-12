"""Summarize one generated application directly from its retained compiler files.

The CSV preserves a row per scheduled region so a diagram can be checked
against the source request, virtual IR, machine program, and native binary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

FIELDS = (
    "region_index",
    "placement",
    "region_kind",
    "source_op",
    "source_shape",
    "source_output",
    "semantic_op",
    "selected_compute_unit",
    "virtual_ops",
    "machine_ops",
    "program_words",
    "program_sha256",
    "elf_included",
    "source_request",
    "virtual_mlir",
    "machine_mlir",
    "binary",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    by_id = {node["id"]: node for node in source["nodes"]}
    result = []
    for i, region in enumerate(manifest["regions"]):
        description = region["description"]
        source_id = region["outputs"][0]
        source_node = by_id.get(source_id)
        if source_node is None:
            raise ValueError(f"region {i} has no exact source output node: {source_id}")
        row = dict.fromkeys(FIELDS, "")
        row.update(
            region_index=f"{i:03d}",
            placement=region["placement"],
            region_kind=description.get("kind", "host"),
            source_op=source_node["op"],
            source_shape=json.dumps(source_node["type"].get("shape", [])),
            source_output=source_id,
            elf_included=str(description.get("native_export", {}).get("elf_included", False)).lower(),
        )
        if region["placement"] == "accelerator":
            if len(region["native_programs"]) != 1:
                raise ValueError(f"region {i} has an unexpected program count")
            program = root / region["native_programs"][0]
            request = json.loads((program / "source-request.json").read_text())
            virtual = (program / "atlas-virtual.mlir").read_text()
            machine = json.loads((program / "physical-program.json").read_text())
            machine_mlir = program / "atlas-machine.mlir"
            binary = program / "program.bin"
            virtual_ops = sorted(set(re.findall(r'"(atlas\.virtual_[a-z0-9_]+)"', virtual)))
            machine_ops = sorted({item["operation"] for item in machine["instructions"]})
            compute = []
            if any(op.startswith("atlas.virtual_mxu_") for op in virtual_ops):
                units = set(re.findall(r"unit\s*=\s*([01])", virtual))
                if len(units) != 1:
                    raise ValueError(f"region {i} has ambiguous MXU selection: {units}")
                compute.append("MXU" + next(iter(units)))
            if any(op.startswith("atlas.virtual_vpu_") for op in virtual_ops):
                compute.append("VPU")
            if any(op.startswith("atlas.virtual_xlu_") for op in virtual_ops):
                compute.append("XLU")
            row.update(
                semantic_op=";".join(n["op"] for n in request["nodes"] if n["op"] != "input"),
                selected_compute_unit=";".join(compute),
                virtual_ops=";".join(virtual_ops),
                machine_ops=";".join(machine_ops),
                program_words=str(machine["word_count"]),
                program_sha256=digest(binary),
                source_request=str(program / "source-request.json"),
                virtual_mlir=str(program / "atlas-virtual.mlir"),
                machine_mlir=str(machine_mlir),
                binary=str(binary),
            )
        result.append(row)
    if len(result) != len(manifest["regions"]):
        raise ValueError("lost regions")
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(result)
    print(
        json.dumps(
            {
                "semantic_nodes": len(source["nodes"]),
                "regions": len(result),
                "placement": dict(Counter(row["placement"] for row in result)),
                "source_op_by_host_region": dict(
                    Counter(row["source_op"] for row in result if row["placement"] == "host")
                ),
                "accelerator_region_kind": dict(
                    Counter(row["region_kind"] for row in result if row["placement"] == "accelerator")
                ),
                "compute_units": dict(
                    Counter(row["selected_compute_unit"] for row in result if row["placement"] == "accelerator")
                ),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
