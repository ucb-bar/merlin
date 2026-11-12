#!/usr/bin/env python3
"""Check whether the existing QEMU host bridge admits a VMEM-only Atlas tile.

This is a read-only compatibility probe. It never launches QEMU, npu_model,
OpenOCD, or hardware. Its source-shape assertions deliberately fail if the
bridge changes, rather than silently applying conclusions to a new version.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def method_source(path: Path, class_name: str, method_name: str) -> str:
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    if len(classes) != 1:
        raise ValueError(f"expected one {class_name} class")
    methods = [
        node
        for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name
    ]
    if len(methods) != 1:
        raise ValueError(f"expected one {class_name}.{method_name} method")
    segment = ast.get_source_segment(source, methods[0])
    if segment is None:
        raise ValueError(f"could not isolate {class_name}.{method_name}")
    return segment


def assigned_string(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(), filename=str(path))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    if len(values) != 1:
        raise ValueError(f"expected one literal {name}")
    return values[0]


def identifiers(source: str) -> set[str]:
    tree = ast.parse(textwrap.dedent(source))
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--gate-source", type=Path, required=True)
    parser.add_argument("--gate-model-receipt", type=Path, required=True)
    parser.add_argument("--atlas-emit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")

    bridge = args.bridge_root.resolve(strict=True)
    model = args.model_root.resolve(strict=True)
    gate_source = args.gate_source.resolve(strict=True)
    gate_receipt_path = args.gate_model_receipt.resolve(strict=True)
    emitter = args.atlas_emit.resolve(strict=True)
    bridge_tools = bridge / "examples/atlas/model_bringup/tools"
    bridge_host = bridge_tools / "host_iss"
    model_device = bridge_host / "model_device.py"
    run_model_tile = bridge_tools / "run_model_tile.py"
    block_bundle = bridge_host / "block_bundle.py"
    layout = bridge_tools / "atlas_host_layout.py"
    layout_header = bridge / "examples/atlas/model_bringup/runtime/atlas_host_layout.h"
    for path in (model_device, run_model_tile, block_bundle, layout):
        if not path.is_file():
            raise ValueError(f"required bridge source is missing: {path}")

    model_pin = assigned_string(run_model_tile, "MODEL_PIN")
    model_revision = git(model, "rev-parse", "HEAD")
    bridge_revision = git(bridge, "rev-parse", "HEAD")
    model_dirty = git(model, "status", "--porcelain")
    bridge_dirty = git(bridge, "status", "--porcelain")
    if model_dirty or bridge_dirty:
        raise ValueError("bridge or pinned model checkout has uncommitted changes")

    read32 = method_source(model_device, "Device", "read32")
    write32 = method_source(model_device, "Device", "write32")
    start = method_source(model_device, "Device", "start")
    validate = method_source(block_bundle, "BlockBundle", "validate_kernel")
    if not all("ATLAS_IMEM_BASE" in source and "ATLAS_CSR_BASE" in source for source in (read32, write32)):
        raise ValueError("bridge MMIO dispatcher changed; rerun a targeted audit")
    if any({"ATLAS_VMEM_BASE", "read_vmem", "write_vmem"} & identifiers(source) for source in (read32, write32, start)):
        raise ValueError("bridge gained a VMEM path; this gap receipt is obsolete")
    if not all(token in start for token in ("write_dram", "read_dram", "requested_dma", "output_offset")):
        raise ValueError("bridge launch path changed; rerun a targeted audit")
    if not all(token in validate for token in ("ATLAS_DRAM_BASE", "requested_dma", "store_bytes")):
        raise ValueError("bridge bundle admission changed; rerun a targeted audit")

    gate_receipt = json.loads(gate_receipt_path.read_text())
    if (
        gate_receipt.get("schema") != "merlin.gate32_runtime_pack_vmem_model.v1"
        or gate_receipt.get("requires_dram") is not False
        or gate_receipt.get("vmem_window_bytes") != 6144
        or gate_receipt.get("program_bytes") != 168
        or gate_receipt.get("source_sha256") != sha(gate_source)
    ):
        raise ValueError("gate source and model receipt are not the pinned VMEM-only case")
    emitted = subprocess.check_output([str(emitter), str(gate_source)], text=True)
    image = b"".join(int(word, 16).to_bytes(4, "little") for word in emitted.splitlines())
    if hashlib.sha256(image).hexdigest() != gate_receipt["program_sha256"]:
        raise ValueError("gate image differs from its model-qualified receipt")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(bridge_tools), str(bridge_host)))
    imported = subprocess.run(
        [sys.executable, "-c", "import run_model_tile"],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    import_output = (imported.stdout + imported.stderr).strip()
    if imported.returncode == 0:
        import_status = "imported"
    elif "atlas-kernels submodule is missing" in import_output:
        import_status = "missing_atlas_kernels_submodule"
    else:
        import_status = "other_import_failure"

    blockers = []
    if model_pin != model_revision:
        blockers.append("bridge_model_pin_differs")
    blockers.append("bridge_has_no_vmem_mmio_or_staging_path")
    blockers.append("bundle_admits_dram_dma_contract_only")
    if import_status != "imported":
        blockers.append(import_status)
    if not layout_header.is_file():
        blockers.append("bridge_host_layout_header_missing")
    if shutil.which("qemu-system-riscv64") is None:
        blockers.append("qemu_system_riscv64_not_on_path")

    result = {
        "schema": "merlin.atlas_host_iss_vmem_compatibility.v1",
        "status": "blocked_for_vmem_only_gate",
        "execution_tier": "read_only_source_and_import_probe",
        "qemu_executed": False,
        "npu_model_executed": False,
        "board_executed": False,
        "bridge_revision": bridge_revision,
        "bridge_source_sha256": {path.name: sha(path) for path in (model_device, run_model_tile, block_bundle, layout)},
        "bridge_model_pin": model_pin,
        "requested_model_revision": model_revision,
        "model_pin_matches": model_pin == model_revision,
        "bridge_import": {
            "status": import_status,
            "returncode": imported.returncode,
            "last_line": import_output.splitlines()[-1] if import_output else "",
        },
        "bridge_host_layout_header_exists": layout_header.is_file(),
        "mmio_dispatch": "IMEM and CSR only; VMEM address 0x20001000 has no read/write case",
        "device_launch": "DRAM input/output and requested DMA counters required",
        "gate_source_sha256": sha(gate_source),
        "gate_model_receipt_sha256": sha(gate_receipt_path),
        "gate_program_sha256": hashlib.sha256(image).hexdigest(),
        "gate_program_bytes": len(image),
        "gate_vmem_window_bytes": gate_receipt["vmem_window_bytes"],
        "qemu_system_riscv64_on_path": shutil.which("qemu-system-riscv64"),
        "blockers": blockers,
        "smallest_vmem_only_migration": [
            "Restore atlas-kernels and the host layout header in a managed task.",
            "Port the bridge to the admitted 74982e7 model revision and pin its API and source tree.",
            "Add VMEM MMIO read/write and a VMEM-only bundle/output contract; reject DRAM and DMA for this case.",
            "Build an RV64 QEMU host ELF for the exact image, VMEM fixture, output, guards and counters.",
            "Run the migrated bridge twice and compare bytes with the direct model receipt.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "blockers": blockers}))


if __name__ == "__main__":
    main()
