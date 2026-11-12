#!/usr/bin/env python3
"""Prepare guarded board assets for compiler-generated MXU0, MXU1, or VPU ablations.

This command only reads compiler/model receipts and writes a fresh bundle in the
task's .tmp directory. The emitted OpenOCD script handles all board mutation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
VMEM_BASE = 0x20000000
IMEM_BASE = 0x00020000
IMEM_LIMIT = 65536
VMEM_LIMIT = 1048576


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    return raw, json.loads(raw)


def _replace_once(script: str, old: str, new: str) -> str:
    if script.count(old) != 1:
        raise ValueError(f"runner anchor changed or is ambiguous: {old}")
    return script.replace(old, new)


def _render_script(
    *,
    mode: str,
    start: int,
    end: int,
    imem_bytes: int,
    input_sha: str,
    expected_sha: str,
    program_sha: str,
    model_sha: str,
    model_cycles: int,
    model_instret: int,
) -> str:
    script = (HERE / "compiled_gate32_k720_bulk_runner.openocd.tcl.in").read_text()
    replacements = {
        'set case_name "compiler_gate32_k720_bulk"': f'set case_name "compiler_unit_util_{mode}_k720"',
        "set profile_cycles 0": "set profile_cycles 1",
        "set vmem_guard_address 0x20083ffc": f"set vmem_guard_address 0x{VMEM_BASE + start:08x}",
        "set vmem_input_address 0x20084000": f"set vmem_input_address 0x{VMEM_BASE + start + 4:08x}",
        "set vmem_guard_after_address 0x20095c00": f"set vmem_guard_after_address 0x{VMEM_BASE + end - 4:08x}",
        "set vmem_save_bytes 72712": f"set vmem_save_bytes {end - start}",
        "set vmem_payload_bytes 72704": f"set vmem_payload_bytes {end - start - 8}",
        "set imem_bytes 2336": f"set imem_bytes {imem_bytes}",
        '"gate-k720-[clock seconds]-[pid]"': f'"unit-{mode}-k720-[clock seconds]-[pid]"',
        "@@VMEM_INPUT_SHA@@": input_sha,
        "@@VMEM_EXPECTED_SHA@@": expected_sha,
        "@@PROGRAM_SHA@@": program_sha,
        "@@MODEL_RECEIPT_SHA@@": model_sha,
        "@@MODEL_CYCLES@@": str(model_cycles),
        "@@MODEL_INSTRET@@": str(model_instret),
    }
    for old, new in replacements.items():
        script = _replace_once(script, old, new)
    if "@@" in script:
        raise ValueError("unresolved OpenOCD runner token")
    return script


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory in this task's .tmp")

    source_raw, source = _read_json(args.source_dir / "receipt.json")
    compile_raw, compiled = _read_json(args.compiled_dir / "receipt.json")
    model_raw, model = _read_json(args.model_receipt)
    capture_raw, capture = _read_json(args.fixture_receipt)
    mode = source["mode"]
    if mode not in {"mxu0", "mxu1", "vpu"}:
        raise ValueError("unknown unit mode")
    virtual = (args.source_dir / "virtual.mlir").read_bytes()
    image = (args.compiled_dir / "program.bin").read_bytes()
    ir = (args.compiled_dir / "compiled.mlir").read_bytes()
    initial = (args.source_dir / "vmem-input.bin").read_bytes()
    expected = (args.source_dir / "vmem-expected.bin").read_bytes()
    start, end = source["window_start"], source["window_end"]
    if (
        source["schema"] != "merlin.smolvla_unit_util_source.v1"
        or capture["schema"] != "smolvla.atlas_gate32_full_k_tile.v1"
        or capture["tile_mnk"] != [32, 32, 720]
        or capture["bias_present"]
        or sha(args.fixture.read_bytes()) != capture["fixture_sha256"]
        or source["fixture_sha256"] != capture["fixture_sha256"]
        or sha(capture_raw) != source["source_capture_receipt_sha256"]
        or sha(virtual) != source["virtual_sha256"]
        or sha(initial) != source["input_sha256"]
        or sha(expected) != source["expected_sha256"]
        or start < 4
        or end > VMEM_LIMIT
        or start % 4
        or end % 4
        or len(initial) != len(expected)
        or len(initial) != end - start
        or end - start < 16
        or source["window_bytes"] != end - start
        or source["requires_dram"]
        or source["dma_instruction_count"]
    ):
        raise ValueError("source fixture, window, or VMEM image differs")
    if (
        compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or compiled["mode_flag"] != "--atlas-bringup-no-dram"
        or compiled["selected_rtl_revision"] != RTL_REVISION
        or compiled["vmem_bytes"] != VMEM_LIMIT
        or compiled["imem_bytes"] != IMEM_LIMIT
        or compiled["virtual_sha256"] != source["virtual_sha256"]
        or compiled["source_receipt_sha256"] != sha(source_raw)
        or compiled["program_sha256"] != sha(image)
        or compiled["compiled_ir_sha256"] != sha(ir)
        or compiled["program_bytes"] != len(image)
        or not 0 < len(image) <= IMEM_LIMIT
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
        or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        or compiled["kernel_cycle_profile"]["cycle_register"] != "DBG1/C11"
        or b"atlas.resident_vmem" not in ir
        or b"atlas.virtual_dma_contract = []" not in ir
        or (args.compiled_dir / "virtual.mlir").read_bytes() != virtual
    ):
        raise ValueError("compiler image is not the source-bound profiled no-DRAM program")
    operations = re.findall(rb'"atlas\.(mxu_[a-z_]+|vpu_[a-z_]+)"', ir)
    if mode == "vpu":
        if (
            not operations
            or any(op.startswith(b"mxu_") for op in operations)
            or not any(op.startswith(b"vpu_") for op in operations)
        ):
            raise ValueError("compiled VPU case is not unit isolated")
    elif (
        not operations
        or any(op.startswith(b"vpu_") for op in operations)
        or not any(op.startswith(b"mxu_") for op in operations)
    ):
        raise ValueError("compiled MXU case is not unit isolated")
    if (mode == "mxu0" and b"unit = 1 : i32" in ir) or (mode == "mxu1" and b"unit = 0 : i32" in ir):
        raise ValueError("compiled MXU case uses the other array")

    samples = model["samples"]
    selected = (
        "MatrixExecutionUnitSystolic"
        if mode == "mxu0"
        else "MatrixExecutionUnitInner"
        if mode == "mxu1"
        else "VectorExecutionUnit"
    )
    others = {"MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit"} - {selected}
    if (
        model["schema"] != "merlin.smolvla_unit_util_compiled_model.v1"
        or model["execution_tier"] != "npu_model_only"
        or model["board_runs"]
        or model["mode"] != mode
        or model["source_receipt_sha256"] != sha(source_raw)
        or model["compiler_receipt_sha256"] != sha(compile_raw)
        or model["program_sha256"] != sha(image)
        or model["model_source"]["revision"] != MODEL_REVISION
        or model["model_source"]["source_check"] != "complete_git_tree"
        or model["requires_dram"]
        or model["dma_bytes"]
        or model["checked_full_vmem_bytes"] != VMEM_LIMIT
        or len(samples) != 2
        or [sample.get("init_seed") for sample in samples] != [317, 719]
        or {key: value for key, value in samples[0].items() if key != "init_seed"}
        != {key: value for key, value in samples[1].items() if key != "init_seed"}
        or samples[0]["checked_window_sha256"] != sha(expected)
        or samples[0]["unit_busy_cycles"][selected] <= 0
        or samples[0]["unit_busy_cycles"]["DmaExecutionUnit"]
        or any(samples[0]["unit_busy_cycles"][name] for name in others)
        or samples[0]["kernel_cycle_delta32_dbg1"] < 1
        or samples[0]["instruction_csr"] < 1
    ):
        raise ValueError("exact seeded model and unit isolation evidence differs")

    # The source's first and last words are guards. The payload between them is
    # the only VMEM region overwritten; both guards retain their board values.
    assets = {
        "vmem-input.bin": initial[4:-4],
        "vmem-expected.bin": expected[4:-4],
        "imem-program.bin": image,
    }
    script = _render_script(
        mode=mode,
        start=start,
        end=end,
        imem_bytes=len(image),
        input_sha=sha(assets["vmem-input.bin"]),
        expected_sha=sha(assets["vmem-expected.bin"]),
        program_sha=sha(image),
        model_sha=sha(model_raw),
        model_cycles=samples[0]["kernel_cycle_delta32_dbg1"],
        model_instret=samples[0]["instruction_csr"],
    )
    out.mkdir(parents=True)
    for name, raw in assets.items():
        (out / name).write_bytes(raw)
    for name, raw in (
        ("source-receipt.json", source_raw),
        ("compile-receipt.json", compile_raw),
        ("model-receipt.json", model_raw),
    ):
        (out / name).write_bytes(raw)
    (out / "run.openocd.tcl").write_text(script)
    prepared = {
        "schema": "merlin.smolvla_unit_util_board_preparation.v1",
        "mode": mode,
        "source_receipt_sha256": sha(source_raw),
        "compiler_receipt_sha256": sha(compile_raw),
        "model_receipt_sha256": sha(model_raw),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "vmem_guard_cpu_address": f"0x{VMEM_BASE + start:08x}",
        "vmem_payload_cpu_address": f"0x{VMEM_BASE + start + 4:08x}",
        "vmem_guard_after_cpu_address": f"0x{VMEM_BASE + end - 4:08x}",
        "vmem_saved_bytes": end - start,
        "vmem_payload_bytes": end - start - 8,
        "imem_cpu_address": f"0x{IMEM_BASE:08x}",
        "imem_saved_bytes": len(image),
        "asset_sha256": {name: sha(raw) for name, raw in assets.items()},
        "runner_sha256": sha(script.encode()),
        "model_kernel_cycles_reference": samples[0]["kernel_cycle_delta32_dbg1"],
        "model_instret_reference": samples[0]["instruction_csr"],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(parser.parse_args())))


if __name__ == "__main__":
    main()
