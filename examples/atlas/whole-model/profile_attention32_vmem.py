#!/usr/bin/env python3
"""Run the single-program VMEM attention tile on the pinned npu_model.

The independent synthetic oracle uses equal K columns: every QK score in a
row is equal, so softmax must be exactly 1/32. V has column-wise constants.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import struct
import subprocess
import sys
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_instruction(row, inventory, isa):
    from npu_model.isa import SBType, SType, UJType, UType, VIType

    mode = row["mode_id"]
    variant = next(v for v in inventory["variants"] if v["id"] == mode)
    cls = getattr(isa, variant["model_classes"][0])
    word = row["word_u32"]
    operands = {
        "rd": (word >> 7) & 31,
        "rs1": (word >> 15) & 31,
        "rs2": (word >> 20) & 31,
        "vd": (word >> 7) & 63,
        "vs1": (word >> 13) & 63,
        "es1": (word >> 13) & 63,
        "vs2": (word >> 19) & 63,
        "ch": (word >> 12) & 7,
    }
    if issubclass(cls, SBType):
        immediate = row["fields"]["offset_bytes"]
    elif issubclass(cls, UJType):
        immediate = row["fields"]["offset"]
    elif issubclass(cls, SType):
        immediate = ((word >> 25) << 5) | ((word >> 7) & 31)
    elif issubclass(cls, VIType):
        immediate = word >> 16
    elif issubclass(cls, UType):
        immediate = word >> 12
    else:
        immediate = word >> 20
    operands["imm"] = immediate
    instruction = cls(**{name: operands[name] for name in inspect.signature(cls).parameters})
    if instruction.to_bytecode() != word:
        raise ValueError(f"model re-encoding mismatch at word {row['word_index']}")
    return instruction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("receipt already exists")

    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    # In a managed Merlin task, the Atlas worktree is a sibling of Merlin.
    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    source = Path(__file__).with_name("attention32_vmem.mlir")
    subprocess.run(
        [str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull], check=True
    )
    emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(source)], text=True)
    image = b"".join(struct.pack("<I", int(line, 16)) for line in emitted.splitlines())
    program_json = json.loads(
        subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    assert len(image) < 65536
    operations = [row["operation"] for row in program_json["instructions"]]
    assert operations[-1] == "atlas.trap"
    assert "atlas.dma" not in operations and "atlas.dma_config" not in operations
    assert operations.count("atlas.mxu_matmul") == 2
    assert operations.count("atlas.vpu_pack") == 1
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    if program_json["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]:
        raise ValueError("emitter and decoder inventory select different RTL")
    decoded = decode_binary(inventory, image)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]

    model_revision = subprocess.check_output(
        ["git", "-C", str(args.model_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve()):
        raise ValueError("imported npu_model is outside the pinned source")
    if model_revision != "74982e7c68bd28ba6505b4df37290f198102ccce":
        raise ValueError(f"unexpected npu_model revision {model_revision}")
    if subprocess.check_output(["git", "-C", str(args.model_root), "status", "--porcelain"]):
        raise ValueError("npu_model source is dirty")

    # Each Q row is constant across K, but rows have distinct exact scores
    # (16, 32, 64). Every key in each row has that score, so softmax is 1/32.
    q = b"".join(bytes([(0x30, 0x38, 0x40)[row % 3]]) * 32 for row in range(32))
    kt = bytes([0x38]) * 1024
    # Weight-buffer row j is output column j: store V as N x K, not K x N.
    v = bytes([0x38]) * (16 * 32) + bytes([0x30]) * (16 * 32)
    expected_p = bytes([0x10]) * 1024  # E4M3 2^-5 = 1/32.
    expected_out = struct.pack("<H", 0x3F80) * 512 + struct.pack("<H", 0x3F00) * 512
    # Physical MXU BF16 halves: 32x16 first, then 32x16 second.
    window = 0x1C00 + 8
    initial = bytearray((i * 17 + 43) % 256 for i in range(window))
    initial[0:0x400] = q
    initial[0x400:0x800] = kt
    initial[0x800:0xC00] = v
    initial[0xC00:0x1400] = b"\xa5" * 2048
    initial[0x1400:0x1C00] = b"\xa5" * 2048
    expected = bytearray(initial)
    expected[0xC00:0x1400] = expected_out
    expected[0x1400:0x1C00] = expected_p * 2

    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(u).__name__: u.busy_cycles for u in core.exus if hasattr(u, "busy_cycles")}
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_vmem(0, 0, window).numpy().tobytes())
        if observed != expected:
            bad = next(i for i, (a, b) in enumerate(zip(observed, expected)) if a != b)
            raise ValueError(
                f"VMEM differs at {bad:#x}: observed={observed[bad]:#x}, expected={expected[bad]:#x}; "
                f"output words={struct.unpack_from('<8H', observed, 0xC00)}; "
                f"packed={observed[0x1400:0x1420].hex()}; relayout={observed[0x1800:0x1820].hex()}"
            )
        busy = {
            type(u).__name__: u.busy_cycles - before[type(u).__name__] for u in core.exus if hasattr(u, "busy_cycles")
        }
        if any(
            busy[name] <= 0
            for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        ):
            raise ValueError("MXU0, MXU1 or VPU did not become busy")
        if busy["DmaExecutionUnit"] != 0:
            raise ValueError("DMA ran")
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC10),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC11),
                "unit_busy_cycles": busy,
                "output_sha256": digest(observed[0xC00:0x1400]),
                "packed_probability_sha256": digest(observed[0x1400:0x1800]),
                "relayout_probability_sha256": digest(observed[0x1800:0x1C00]),
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    receipt = {
        "schema": "merlin.attention32_vmem_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "source_sha256": digest(source.read_bytes()),
        "program_sha256": digest(image),
        "program_bytes": len(image),
        "model_revision": model_revision,
        "model_tree": subprocess.check_output(
            ["git", "-C", str(args.model_root), "rev-parse", "HEAD^{tree}"], text=True
        ).strip(),
        "atlas_revision": subprocess.check_output(
            ["git", "-C", str(atlas_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "selected_rtl_revision": program_json["selected_rtl_revision"],
        "atlas_opt_sha256": digest((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": digest((args.atlas_bin / "atlas-emit").read_bytes()),
        "requires_dram": False,
        "vmem_touched_bytes": 0x1C00,
        "vmem_guard_bytes": 8,
        "oracle": (
            "exact uniform 32-key softmax from equal nonzero scores within each Q row "
            "(16/32/64 across rows); column-constant V"
        ),
        "input_sha256": {"q": digest(q), "kt": digest(kt), "v": digest(v)},
        "expected_output_sha256": digest(expected_out),
        "expected_p_sha256": digest(expected_p),
        "samples": samples,
        "modeled_busy_fraction": {
            "mxu0": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] / samples[0]["device_cycles"],
            "mxu1": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitInner"] / samples[0]["device_cycles"],
            "vpu": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"] / samples[0]["device_cycles"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "program_bytes": len(image),
                "cycles": samples[0]["device_cycles"],
                "mxu0_busy": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitSystolic"],
                "mxu1_busy": samples[0]["unit_busy_cycles"]["MatrixExecutionUnitInner"],
                "vpu_busy": samples[0]["unit_busy_cycles"]["VectorExecutionUnit"],
            }
        )
    )


if __name__ == "__main__":
    main()
