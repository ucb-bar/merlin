from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.hardware import Core
from npu_model.logging import Logger, LoggerConfig
from npu_model.software.program import InstantiableProgram
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction

root = Path(__file__).resolve().parents[1]
pre = (root / ".tmp/chain-mlp-interleaved-sparse-zero-states/001_producer_m0_k00.pre.vmem.bin").read_bytes()
post = (root / ".tmp/chain-mlp-interleaved-sparse-zero-states/001_producer_m0_k00.post.vmem.bin").read_bytes()
inv = json.loads((root / "atlas-mlir/docs/selected-variant-inventory.json").read_text())
emit = root / ".tmp/atlas-pass-build/bin/atlas-emit"
report = []
for variant in (0, 1, 2):
    compiled = root / f".tmp/atlas-interleaved-{variant}.mlir"
    lines = subprocess.check_output([str(emit), str(compiled)], text=True).splitlines()
    image = b"".join(int(word, 16).to_bytes(4, "little") for word in lines)
    decoded = decode_binary(inv, image)["instructions"]
    program = InstantiableProgram([model_instruction(row, inv, isa) for row in decoded])
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(pre), dtype=torch.uint8))
        core.load_program(program)
        core.ifu.reset()
        core._reset_s1()
        core.arch_state.pc = 0
        core.arch_state.halted = False
        core.arch_state.in_delay_slot = False
        start = core.cycle_count
        i0 = core.arch_state.read_csrf(0xC01)
        for _ in range(300000):
            if core.is_finished():
                break
            core.tick()
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("not drained")
        got = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
        row = {
            "variant": variant,
            "seed": seed,
            "program_sha256": hashlib.sha256(image).hexdigest(),
            "program_bytes": len(image),
            "target_cycles_dbg1": core.arch_state.read_csrf(0xC11),
            "program_cycles": core.cycle_count - start,
            "instret": (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF,
            "full_vmem_equal": got == post,
            "full_vmem_sha256": hashlib.sha256(got).hexdigest(),
            "dma_busy": next(unit.busy_cycles for unit in core.exus if type(unit).__name__ == "DmaExecutionUnit"),
        }
        print(row, flush=True)
        report.append(row)
        core.stop()
(root / ".tmp/atlas-precise-probe.json").write_text(json.dumps(report, indent=2) + "\n")
