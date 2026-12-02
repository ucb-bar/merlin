from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.hardware import Core
from npu_model.logging import Logger, LoggerConfig
from npu_model.software.program import InstantiableProgram
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction

root = Path(__file__).resolve().parents[1]
fixture_name = os.environ.get("SPARSE_FIXTURE_NAME", "quantized_chain_mlp_layer0_resident_interleaved_sparse_prefix2")
folder = root / "merlin/examples/atlas/whole-model/fixtures" / fixture_name
manifest_path = folder / "manifest.json"
manifest_raw = manifest_path.read_bytes()
manifest = json.loads(manifest_raw)
inv = json.loads((root / "atlas-mlir/docs/selected-variant-inventory.json").read_text())
sha = lambda x: hashlib.sha256(x).hexdigest()
assert manifest["initial_vmem_fill_byte"] == 0 and len(manifest["phases"]) == 2
runs = []
for pattern in ("0x5a", "prng_812"):
    if pattern == "0x5a":
        initial = bytearray([0x5A]) * 1048576
    else:
        initial = bytearray(np.random.default_rng(812).integers(0, 256, size=1048576, dtype=np.uint8).tobytes())
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        phases = []
        for phase in manifest["phases"]:
            for w in phase["writes"]:
                raw = (folder / w["file"]).read_bytes()
                assert sha(raw) == w["sha256"] and len(raw) == w["bytes"]
                addr = w["physical_address"]
                core.arch_state.write_vmem(0, addr, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
            image = (folder / phase["program"]).read_bytes()
            assert sha(image) == phase["program_sha256"] and len(image) <= 65536
            decoded = decode_binary(inv, image)["instructions"]
            assert not any(row["operation"].startswith("atlas.dma") for row in decoded)
            program = InstantiableProgram([model_instruction(row, inv, isa) for row in decoded])
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            before = core.arch_state.read_csrf(0xC01)
            for _ in range(300000):
                if core.is_finished():
                    break
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("not drained")
            output = phase["expected_output"]
            got = core.arch_state.read_vmem(0, output["physical_address"], output["bytes"]).numpy().tobytes()
            assert sha(got) == output["sha256"]
            row = {
                "phase": phase["phase"],
                "program_sha256": sha(image),
                "output_sha256": sha(got),
                "target_cycles_dbg1_model": core.arch_state.read_csrf(0xC11),
                "instret_model": (core.arch_state.read_csrf(0xC01) - before) & 0xFFFFFFFF,
            }
            assert row["target_cycles_dbg1_model"] == phase["target_cycles_dbg1_model"]
            assert row["instret_model"] == phase["instret_model"]
            phases.append(row)
        core.stop()
        print(
            pattern, seed, [(p["phase"], p["target_cycles_dbg1_model"], p["instret_model"]) for p in phases], flush=True
        )
        runs.append({"pattern": pattern, "model_init_seed": seed, "phases": phases})
receipt = {
    "schema": "merlin.smolvla_quantized_chain_mlp_sparse_background_invariance.v1",
    "manifest_sha256": sha(manifest_raw),
    "source_fixture_sha256": manifest["source_fixture_sha256"],
    "scope": "two_phase_sparse_upload_only",
    "background_patterns": ["0x5a", "prng_812"],
    "accessed_operand_coverage": "No dynamic VMEM read trace was collected; this is empirical output/counter invariance for two nonzero backgrounds, not a proof over arbitrary backgrounds.",
    "runs": runs,
}
out = root / ".tmp" / f"{fixture_name}-background-receipt.json"
out.write_text(json.dumps(receipt, indent=2) + "\n")
print("RECEIPT_SHA256", sha(out.read_bytes()), flush=True)
