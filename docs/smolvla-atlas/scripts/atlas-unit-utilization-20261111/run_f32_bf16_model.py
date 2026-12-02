"""Compile exact f32->bf16 with a chosen route through compile_source and replay in npu_model.
usage: run_f32_bf16_model.py COUNT ROUTE(fused|two-pass) SEED DATA OUTDIR [--nan-lane L]"""

import dataclasses
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "atlas-mlir"), str(ROOT / "atlas-mlir/python"), str(ROOT / "atlas-mlir/test")]
count, route, seed, data, out = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
nan_lane = int(sys.argv[sys.argv.index("--nan-lane") + 1]) if "--nan-lane" in sys.argv else None
os.environ["ATLAS_EXACT_F32_BF16_ROUTE"] = route
from atlas_mlir_native.exact_float_device import compile_source, prepare_plan
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.software.program import InstantiableProgram
from test_exact_float_device import request
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction

from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

sha = lambda b: hashlib.sha256(b).hexdigest()
source = request("f32_to_bf16", count)
p = prepare_plan(source)
dest = out / f"compiled-{route}-{count}"
if not dest.exists():
    with codegen_options(CodegenOptions(program_size_limit_bytes=65536)):
        compile_source(None, source, target_source=ROOT / "atlas-mlir", destination=dest, limits=None)
binary = (dest / "program.bin").read_bytes()
bound = json.loads((dest / "float-instruction-bound.json").read_text())["instruction_bound"]
rng = np.random.default_rng(data)
x = rng.integers(0, 1 << 32, count, dtype=np.uint64).astype(np.uint32)
specials = np.array(
    [
        0,
        0x80000000,
        1,
        0x80000001,
        0x007FFFFF,
        0x00800000,
        0x3F808000,
        0x3F818000,
        0x3F807FFF,
        0x3F808001,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x7F7F8000,
        0x7F800000,
        0xFF800000,
        0x00008000,
        0x00018000,
    ],
    np.uint32,
)
x[: min(count, len(specials))] = specials[:count]
nan = (x & 0x7FFFFFFF) > 0x7F800000
x[nan] &= 0xFF800000  # make every lane non-NaN (becomes +-inf) unless a NaN lane is requested
if nan_lane is not None:
    x[nan_lane] = 0x7FC00001
expected = ((x.astype(np.uint64) + 0x7FFF + ((x >> 16) & 1)) >> 16).astype(np.uint16)
raw = x.tobytes() + bytes(p.input_bytes - 4 * count)
base = 0x90000000 - 64
end = p.status_address + 32 + 64
memory = np.full(end - base, 0xA5, np.uint8)
memory[0x90000000 - base : 0x90000000 - base + len(raw)] = np.frombuffer(raw, np.uint8)
inventory = json.loads((ROOT / "atlas-mlir/docs/selected-variant-inventory.json").read_text())
program = InstantiableProgram(
    [model_instruction(r, inventory, isa) for r in decode_binary(inventory, binary)["instructions"]]
)
program.dram_base = base
program.memory_regions = [(0, torch.from_numpy(memory))]
config = DefaultHardwareConfig()
config.arch_state_config = dataclasses.replace(
    config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed, vmem_size=1 << 20
)
sim = Simulation(config, LoggerConfig(filename="/dev/null"), program, verbose=False)
state = sim.core.arch_state
try:
    state.vmem.fill_(0xCD)
    t0 = time.monotonic()
    sim.run(max_cycles=60_000_000)
    stats = sim.get_stats()
    status = int.from_bytes(bytes(state.read_dram(p.status_address, 4).tolist()), "little")
    outb = bytes(state.read_dram(p.output_address, p.output_bytes).tolist())
    preserved = bytes(state.read_dram(0x90000000, len(raw)).tolist()) == raw
finally:
    state.close()
got = np.frombuffer(outb[: 2 * count], "<u2")
if nan_lane is None:
    exact = (
        bool(state.halted) and stats.runtime_errors == 0 and status == 0 and np.array_equal(got, expected) and preserved
    )
else:
    exact = (
        bool(state.halted)
        and stats.runtime_errors == 0
        and status != 0
        and outb == bytes([0xA5]) * len(outb)
        and preserved
    )
r = dict(
    schema="atlas.exact_f32_bf16_model.v1",
    route=route,
    count=count,
    seed=seed,
    data_seed=data,
    nan_lane=nan_lane,
    program_sha256=sha(binary),
    program_bytes=len(binary),
    instruction_bound=bound,
    cycles=int(stats.cycles),
    retired_instructions=int(stats.total_instructions),
    status_u32=status,
    halted=bool(state.halted),
    runtime_errors=str(stats.runtime_errors),
    input_preserved=preserved,
    input_sha256=sha(x.tobytes()),
    output_sha256=sha(got.tobytes()),
    expected_sha256=sha(expected.tobytes()),
    exact=exact,
    exu={k: dataclasses.asdict(v) for k, v in stats.exu_stats.items()},
    wall_s=round(time.monotonic() - t0, 1),
)
name = f"{route}-{count}-s{seed}" + (f"-nan{nan_lane}" if nan_lane is not None else "")
(out / f"{name}.json").write_text(json.dumps(r, indent=1) + "\n")
print(
    name,
    {k: r[k] for k in ("cycles", "retired_instructions", "instruction_bound", "program_bytes", "status_u32", "exact")},
)
sys.exit(0 if exact else 1)
