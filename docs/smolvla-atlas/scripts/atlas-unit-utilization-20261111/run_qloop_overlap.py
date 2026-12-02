"""npu_model replay of a compiled scalar-exponent MXU1 counted qlinear with exact output check,
plus per-cycle DMA0/Matrix1 overlap counters (run_qloop_model.py + overlap; same numerics).

usage: run_qloop_model.py <binary> <layout.json> M N K --seed S --data D --receipt R [--expect-sha SHA]
Data: deterministic random finite-normal E4M3 codes (or source arrays via --a-npy/--w-npy).
Reference: full per-lane mxu1_cap448_lane chain + restore_bf16 for small shapes (<= --full-ref-limit
outputs); otherwise --expect-sha must give an independently computed dense output SHA.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.software.program import InstantiableProgram

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "atlas-mlir"), str(ROOT / "atlas-mlir/python")]
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction

sha = lambda b: hashlib.sha256(b).hexdigest()


def codes(rng, shape):
    sign = rng.integers(0, 2, shape) << 7
    exp = rng.integers(5, 10, shape) << 3
    man = rng.integers(0, 8, shape)
    out = (sign | exp | man).astype(np.uint8)
    out[rng.random(shape) < 0.05] = 0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("layout")
    p.add_argument("M", type=int)
    p.add_argument("N", type=int)
    p.add_argument("K", type=int)
    p.add_argument("--seed", type=int, default=317)
    p.add_argument("--data", type=int, default=1)
    p.add_argument("--receipt", required=True)
    p.add_argument("--expect-sha")
    p.add_argument("--a-npy")
    p.add_argument("--w-npy")
    p.add_argument("--ea", type=int, default=-5)
    p.add_argument("--ew", type=int, default=-6)
    p.add_argument("--vmem", type=int, default=1 << 20)
    p.add_argument("--max-cycles", type=int, default=60_000_000)
    p.add_argument("--full-ref-limit", type=int, default=200_000)
    p.add_argument("--expect-refusal", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--per-batch-w", action="store_true")
    p.add_argument("--dma-fixed", help="LATENCY,CYCLES_PER_BEAT: local DMA calibration proposal (fixed backend)")
    args = p.parse_args()
    torch.set_num_threads(1)
    M, N, K = args.M, args.N, args.K
    mc, nc, kc = (M + 31) // 32, (N + 31) // 32, (K + 31) // 32
    rng = np.random.default_rng(args.data)
    B = args.batch
    a = np.load(args.a_npy) if args.a_npy else codes(rng, (B, M, K))
    WB = B if args.per_batch_w else 1
    w = np.load(args.w_npy) if args.w_npy else codes(rng, (WB, N, K))
    if a.ndim == 2:
        a = a[None]
    if w.ndim == 2:
        w = w[None]
    assert a.shape == (B, M, K) and w.shape == (WB, N, K) and a.dtype == np.uint8 and w.dtype == np.uint8
    apb = np.zeros((B, mc * 32, kc * 32), np.uint8)
    apb[:, :M, :K] = a
    wpb = np.zeros((WB, nc * 32, kc * 32), np.uint8)
    wpb[:, :N, :K] = w
    packed_a = apb.reshape(B, mc, 32, kc, 32).transpose(0, 1, 3, 2, 4).copy().tobytes()
    packed_w = wpb.reshape(WB, nc, 32, kc, 32).transpose(0, 1, 3, 2, 4).copy().tobytes()
    layout = json.loads(Path(args.layout).read_text())
    assert layout["input_buffer_bytes"] == [len(packed_a), len(packed_w)], layout["input_buffer_bytes"]
    chunks = [
        packed_a,
        packed_w,
        args.ea.to_bytes(4, "little", signed=True) + bytes(2044),
        args.ew.to_bytes(4, "little", signed=True) + bytes(2044),
    ]
    addrs = layout["input_addresses"] + layout["exponent_addresses"]
    out_addr, status_addr = layout["output_addresses"][0], layout["status_address"]
    base = min(addrs) - 64
    end = status_addr + layout["status_bytes"] + 64
    memory = np.full(end - base, 0xA5, np.uint8)
    for addr, chunk in zip(addrs, chunks, strict=True):
        memory[addr - base : addr - base + len(chunk)] = np.frombuffer(chunk, np.uint8)
    binary = Path(args.binary).read_bytes()
    inventory = json.loads((ROOT / "atlas-mlir/docs/selected-variant-inventory.json").read_text())
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, binary)["instructions"]]
    program = InstantiableProgram(instructions)
    program.dram_base = base
    program.memory_regions = [(0, torch.from_numpy(memory))]
    config = DefaultHardwareConfig()
    if args.dma_fixed:
        lat, cpb = (int(x) for x in args.dma_fixed.split(","))
        (
            config.dma_memory_backend,
            config.dma_memory_params,
            config.dma_memory_latency_cycles,
            config.dma_memory_cycles_per_beat,
        ) = "fixed", {}, lat, cpb
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=args.seed, vmem_size=args.vmem
    )
    t0 = time.monotonic()
    sim = Simulation(config, LoggerConfig(filename="/dev/null"), program, verbose=False)
    state = sim.core.arch_state
    try:
        state.vmem.fill_(0xCD)
        exus = {exu.name: exu for exu in sim.core.exus}
        dma, mxu = exus["DMA0"], exus["Matrix1"]
        overlap = dict(dma_only=0, mxu_only=0, both=0, neither=0)
        tick = sim.core.tick
        last = [dma.busy_cycles, mxu.busy_cycles]

        def counted_tick():
            tick()
            d, m = dma.busy_cycles, mxu.busy_cycles
            bd, bm = d > last[0], m > last[1]
            last[0], last[1] = d, m
            overlap["both" if bd and bm else "dma_only" if bd else "mxu_only" if bm else "neither"] += 1

        sim.core.tick = counted_tick
        sim.run(max_cycles=args.max_cycles)
        stats = sim.get_stats()
        status = bytes(state.read_dram(status_addr, 4).tolist())
        output = bytes(state.read_dram(out_addr, layout["output_bytes"]).tolist())
        preserved = all(
            bytes(state.read_dram(addr, len(c)).tolist()) == c for addr, c in zip(addrs, chunks, strict=True)
        )
    finally:
        state.close()
    bits = (
        np.frombuffer(output, "<u2")
        .reshape(B, mc, nc, 2, 32, 16)
        .transpose(0, 1, 4, 2, 3, 5)
        .reshape(B, mc * 32, nc * 32)[:, :M, :N]
    )
    dense_sha = sha(bits.tobytes())
    completed = bool(state.halted) and stats.runtime_errors == 0 and status == bytes(4)
    reference = None
    if args.expect_refusal:
        pass
    if args.expect_refusal:
        completed = bool(state.halted) and stats.runtime_errors == 0 and int.from_bytes(status, "little") == 1
        reference = dict(kind="domain_refusal", mismatches=0 if not any(output) else -1)
    elif B * M * N <= args.full_ref_limit:
        from atlas_mlir_native.already_quantized import restore_bf16
        from atlas_mlir_native.reference import mxu1_cap448_lane

        partial = np.zeros((B, M, N), np.uint16)
        for bb in range(B):
            ap = apb[bb]
            wp = wpb[bb if args.per_batch_w else 0]
            for i in range(M):
                for j in range(N):
                    acc = 0
                    for o in range(0, kc * 32, 32):
                        acc = mxu1_cap448_lane(
                            tuple(int(v) for v in ap[i, o : o + 32]), tuple(int(v) for v in wp[j, o : o + 32]), acc
                        )
                    partial[bb, i, j] = acc
        expected = restore_bf16(partial, np.array([args.ea], np.int32), np.array([args.ew], np.int32))
        mism = np.argwhere(expected != bits)
        reference = dict(
            kind="full_lane_reference",
            mismatches=int(len(mism)),
            first=[[int(x) for x in r] for r in mism[:8]],
            sha256=sha(expected.tobytes()),
        )
    exact = (reference is not None and reference["mismatches"] == 0) or (
        args.expect_sha is not None and args.expect_sha == dense_sha
    )
    if args.expect_sha and reference is not None:
        exact = exact and args.expect_sha == dense_sha
    useful = B * M * N * K
    result = dict(
        schema="atlas.qloop_model.v1",
        program_sha256=sha(binary),
        program_bytes=len(binary),
        shape_mnk=[M, N, K],
        seed=args.seed,
        data_seed=args.data,
        a_sha256=sha(a.tobytes()),
        w_sha256=sha(w.tobytes()),
        exponents=[args.ea, args.ew],
        vmem_bytes=args.vmem,
        numerics="rtl",
        modeled_dram=True,
        halted=bool(state.halted),
        runtime_errors=str(stats.runtime_errors),
        status_u32=int.from_bytes(status, "little"),
        input_preserved=preserved,
        cycles=int(stats.cycles),
        total_instructions=int(stats.total_instructions),
        model_exu_stats={k: dataclasses.asdict(v) for k, v in stats.exu_stats.items()},
        useful_source_macs=useful,
        productive_mxu1_fraction=useful / (1024 * stats.cycles),
        output_tiled_sha256=sha(output),
        output_dense_sha256=dense_sha,
        expected_dense_sha256=args.expect_sha,
        reference=reference,
        exact=bool(exact and completed and preserved),
        dma_fixed=args.dma_fixed,
        dma_mxu1_overlap_cycles=overlap,
        mxu1_hidden_under_dma=overlap["both"] / max(1, overlap["both"] + overlap["mxu_only"]),
        dma_busy_share=(overlap["both"] + overlap["dma_only"]) / max(1, int(stats.cycles)),
        wall_seconds=round(time.monotonic() - t0, 1),
        layout_operand_reuse=layout.get("operand_reuse"),
        layout_rows=layout.get("operand_reuse_rows"),
    )
    Path(args.receipt).write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "cycles",
                    "dma_busy_share",
                    "mxu1_hidden_under_dma",
                    "total_instructions",
                    "status_u32",
                    "halted",
                    "runtime_errors",
                    "input_preserved",
                    "exact",
                    "output_dense_sha256",
                    "productive_mxu1_fraction",
                    "wall_seconds",
                )
            }
        )
    )
    print("DMA0", result["model_exu_stats"]["DMA0"], "MXU1", result["model_exu_stats"]["Matrix1"], "OVERLAP", overlap)
    if not result["exact"]:
        print("REFERENCE", reference)
        sys.exit(1)


if __name__ == "__main__":
    main()
