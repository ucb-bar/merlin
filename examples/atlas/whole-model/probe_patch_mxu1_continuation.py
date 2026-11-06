"""Build a diagnostic MXU1 19-tile patch reduction from one real π₀.₅ output tile.

This hand-scheduled candidate tests the pinned MXU1 continuation instruction
path. It is not a selected semantic-compiler implementation or a full patch
convolution.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

BASE = 0x90000000
TILE_BYTES = 1024
K_TILES = 19


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Builder:
    def __init__(self) -> None:
        self.state = 0
        self.mlir = ["module {", '  %s0 = "atlas.start"() : () -> !atlas.state']
        self.assembly = []

    def op(self, name: str, attrs: str, instruction: str) -> None:
        self.state += 1
        self.mlir.append(
            f'  %s{self.state} = "atlas.{name}"(%s{self.state - 1}) {{{attrs}}} : (!atlas.state) -> !atlas.state'
        )
        self.assembly.append(instruction)

    def addi(self, dst: int, src: int, immediate: int) -> None:
        self.op(
            "alu_imm",
            f'kind = "addi", dst = {dst} : i32, src = {src} : i32, immediate = {immediate} : i32',
            f"ADDI x{dst}, x{src}, {immediate}",
        )

    def address(self, reg: int, address: int) -> None:
        high = (address + 2048) >> 12
        low = address - (high << 12)
        self.op("upper", f'kind = "lui", dst = {reg} : i32, immediate = {high} : i32', f"LUI x{reg}, 0x{high:x}")
        if low:
            self.addi(reg, reg, low)

    def delay(self, cycles: int) -> None:
        self.op("delay", f"cycles = {cycles} : i32", f"DELAY {cycles}")

    def dma(self, direction: str, channel: int, vmem: int, dram: int) -> None:
        self.op(
            "dma",
            f'direction = "{direction}", channel = {channel} : i32, reg = {vmem} : i32, '
            f"dram = {dram} : i32, size = 2 : i32",
            f"dma.{direction} x{vmem}, x{dram}, x2, ch{channel}"
            if direction == "load"
            else f"dma.store x{dram}, x{vmem}, x2, ch{channel}",
        )
        self.op("dma_wait", f"channel = {channel} : i32", f"dma.wait ch{channel}")

    def vload(self, dst: int, base: int) -> None:
        self.op(
            "vload",
            f'dst = {dst} : i32, base = {base} : i32, offset = 0 : i32, format = "raw"',
            f"vload m{dst}, 0(x{base})",
        )

    def finish(self) -> tuple[str, str]:
        self.mlir.append("}")
        return "\n".join(self.mlir) + "\n", "\n".join(self.assembly) + "\n"


def program(k_tiles: int = K_TILES) -> tuple[str, str]:
    if not 1 <= k_tiles <= 64:
        raise ValueError("MXU1 diagnostic requires 1..64 reduction tiles")
    b = Builder()
    b.addi(28, 0, 1)
    b.addi(5, 0, 0)
    b.op("dma_config", "channel = 0 : i32, base_reg = 5 : i32", "dma.config x5, ch0")
    b.addi(2, 0, TILE_BYTES)
    for k_tile in range(k_tiles):
        b.addi(6, 0, 0)
        b.address(1, BASE + k_tile * TILE_BYTES)
        b.dma("load", 0, 6, 1)
        b.vload(0, 6)
        b.delay(33)
        b.addi(7, 0, 256)
        b.address(1, BASE + (k_tiles + k_tile) * TILE_BYTES)
        b.dma("load", 0, 7, 1)
        b.vload(4, 7)
        b.delay(33)
        b.op(
            "mxu_push",
            'kind = "weight_fp8", unit = 1 : i32, src = 4 : i32, slot = 0 : i32',
            "vmatpush.weight.mxu1 w0, m4",
        )
        b.delay(31)
        b.op(
            "mxu_matmul",
            f"unit = 1 : i32, src = 0 : i32, weight_slot = 0 : i32, "
            f"acc_slot = 0 : i32, accumulate = {'false' if k_tile == 0 else 'true'}",
            "vmatmul.mxu1 acc0, m0, w0" if k_tile == 0 else "vmatmul.acc.mxu1 acc0, m0, w0",
        )
        b.delay(95)
    b.op(
        "mxu_pop",
        'format = "bf16", unit = 1 : i32, dst = 8 : i32, slot = 0 : i32, scale_reg = 0 : i32',
        "vmatpop.bf16.acc.mxu1 m8, acc0",
    )
    b.delay(31)
    for half, vmem_reg in enumerate((8, 9)):
        b.addi(8, 0, 1024 + half * 256)
        b.op(
            "vstore",
            f'src = {vmem_reg} : i32, base = 8 : i32, offset = 0 : i32, format = "raw"',
            f"vstore m{vmem_reg}, 0(x8)",
        )
        b.delay(33)
        b.address(3, BASE + 2 * k_tiles * TILE_BYTES + half * TILE_BYTES)
        b.dma("store", 1, 8, 3)
    b.addi(1, 0, 1)
    b.op("csr", 'kind = "rrw", dst = 0 : i32, source = 1 : i32, address = 3088 : i32', "CSRRW x0, 0xC10, x1")
    b.op("trap", 'kind = "ecall"', "ECALL")
    return b.finish()


def tile_operands(directory: Path, m_start: int = 0, n_start: int = 0) -> tuple[bytes, bytes, dict]:
    import numpy as np

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["matrix_shape"] != [256, 1152, 588]:
        raise ValueError("expected the pinned π₀.₅ patch shape")
    if m_start not in range(0, 256, 32) or n_start not in range(0, 1152, 32):
        raise ValueError("patch output tile must be a complete 32x32 source-aligned tile")
    arrays = {}
    for name, shape in (("patches-e4m3.bin", (256, 588)), ("weights-e4m3.bin", (1152, 588))):
        payload = (directory / name).read_bytes()
        if digest(payload) != manifest["files"][name]["sha256"]:
            raise ValueError(f"operand hash differs: {name}")
        arrays[name] = np.frombuffer(payload, dtype=np.uint8).reshape(shape)
    tiles = []
    for name, start in (("patches-e4m3.bin", m_start), ("weights-e4m3.bin", n_start)):
        panel = arrays[name][start : start + 32]
        # Match Merlin's ordered-K contract: the short first K tile is head
        # padded. Both units must see the same physical product sequence.
        padded = np.pad(panel, ((0, 0), (K_TILES * 32 - 588, 0)), mode="constant")
        tiles.append(padded.reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes())
    return (
        tiles[0],
        tiles[1],
        {"manifest_sha256": digest(manifest_path.read_bytes()), "matrix_shape": manifest["matrix_shape"]},
    )


def check_mxu0_tile_compiler(args, activation: bytes, weight: bytes) -> tuple[bytes, tuple[int, int], int]:
    sys.path.insert(0, str(args.atlas_source / "python"))
    sys.path.insert(0, str(args.merlin_root / "src"))
    from atlas_mlir_native.looped_tiling import prepare_execution_plan

    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    compiled = args.mxu0_compiled
    request = KernelRequest.from_record(json.loads((compiled / "source-request.json").read_text()))
    full, body, stream = prepare_execution_plan(request)
    plan = json.loads((compiled / "execution_plan.json").read_text())
    if full.extents != (32, 32, 588) or stream is not None or plan["shape"] != [32, 32]:
        raise ValueError("MXU0 comparison is not the same complete output tile")
    sources = {
        request.nodes[0].id: (args.operands / "patches-e4m3.bin").read_bytes()[: 32 * 588],
        request.nodes[1].id: (args.operands / "weights-e4m3.bin").read_bytes()[: 32 * 588],
    }
    packed = materialize_looped_mnk_inputs(body, sources)
    if packed != (activation, weight):
        raise ValueError("MXU0 and MXU1 physical E4M3 tile bytes differ")
    binary = (compiled / "program.bin").read_bytes()
    if digest(binary) != json.loads((compiled / "manifest.json").read_text())["binary_sha256"]:
        raise ValueError("MXU0 compiler program differs from its manifest")
    return binary, tuple(plan["input_addresses"]), plan["output_addresses"][0]


def run_checked(argv: list[str], *, input_text: str | None = None) -> str:
    result = subprocess.run(argv, input=input_text, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(argv)} failed: {result.stderr[-1200:]}")
    return result.stdout


def output_metrics(physical: bytes, operands: Path, m_start: int = 0, n_start: int = 0) -> dict:
    import numpy as np

    manifest = json.loads((operands / "manifest.json").read_text())
    scale = 2.0 ** (manifest["image_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    bias = np.frombuffer((operands / "bias-f32.bin").read_bytes(), dtype="<f4")[n_start : n_start + 32]
    bits = np.frombuffer(physical, dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
    raw = (bits.astype("<u4") << 16).view("<f4")
    actual = raw * scale + bias[None, :]

    def error(reference: bytes) -> dict:
        full = np.frombuffer(reference, dtype="<f4").reshape(256, 1152)
        delta = actual.astype(np.float64) - full[m_start : m_start + 32, n_start : n_start + 32]
        return {
            "rms": float(np.sqrt(np.mean(delta * delta))),
            "mean_abs": float(np.mean(np.abs(delta))),
            "max_abs": float(np.max(np.abs(delta))),
        }

    return {
        "scale_product": scale,
        "error_vs_source_f32": error((operands / "source-output-f32.bin").read_bytes()),
        "error_vs_format_only_f32": error((operands / "format-output-f32.bin").read_bytes()),
        "scaled_biased_output_sha256": digest(actual.tobytes()),
    }


def measure_candidate(
    args,
    binary: bytes,
    activation: bytes,
    weight: bytes,
    *,
    input_addresses: tuple[int, int],
    output_address: int,
    output_prefix: str,
    m_start: int = 0,
    n_start: int = 0,
    reduction_k: int = 588,
    metrics_fn=None,
) -> dict:
    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from profile_complete_projection import resource_bound
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    if not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve() / "npu_model"):
        raise ValueError("imported model differs from pinned source")
    identity = model_source_identity(args)
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    if config.dma_memory_backend != "curve" or config.dma_memory_params != {"curves": "ee290sim_vcs_probe.json"}:
        raise ValueError("selected memory backend differs from pinned VCS curve")
    curve_path = args.model_root / "npu_model/configs/memory_curves/ee290sim_vcs_probe.json"
    curve = json.loads(curve_path.read_text())
    if curve["accessBytes"] != config.dma_beat_bytes:
        raise ValueError("memory curve beat size differs from selected hardware")
    torch.set_num_threads(1)
    before = 64
    after = 64
    output_bytes = 2048
    base = min(*input_addresses, output_address) - before
    end = (
        max(input_addresses[0] + len(activation), input_addresses[1] + len(weight), output_address + output_bytes)
        + after
    )
    guard = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    for address, payload in zip(input_addresses, (activation, weight), strict=True):
        guard[address - base : address - base + len(payload)] = payload
    output_offset = output_address - base
    results = []
    for iteration in range(args.warmup + args.repetitions):
        logger = Logger(LoggerConfig(filename=os.devnull))
        core = Core(config, logger)
        try:
            core.load_program(InstantiableProgram(instructions))
            core.arch_state.vmem.fill_(0xCD)
            core.arch_state.write_dram(base, torch.frombuffer(guard, dtype=torch.uint8))
            state = core.arch_state
            core.ifu.reset()
            core._reset_s1()
            state.pc = state.npc = state.execute_pc = 0
            state.redirect_requested = state.in_delay_slot = False
            state.current_uop = None
            state.base = 0
            state.halt_reason = None
            state._csr_values[0xC03] = 0
            state.halted = False
            dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
            if not isinstance(dma.backend, CurveMemoryBackend):
                raise ValueError("Core instantiated another memory backend")
            start_port_cycles = dma.backend.port_cycles
            traffic = Counter()
            issued = Counter()
            while not core.is_finished() and core.cycle_count < args.max_cycles:
                core.tick()
                uop = core.issued_uop
                if uop is not None:
                    issued[uop.insn.exu, uop.insn.mnemonic] += 1
                beat = dma.last_cycle.a
                if beat is not None:
                    _, address, is_store = beat
                    if is_store:
                        if not output_address <= address < output_address + output_bytes:
                            raise ValueError("DMA store outside declared output")
                        traffic["store"] += config.dma_beat_bytes
                    elif input_addresses[0] <= address < input_addresses[0] + len(activation):
                        traffic["activation_load"] += config.dma_beat_bytes
                    elif input_addresses[1] <= address < input_addresses[1] + len(weight):
                        traffic["weight_load"] += config.dma_beat_bytes
                    else:
                        raise ValueError("DMA load outside declared inputs")
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError("MXU1 continuation did not halt and drain")
            unit_busy = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            if any(value < 0 or value > core.cycle_count for value in unit_busy.values()):
                raise ValueError("unit busy counter exceeds launch duration")
            core.stop()
            observed = bytes(core.arch_state.read_dram(base, len(guard)).numpy().tobytes())
            if (
                observed[:output_offset] != guard[:output_offset]
                or observed[output_offset + output_bytes :] != guard[output_offset + output_bytes :]
            ):
                raise ValueError("MXU1 program changed inputs or surrounding memory")
            output = observed[output_offset : output_offset + output_bytes]
            port_cycles_delta = dma.backend.port_cycles - start_port_cycles
            charges = resource_bound(
                issued,
                dma,
                config,
                (traffic["activation_load"] + traffic["weight_load"]) // config.dma_beat_bytes,
                traffic["store"] // config.dma_beat_bytes,
                port_cycles_delta,
            )
            sample = {
                "device_cycles": core.cycle_count,
                "unit_busy_cycles": unit_busy,
                "unit_busy_fraction": {name: busy / core.cycle_count for name, busy in unit_busy.items()},
                "dma_bytes_by_operand": dict(traffic),
                "dram_port_cycles": port_cycles_delta,
                "resource_charges": charges,
                "resource_bound_utilization": max(charges.values()) / core.cycle_count,
                f"useful_{output_prefix}_peak_fraction": (2 * 32 * 32 * reduction_k)
                / (core.cycle_count * (2 * 32 * 32)),
                "issued_instructions": issued.total(),
                "output_sha256": digest(output),
                "output_metrics": (
                    metrics_fn(output, m_start, n_start)
                    if metrics_fn is not None
                    else output_metrics(output, args.operands, m_start, n_start)
                ),
            }
            if iteration >= args.warmup:
                results.append(sample)
                (args.out / f"{output_prefix}-sample-{iteration - args.warmup:02d}.bin").write_bytes(output)
        finally:
            core.close()
            logger.close()
    if len({sample["output_sha256"] for sample in results}) != 1:
        raise ValueError("repeated MXU1 outputs differ")
    if len({sample["device_cycles"] for sample in results}) != 1:
        raise ValueError("repeated MXU1 cycles differ")
    return {
        "model_revision": identity["revision"],
        "model_source_tree": identity.get("source_tree"),
        "memory_contract": {
            "backend": "CurveMemoryBackend",
            "curve_sha256": digest(curve_path.read_bytes()),
            "numerics": "rtl",
            "dma_beat_bytes": config.dma_beat_bytes,
        },
        "warmup": args.warmup,
        "samples": results,
        "output_repeatability": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--mxu0-first-panel-output", type=Path, required=True)
    parser.add_argument("--mxu0-compiled", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=1500000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.warmup < 0 or args.repetitions < 2:
        parser.error("fresh output directory required")
    args.out.mkdir(parents=True)
    mlir, assembly = program()
    (args.out / "mxu1-patch-tile.mlir").write_text(mlir)
    (args.out / "mxu1-patch-tile.S").write_text(assembly)
    run_checked([str(args.atlas_bin / "atlas-opt"), "--verify-atlas-timing", "-"], input_text=mlir)
    program_json = json.loads(run_checked([str(args.atlas_bin / "atlas-emit"), "--program-json", "-"], input_text=mlir))
    binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in program_json["instructions"])
    sys.path.insert(0, str(args.atlas_source))
    sys.path.insert(0, str(args.model_root))
    from npu_model.configs import isa_definition as isa
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    emitted = tuple(row["word_u32"] for row in program_json["instructions"])
    reencoded = tuple(insn.to_bytecode() for insn in instructions)
    if emitted != reencoded:
        raise ValueError("atlas-emit words differ from pinned npu_model encoding")
    activation, weight, operand_info = tile_operands(args.operands)
    mxu0_binary, mxu0_inputs, mxu0_output_address = check_mxu0_tile_compiler(args, activation, weight)
    (args.out / "program.bin").write_bytes(binary)
    (args.out / "mxu0-program.bin").write_bytes(mxu0_binary)
    for name in ("manifest.json", "source-request.json", "execution_plan.json"):
        (args.out / ("mxu0-" + name)).write_bytes((args.mxu0_compiled / name).read_bytes())
    (args.out / "activation-tiles.bin").write_bytes(activation)
    (args.out / "weight-tiles.bin").write_bytes(weight)
    import numpy as np

    for name, original in (
        ("source-tile-f32.bin", "source-output-f32.bin"),
        ("format-tile-f32.bin", "format-output-f32.bin"),
    ):
        full = np.frombuffer((args.operands / original).read_bytes(), dtype="<f4").reshape(256, 1152)
        (args.out / name).write_bytes(full[:32, :32].tobytes())
    (args.out / "bias-tile-f32.bin").write_bytes((args.operands / "bias-f32.bin").read_bytes()[: 32 * 4])
    measured = measure_candidate(
        args,
        binary,
        activation,
        weight,
        input_addresses=(BASE, BASE + K_TILES * TILE_BYTES),
        output_address=BASE + 2 * K_TILES * TILE_BYTES,
        output_prefix="mxu1",
    )
    mxu0_measured = measure_candidate(
        args,
        mxu0_binary,
        activation,
        weight,
        input_addresses=mxu0_inputs,
        output_address=mxu0_output_address,
        output_prefix="mxu0",
    )
    mxu0_output = args.mxu0_first_panel_output.read_bytes()
    if len(mxu0_output) != 128 * 192 * 2:
        raise ValueError("MXU0 first-panel output size differs")
    if digest(mxu0_output[:2048]) != mxu0_measured["samples"][0]["output_sha256"]:
        raise ValueError("native one-tile MXU0 output differs from the full patch panel's first tile")
    mxu0_metrics = output_metrics(mxu0_output[:2048], args.operands)
    report = {
        "schema": "merlin.atlas_pi05_patch_mxu1_continuation_probe.v1",
        "scope": "one real 32x32 patch matrix output tile; hand-scheduled diagnostic, not semantic selection",
        "k_tiles": K_TILES,
        "padded_k": K_TILES * 32,
        "source_k": 588,
        "program_sha256": digest(binary),
        "program_words": len(emitted),
        "npu_model_words_equal": True,
        "atlas_rtl_revision": program_json["selected_rtl_revision"],
        "operand_manifest_sha256": operand_info["manifest_sha256"],
        "activation_tiles_sha256": digest(activation),
        "weight_tiles_sha256": digest(weight),
        "compiled_timing_checked": True,
        "model_measured": True,
        "rtl_measured": False,
        "mxu0_first_output_tile_sha256": digest(mxu0_output[:2048]),
        "mxu0_first_output_tile_metrics": mxu0_metrics,
        "mxu0_same_tile_program_sha256": digest(mxu0_binary),
        "mxu0_compiler_manifest_sha256": digest((args.mxu0_compiled / "manifest.json").read_bytes()),
        "mxu1_dram_layout": {
            "activation_address": BASE,
            "weight_address": BASE + K_TILES * TILE_BYTES,
            "output_address": BASE + 2 * K_TILES * TILE_BYTES,
        },
        "mxu0_dram_layout": {
            "activation_address": mxu0_inputs[0],
            "weight_address": mxu0_inputs[1],
            "output_address": mxu0_output_address,
        },
        "same_physical_e4m3_input_bytes": True,
        "mxu0_same_tile_model": mxu0_measured,
        **measured,
    }
    report["replay_files_sha256"] = {
        name: digest((args.out / name).read_bytes())
        for name in (
            "mxu1-patch-tile.mlir",
            "mxu1-patch-tile.S",
            "program.bin",
            "mxu0-program.bin",
            "mxu0-manifest.json",
            "mxu0-source-request.json",
            "mxu0-execution_plan.json",
            "activation-tiles.bin",
            "weight-tiles.bin",
            "source-tile-f32.bin",
            "format-tile-f32.bin",
            "bias-tile-f32.bin",
            "mxu1-sample-00.bin",
            "mxu1-sample-01.bin",
            "mxu0-sample-00.bin",
            "mxu0-sample-01.bin",
        )
    }
    (args.out / "probe.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
