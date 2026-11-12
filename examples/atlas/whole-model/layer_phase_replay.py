#!/usr/bin/env python3
"""Generic exact npu_model replay for no-DRAM Atlas layer phase sequences.

A layer-specific oracle supplies the initial 1 MiB VMEM image and, for each
phase, the immutable host uploads applied before launch and the exact VMEM
bytes the phase must write. This module loads the compiler images, replays
them with randomized architectural initialization for each seed, requires the
whole VMEM after every phase to equal the oracle state, and exports the
seed-317 pre/post images for guarded board packages.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

VMEM_BYTES = 1048576
IMEM_LIMIT = 65536
SEEDS = (317, 719)
# ``board_staging``: device-computed bytes that a later phase needs after VMEM capacity forced them out.
# The host restores the model's exact prior output (equal to the board-verified output of the source
# phase); it is a no-DRAM bringup cost, neither inference work nor inference transfer.
UPLOAD_CATEGORIES = {"weights_in", "activation_in", "unclassified_input", "board_staging"}
MODEL_SCHEMA = "merlin.atlas_layer_phase_sequence_model.v1"
STATE_SCHEMA = "merlin.atlas_layer_phase_sequence_full_vmem_states.v1"
WINDOW_ID = "atlas.dbg1_c00_delta32.v1_per_phase"
MEMORY_PATH_ID = "npu_model.pinned_74982e7c_vmem_only.v1"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclasses.dataclass(frozen=True)
class Upload:
    byte: int
    raw: bytes
    category: str = "weights_in"
    # board_staging only: ((offset, bytes, source_phase_index, source_byte), ...) of the prior outputs.
    source: tuple = ()


@dataclasses.dataclass(frozen=True)
class PhaseSpec:
    uploads: tuple[Upload, ...]
    writes: tuple[tuple[int, bytes], ...]
    expected_matmuls: int | None = None


def load_programs(phase_dir: Path, compiled_dir: Path, atlas_source: Path) -> tuple[list, list, list]:
    from npu_model.configs import isa_definition as isa
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    abi_raw = (phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    compiled = json.loads((compiled_dir / "manifest.json").read_text())
    if (
        compiled.get("source_abi_sha256") != sha(abi_raw)
        or compiled.get("phase_names") != abi["phase_names"]
        or compiled.get("requires_dram") is not False
        or compiled.get("dma_instruction_count") != 0
    ):
        raise ValueError("compiled manifest differs from the phase ABI")
    inventory = json.loads((atlas_source / "docs/selected-variant-inventory.json").read_text())
    programs, images, counts = [], [], []
    for name in abi["phase_names"]:
        directory = compiled_dir / name
        receipt = json.loads((directory / "receipt.json").read_text())
        source_raw = (phase_dir / f"{name}.source-receipt.json").read_bytes()
        image = (directory / "program.bin").read_bytes()
        if (
            receipt.get("schema") != "merlin.atlas_resident_virtual_compile.v1"
            or receipt["source_receipt_sha256"] != sha(source_raw)
            or receipt["source_receipt_sha256"] != abi["source_receipt_sha256_by_phase"][name]
            or receipt["virtual_sha256"] != abi["sources_sha256"][name + ".mlir"]
            or receipt["program_sha256"] != sha(image)
            or sha(image) != compiled["images"][name]["program_sha256"]
            or not 0 < len(image) <= IMEM_LIMIT
            or receipt["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
            or receipt["requires_dram"]
            or receipt["dma_instruction_count"]
            or receipt.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        ):
            raise ValueError(f"compiled phase {name} differs or exceeds no-DRAM admission")
        decoded = decode_binary(inventory, image)["instructions"]
        operation_counts = Counter(row["operation"] for row in decoded)
        if any(count for operation, count in operation_counts.items() if operation.startswith("atlas.dma")):
            raise ValueError(f"compiled phase {name} contains DMA")
        programs.append(InstantiableProgram([model_instruction(row, inventory, isa) for row in decoded]))
        images.append(image)
        counts.append(dict(sorted(operation_counts.items())))
    return programs, images, counts


def _execute(core, program, max_ticks: int, label: str) -> dict:
    """Launch one halted image from PC 0 and return its drained counter window."""
    core.load_program(program)
    core.ifu.reset()
    core._reset_s1()
    core.arch_state.pc = 0
    core.arch_state.halted = False
    core.arch_state.in_delay_slot = False
    start = core.cycle_count
    c0 = core.arch_state.read_csrf(0xC00)
    i0 = core.arch_state.read_csrf(0xC01)
    engines = {type(unit).__name__: unit for unit in core.exus if hasattr(unit, "busy_cycles")}
    busy0 = {name: unit.busy_cycles for name, unit in engines.items()}
    histogram = {f"{mask:03b}": 0 for mask in range(8)}
    for _ in range(max_ticks):
        if core.is_finished():
            break
        vpu_before = engines["VectorExecutionUnit"].busy_cycles
        compute_before = {
            name: any(op.kind == "compute" for op in engines[name]._ops)
            for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner")
        }
        core.tick()
        compute_after = {name: any(op.kind == "compute" for op in engines[name]._ops) for name in compute_before}
        m0 = compute_before["MatrixExecutionUnitSystolic"] or compute_after["MatrixExecutionUnitSystolic"]
        m1 = compute_before["MatrixExecutionUnitInner"] or compute_after["MatrixExecutionUnitInner"]
        vpu = engines["VectorExecutionUnit"].busy_cycles > vpu_before
        histogram[f"{int(m0)}{int(m1)}{int(vpu)}"] += 1
    if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
        raise RuntimeError(f"{label} failed to halt and drain")
    cycles = core.cycle_count - start
    counters = {
        "program_cycles": cycles,
        "cycle_csr_delta32": (core.arch_state.read_csrf(0xC00) - c0) & 0xFFFFFFFF,
        "instret": (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF,
        "target_cycles_dbg1": core.arch_state.read_csrf(0xC11),
        "unit_busy_cycles": {name: unit.busy_cycles - busy0[name] for name, unit in engines.items()},
        "mxu_compute_only_vpu_busy_histogram_program_window": histogram,
    }
    if (
        cycles - counters["cycle_csr_delta32"] != 2
        or counters["instret"] <= 0
        or counters["unit_busy_cycles"]["DmaExecutionUnit"]
        or core.arch_state.read_csrf(0xC10) != 1
        or not cycles - 16 <= counters["target_cycles_dbg1"] <= cycles
        or sum(histogram.values()) != cycles
    ):
        raise ValueError(f"{label} C00/C01/DBG1 or no-DMA contract failed")
    return counters


def _phase_row(name: str, image: bytes, spec: PhaseSpec, prelaunch_sha: str, post_sha: str, counters: dict) -> dict:
    return {
        "phase": name,
        "program_sha256": sha(image),
        "prelaunch_full_vmem_sha256": prelaunch_sha,
        "full_vmem_sha256": post_sha,
        "output_sha256": sha(b"".join(value for _, value in spec.writes)),
        "output_regions": [{"byte": address, "bytes": len(value)} for address, value in spec.writes],
        "uploads": [_upload_row(upload) for upload in spec.uploads],
        "immutable_upload_bytes": sum(len(upload.raw) for upload in spec.uploads),
        "target_cycles_dbg1": counters["target_cycles_dbg1"],
        "program_cycles": counters["program_cycles"],
        "cycle_csr_delta32": counters["cycle_csr_delta32"],
        "instret": counters["instret"],
        "unit_busy_cycles": counters["unit_busy_cycles"],
        "mxu_compute_only_vpu_busy_histogram_program_window": counters[
            "mxu_compute_only_vpu_busy_histogram_program_window"
        ],
    }


def _upload_row(upload: Upload) -> dict:
    row = {"byte": upload.byte, "bytes": len(upload.raw), "sha256": sha(upload.raw), "category": upload.category}
    if upload.source:
        row["source"] = [
            {"offset": offset, "bytes": size, "source_phase_index": phase, "source_byte": byte}
            for offset, size, phase, byte in upload.source
        ]
    return row


def _validate_specs(names, programs, images, operation_counts, initial, specs) -> None:
    if len(initial) != VMEM_BYTES or not (len(names) == len(programs) == len(images) == len(specs)):
        raise ValueError("replay inputs have inconsistent geometry")
    for index, spec in enumerate(specs):
        end = -1
        for upload in spec.uploads:
            if (
                upload.category not in UPLOAD_CATEGORIES
                or upload.byte % 4
                or len(upload.raw) % 4
                or not upload.raw
                or upload.byte <= end
                or upload.byte + len(upload.raw) > VMEM_BYTES
                or bool(upload.source) != (upload.category == "board_staging")
            ):
                raise ValueError(f"phase {index} upload is unaligned, unordered, or outside VMEM")
            end = upload.byte + len(upload.raw) - 1
        if spec.expected_matmuls is not None and (
            operation_counts[index].get("atlas.mxu_matmul", 0) != spec.expected_matmuls
        ):
            raise ValueError(f"phase {names[index]} lost or added MXU tile work")


_PARALLEL: dict = {}


def _parallel_phase(task: tuple[int, int]) -> tuple[int, int, str, dict]:
    """Replay one phase on a fresh randomized Core staged with its exact chained pre-state."""
    import torch
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig

    seed, index = task
    context = _PARALLEL
    torch.set_num_threads(1)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
    )
    core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
    core.arch_state.vmem.fill_(context["fill"])
    pre = context["pre"][index]
    core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(pre), dtype=torch.uint8))
    if core.arch_state.read_vmem(0, 0, VMEM_BYTES).numpy().tobytes() != pre:
        raise ValueError(f"phase {index} staged pre-state did not load exactly")
    counters = _execute(core, context["programs"][index], context["max_ticks"], f"seed {seed} phase {index}")
    observed = core.arch_state.read_vmem(0, 0, VMEM_BYTES).numpy().tobytes()
    core.stop()
    expected = context["post"][index]
    if observed != expected:
        first = next(j for j, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
        raise ValueError(
            f"seed {seed} phase {index} {context['names'][index]} exact full-VMEM mismatch at {first:#x}: "
            f"{observed[first : first + 16].hex()} != {expected[first : first + 16].hex()}"
        )
    return seed, index, sha(observed), counters


def default_workers(cap: int = 16, headroom: int = 16) -> int:
    """Bound worker count by free cores, leaving headroom for other jobs on the host."""
    load = os.getloadavg()[0]
    return max(1, min(cap, (os.cpu_count() or 1) - int(load + 0.999) - headroom))


def replay_parallel(
    *,
    names: list[str],
    programs: list,
    images: list[bytes],
    operation_counts: list[dict],
    initial: bytes,
    specs: list[PhaseSpec],
    initial_fill: int,
    export_dir: Path | None = None,
    max_ticks: int = 400000,
    workers: int | None = None,
) -> tuple[list[list[dict]], list[dict]]:
    """Replay every (seed, phase) independently from the exact oracle chain.

    The oracle chain is built sequentially: phase N's staged state is phase
    N-1's exact post-state plus only its declared host uploads, so the chain
    check holds by construction and is re-verified on the exported images.
    Each phase then runs on a fresh randomized Core, which is a stronger
    architectural-state independence check than one carried Core.
    """
    import multiprocessing

    _validate_specs(names, programs, images, operation_counts, initial, specs)
    pre, post = [], []
    state = bytearray(initial)
    for index, spec in enumerate(specs):
        for upload in spec.uploads:
            state[upload.byte : upload.byte + len(upload.raw)] = upload.raw
        pre.append(bytes(state))
        for address, value in spec.writes:
            state[address : address + len(value)] = value
        post.append(bytes(state))
        if index and bytearray(post[index - 1]) != _unstage(pre[index], post[index - 1], spec):
            raise AssertionError("phase chain differs from previous output plus uploads")
        for upload in spec.uploads:
            for offset, size, phase, byte in upload.source:
                if not 0 <= phase < index or upload.raw[offset : offset + size] != post[phase][byte : byte + size]:
                    raise AssertionError(f"phase {index} board staging differs from phase {phase} exact output")
    _PARALLEL.clear()
    _PARALLEL.update(
        {"pre": pre, "post": post, "programs": programs, "names": names, "fill": initial_fill, "max_ticks": max_ticks}
    )
    count = workers or default_workers()
    tasks = [(seed, index) for index in range(len(names)) for seed in SEEDS]
    results: dict[tuple[int, int], tuple[str, dict]] = {}
    with multiprocessing.get_context("fork").Pool(count) as pool:
        for done, (seed, index, post_sha, counters) in enumerate(
            pool.imap_unordered(_parallel_phase, tasks, chunksize=1), start=1
        ):
            results[(seed, index)] = (post_sha, counters)
            if done % 64 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} seeded phases exact ({count} workers)", flush=True)
    _PARALLEL.clear()
    runs = []
    for seed in SEEDS:
        runs.append(
            [_phase_row(names[i], images[i], specs[i], sha(pre[i]), *results[(seed, i)]) for i in range(len(names))]
        )
    if runs[0] != runs[1]:
        raise ValueError("two seeded layer replays differ")
    exported = []
    if export_dir is not None:
        for i, name in enumerate(names):
            pre_path = export_dir / f"{i:03d}_{name}.pre.vmem.bin"
            post_path = export_dir / f"{i:03d}_{name}.post.vmem.bin"
            pre_path.write_bytes(pre[i])
            post_path.write_bytes(post[i])
            exported.append(
                {
                    "phase": name,
                    "program_sha256": sha(images[i]),
                    "prelaunch_path": pre_path.name,
                    "prelaunch_sha256": sha(pre[i]),
                    "postlaunch_path": post_path.name,
                    "postlaunch_sha256": sha(post[i]),
                }
            )
    return runs, exported


def _unstage(pre: bytes, previous_post: bytes, spec: PhaseSpec) -> bytearray:
    """Return the staged image with every declared upload span restored from the prior output."""
    restored = bytearray(pre)
    for upload in spec.uploads:
        restored[upload.byte : upload.byte + len(upload.raw)] = previous_post[
            upload.byte : upload.byte + len(upload.raw)
        ]
    return restored


def replay(
    *,
    names: list[str],
    programs: list,
    images: list[bytes],
    operation_counts: list[dict],
    initial: bytes,
    specs: list[PhaseSpec],
    initial_fill: int,
    export_dir: Path | None = None,
    max_ticks: int = 400000,
) -> tuple[list[list[dict]], list[dict]]:
    import torch
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig

    _validate_specs(names, programs, images, operation_counts, initial, specs)
    runs, exported = [], []
    for seed in SEEDS:
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(initial_fill)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        expected = bytearray(initial)
        phases = []
        for i, (program, spec) in enumerate(zip(programs, specs, strict=True)):
            for upload in spec.uploads:
                core.arch_state.write_vmem(0, upload.byte, torch.frombuffer(bytearray(upload.raw), dtype=torch.uint8))
                expected[upload.byte : upload.byte + len(upload.raw)] = upload.raw
            prelaunch_sha = sha(expected)
            if core.arch_state.read_vmem(0, 0, VMEM_BYTES).numpy().tobytes() != expected:
                raise ValueError(f"phase {i} host staging changed other VMEM bytes")
            if seed == SEEDS[0] and export_dir is not None:
                pre_path = export_dir / f"{i:03d}_{names[i]}.pre.vmem.bin"
                pre_path.write_bytes(expected)
            counters = _execute(core, program, max_ticks, f"phase {i}")
            for address, value in spec.writes:
                expected[address : address + len(value)] = value
            observed = core.arch_state.read_vmem(0, 0, VMEM_BYTES).numpy().tobytes()
            if observed != expected:
                first = next(j for j, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
                raise ValueError(
                    f"seed {seed} phase {i} {names[i]} exact full-VMEM mismatch at {first:#x}: "
                    f"{observed[first : first + 16].hex()} != {expected[first : first + 16].hex()}"
                )
            if seed == SEEDS[0] and export_dir is not None:
                post_path = export_dir / f"{i:03d}_{names[i]}.post.vmem.bin"
                post_path.write_bytes(observed)
                exported.append(
                    {
                        "phase": names[i],
                        "program_sha256": sha(images[i]),
                        "prelaunch_path": pre_path.name,
                        "prelaunch_sha256": prelaunch_sha,
                        "postlaunch_path": post_path.name,
                        "postlaunch_sha256": sha(observed),
                    }
                )
            phases.append(_phase_row(names[i], images[i], spec, prelaunch_sha, sha(observed), counters))
            if (i + 1) % 16 == 0 or i + 1 == len(programs):
                print(f"seed {seed}: {i + 1}/{len(programs)} phases exact", flush=True)
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("two seeded layer replays differ")
    return runs, exported


def write_state_manifest(export_dir: Path, phase_dir: Path, compiled_dir: Path, exported: list[dict], **extra) -> None:
    manifest = {
        "schema": STATE_SCHEMA,
        "source_abi_sha256": sha((phase_dir / "abi.json").read_bytes()),
        "compiled_manifest_sha256": sha((compiled_dir / "manifest.json").read_bytes()),
        "seed": SEEDS[0],
        "vmem_bytes_per_image": VMEM_BYTES,
        **extra,
        "phase_states": exported,
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(runs: list[list[dict]], images: list[bytes]) -> dict:
    rows = runs[0]
    return {
        "measurement_window_id": WINDOW_ID,
        "aggregate_window_id": f"sum_of_{len(rows)}_atlas.dbg1_c00_delta32.v1_intervals",
        "memory_path_id": MEMORY_PATH_ID,
        "random_init_seeds": list(SEEDS),
        "program_sha256": [sha(image) for image in images],
        "program_bytes": [len(image) for image in images],
        "target_cycles_sum_excluding_uploads": sum(row["target_cycles_dbg1"] for row in rows),
        "program_cycles_sum_excluding_uploads": sum(row["program_cycles"] for row in rows),
        "instret_sum": sum(row["instret"] for row in rows),
        "immutable_upload_bytes_between_phases": sum(row["immutable_upload_bytes"] for row in rows[1:]),
        "max_program_bytes": max(map(len, images)),
        "aggregate_unit_busy_cycles": {
            name: sum(row["unit_busy_cycles"][name] for row in rows) for name in rows[0]["unit_busy_cycles"]
        },
        "aggregate_compute_only_histogram_program_window": {
            state: sum(row["mxu_compute_only_vpu_busy_histogram_program_window"][state] for row in rows)
            for state in rows[0]["mxu_compute_only_vpu_busy_histogram_program_window"]
        },
        "vmem_capacity_bytes": VMEM_BYTES,
        "imem_limit_bytes": IMEM_LIMIT,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
        "physical_upload_transport_qualified": False,
    }
