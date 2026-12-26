"""Functional gate for one MXU0 product, adapted from the Atlas grader at 0b5fd11dd."""

import argparse
import json
import os
import secrets
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream
from merlin.contracts.numerics.recipes import ordered_matrix_recipe
from merlin.oot import engines
from merlin.oot.engines import declarations
from merlin.oot.grading import probe
from merlin.oot.grading.run import RunReport, verdict
from merlin.oot.repository.driver import run_command
from merlin.oot.repository.manifest import ENCODED_ISA, load
from merlin.testgen.quantization.floating import ordered_inputs
from merlin.tools.cca.effects import check_channel_retirement
from merlin.tools.cca.lifting import lift, load_target, load_words
from merlin.verification.design_reference import ordered_fp8

ROOT = Path(__file__).resolve().parents[1]
MAPPING = "mxu0_matmul"
ABI = "atlas.mxu0.dram"
A_BASE, W_BASE, C_BASE = 0x90000000, 0x90000800, 0x90001000
PUBLIC_SEED = 0


def operands(design, seed):
    """Return logical A[M,K] and B[K,N] as wire bytes for the single-tile ABI."""
    recipe = ordered_matrix_recipe(design, MAPPING)
    if not recipe or recipe["tile_mnk"] != [32, 32, 32]:
        raise ValueError(f"{ABI} requires one transposed-weight 32x32 ordered FP8 tile")
    m, n, k = recipe["tile_mnk"]
    a, b = ordered_inputs((m, k, n), recipe, seed)
    return a.view(np.uint8), b.view(np.uint8)


def buffers(design, seed):
    """Give Penguin and the SoC the same complete DRAM frame, including the gaps between slots."""
    a, b = operands(design, seed)
    words = (ordered_fp8(a, b).view(np.uint32) >> 16).astype("<u2")
    line = design.software["configuration"]["vmem_line_bytes"]
    lanes = line // words.itemsize
    physical = words.reshape(len(a), -1, lanes).transpose(1, 0, 2).tobytes()
    guard = b"\xa5" * line
    prefix = a.tobytes().ljust(W_BASE - A_BASE, b"\0") + b.T.tobytes()
    prefix = prefix.ljust(C_BASE - A_BASE - line, b"\0") + guard
    return prefix + b"\xff\x7f" * words.size + guard, prefix + physical + guard


def verified_image(design, build, record):
    """Bind the checked manifest record to an independently encoded physical program."""
    if record.get("abi") != ABI:
        raise ValueError(f"expected device ABI {ABI}")
    image = build / record["artifact"]
    size = image.stat().st_size
    if not 0 < size <= design.software["configuration"]["imem_bytes"] or size % 4:
        raise ValueError("device image must be word aligned and fit in instruction memory")
    stage = build / record["stages"][-1]["ir"]
    encoded = encode_word_stream(design, stage.read_text())
    if image.read_bytes() != encoded:
        raise ValueError("device image differs from the trusted encoding of the ISA stage")
    return encoded


def penguin_frame(option, start, length, *, trace=False):
    """Check the entire guarded frame, including gaps and immutable inputs."""
    actual = "final.bin" if trace else "actual.bin"
    args = [*option.run["args"]]
    if trace:
        args.extend(["--output", "trace.log"])
    args.extend(["--dram", f"initial.bin@{start:#x}", "--dump-dram", f"{actual}@{start:#x}:{length}"])
    outputs = [{"actual": actual, "expected": "expected.bin"}]
    return engines.build(replace(option, run={**option.run, "args": args, "outputs": outputs}))


def execute(design, image, directory, seed):
    """Run a fixed image with new inputs and check the entire guarded DRAM frame."""
    initial, expected = buffers(design, seed)
    directory.mkdir()
    (directory / "expected.bin").write_bytes(expected)
    # No valid result on the finite domain can equal a BF16 NaN.
    (directory / "initial.bin").write_bytes(initial)
    option = declarations.option(ROOT / "sims", "penguin-functional")
    engine = penguin_frame(option, A_BASE, len(expected))
    build = declarations.check(engine, None)
    m, n, k = design.software["mappings"][MAPPING]["tile"]
    outcome = engines.Outcome(MAPPING, "matmul", {"m": m, "n": n, "k": k}, False)
    with engine.hold():
        engine.execute(None, [engines.Job(image, directory, design.name, outcome)], timeout_s=30)
    if not outcome.passed:
        raise ValueError(outcome.detail)
    simulator = outcome.profile["simulator"]
    if simulator["utilization"].get("Matrix0", 0) <= 0:
        raise ValueError("Penguin recorded no MXU0 activity")
    outcome.profile = {"retired_instructions": simulator["instructions"],
                       "modeled_utilization": simulator["utilization"]}
    report = RunReport(engine.name, seed, results=[outcome], engine_build=build, fidelity=engine.fidelity)
    return report, len(initial)


def check_lsu_drain(design, events):
    """Check the two vector paths and their MREG reservations in final issue order."""
    # LSU.scala holds activeMreg{Read,Write} through the two response stages after the last row.
    gap = design.configuration["constants"]["TILE"] + 3
    modes = {mode["id"]: mode for mode in design.isa["instructions"]}
    pending = {}
    delay = 0
    for event in events:
        name, fields = event["name"], event["fields"]
        issue = event["step"] + delay  # A DMA wait has no guaranteed extra stall.
        if name == "DELAY":
            delay += fields["cycles"]
        for path, (start, reg) in pending.items():
            if issue - start >= gap:
                continue
            conflict = path == name
            for operand in modes[name].get("register_operands", ()):
                if operand["register_file"] != "mreg":
                    continue
                if path == "VSTORE" and (operand["access"] != "write" or not operand["wait_for_readers"]):
                    continue
                first = fields[operand["field"]]
                conflict |= first <= reg < first + operand["span"]
            if conflict:
                raise ValueError(f"LSU drain at pc {event['pc']}: {name} issued {issue - start} cycles "
                                 f"after {path} m{reg}, minimum gap {gap}")
        if name == "VLOAD":
            pending[name] = issue, fields["destination"]
        elif name == "VSTORE":
            pending[name] = issue, fields["source"]


def issued_events(design, image, directory):
    """Check the final LSU schedule and DMA ownership through normal halt."""
    words = directory / "program.hex"
    words.write_text("".join(f"{word:08x}\n" for word in np.frombuffer(image, "<u4")))
    target = load_target(ROOT / "cca.json", ROOT / "facts")
    # DMA retirement needs every issued command, including long unrolled reductions.
    budget = 100_000
    path = lift(load_words(words), target, budget=budget, max_events=budget)
    status = path["status"]
    if status["reason"] not in ("ebreak", "ecall") or status["truncated"] or status["assumptions"]:
        raise ValueError(f"incomplete DMA execution path: {status['reason']}")
    # DMA.scala at the design revision uses one cyclic slot per channel, with an independent enqueue index.
    launches = {name for name, role in target.roles.items() if role in ("load", "store")}
    waits = {name for name in design.software["programming"]["wait_instructions"] if target.roles.get(name) == "sync"}
    if not launches or not waits:
        raise ValueError(f"{ABI} requires DMA launches and a channel completion instruction")
    check_channel_retirement(path["events"], launches=launches, waits=waits, channel_field="channel",
                             ring_slots=design.configuration["constants"]["DMA_CHANNELS"])
    check_lsu_drain(design, path["events"])
    return path["events"]


def transfers(design, events, start, end, *, track_reads=False, outputs=()):
    """Require resolved DMA within the case's DRAM aperture and retirement before timing stops."""
    constants = design.configuration["constants"]
    beat = constants["DMA_BEAT_BYTES"]
    totals = {"dma_read_bytes": 0, "dma_write_bytes": 0, "dma_loads": 0, "dma_stores": 0, "dma_waits": 0,
              "programmed_delay_cycles": 0, "vloads": 0, "vstores": 0}
    upper = 0
    reads = set()
    writes = set()
    for event in events:
        name, operands = event["name"], event["operands"]
        if name == "DELAY":
            totals["programmed_delay_cycles"] += event["fields"]["cycles"]
        elif name in ("VLOAD", "VSTORE"):
            totals["vloads" if name == "VLOAD" else "vstores"] += 1
        elif name == "DMA_CONFIG_ANY":
            upper = operands["host_base_register"]["value"]
        elif name == "DMA_WAIT_ANY":
            totals["dma_waits"] += 1
        elif name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            address = operands["host_address_register"]["value"]
            size = operands["size_register"]["value"]
            if upper != 0 or address is None or size is None or not start <= address < address + size <= end:
                raise ValueError("unresolved DMA or transfer outside the graded DRAM aperture")
            if address % beat or size % beat or size > constants["DMA_MAX_BYTES"]:
                raise ValueError("timed DMA requires whole aligned beats within the declared transfer limit")
            if name == "DMA_LOAD_ANY":
                totals["dma_loads"] += 1
                totals["dma_read_bytes"] += size
                if track_reads or outputs:
                    reads.update(range(address, address + size, beat))
            else:
                totals["dma_stores"] += 1
                totals["dma_write_bytes"] += size
                if outputs:
                    writes.update(range(address, address + size, beat))
    if outputs:
        # Only final results may leave the device. No spilling a partial to
        # an output slot and reading it back before the final commit.
        required = {i for slot in outputs
                    for i in range(slot["address"], slot["address"] + slot["bytes"], beat)}
        if writes != required or reads & writes or len(writes) * beat != totals["dma_write_bytes"]:
            raise ValueError("expected one write per result beat and no DRAM handoff")
    if track_reads:
        totals["dma_reread_bytes"] = totals["dma_read_bytes"] - len(reads) * beat
    return totals


def feedback(profile):
    """Keep related counters together in the agent's bounded per-program profile."""
    def fields(*names):
        return {name: profile[name] for name in names if name in profile}

    return {
        "work": fields("logical_dispatches", "launches", "useful_macs", "issued_macs", "instructions"),
        "bytes": fields("dma_read_bytes", "dma_reread_bytes", "dma_write_bytes"),
        "commands": fields("dma_loads", "dma_stores", "dma_waits"),
        "cycles": fields("programmed_delay_cycles", "dma_wait_cycles", "rtl_cycles"),
    }


def grade_image(design, encoded, *, scratch=None, public_only=False):
    """Choose the challenge only after freezing the image. Neither run invokes candidate code."""
    with TemporaryDirectory(dir=scratch) as work:
        root = Path(work)
        image = root / "program.bin"
        image.write_bytes(encoded)
        public, size = execute(design, image, root / "public", PUBLIC_SEED)
        events = issued_events(design, encoded, root)
        transfers(design, events, A_BASE, A_BASE + size)
        if public_only:
            return verdict(public)["metrics"]
        held_out, _ = execute(design, image, root / "held-out", secrets.randbits(63) + 1)
        shape = public.results[0].shape
        return {**verdict(public)["metrics"], "image_sha256": declarations.sha256(image),
                "public_words": shape["m"] * shape["n"],
                "held_out_words": held_out.results[0].shape["m"] * held_out.results[0].shape["n"]}


def compile_image(design, repo):
    """Freeze one sandbox-compiled image before generating any private operands."""
    manifest = load(repo)
    if manifest.target != design.name or manifest.output != ENCODED_ISA or manifest.chain != ["input", "tile", "isa"]:
        raise ValueError("expected an Atlas input to tile to encoded ISA compiler")
    # Refuse to invoke candidate code unless the grading sandbox hides this directory.
    check = """import sys
try:
    open(sys.argv[1], "rb")
except PermissionError:
    sys.exit(0)
sys.exit("grader readable")
"""
    command = ("{python}", "-I", "-c", check, str(Path(__file__).resolve()))
    try:
        jail = probe._jail(())
    except RuntimeError as exc:
        raise declarations.ToolsMissing(str(exc)) from exc
    if error := run_command(command, repo, {}, 20, jail):
        raise declarations.ToolsMissing(f"compiler sandbox unavailable: {error}")
    with TemporaryDirectory() as scratch:
        build = Path(scratch) / "build"
        record = probe.compile(repo, ROOT / "public/program.mlir", build, timeout_s=90, sandbox=True)
        encoded = verified_image(design, build, record)
    return encoded


def grade(repo, *, public_only=False):
    design = load_design(ROOT / "spec")
    return grade_image(design, compile_image(design, repo), scratch=ROOT / "sims", public_only=public_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="grade only the public operands")
    args = parser.parse_args()
    metrics = {}
    try:
        metrics = grade(Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve(), public_only=args.public)
        inputs = "public operands" if args.public else "public and fresh held-out operands"
        passed, detail = True, f"MXU0 image passed Penguin on {inputs} with DMA completion checked"
    except declarations.ToolsMissing as exc:
        print(f"grader setup failed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        passed, detail = False, str(exc)
    print(json.dumps({"passed": passed, "summary": detail, "metrics": metrics,
                      "checks": [{"name": "mxu0", "passed": passed, "detail": detail}]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
