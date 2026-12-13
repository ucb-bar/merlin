"""Compare one verified MXU0 image per compiler on the declared Atlas SoC Verilator."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import grade
import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file
from merlin.contracts import load_design
from merlin.oot import engines
from merlin.oot.grading.run import RunReport, baseline_repo, verdict
from merlin.runtime.toolchain import Tools
from merlin.tools.cca.lifting import lift, load_target, load_words


def transfers(design, image, directory, start, end):
    """Require resolved DMA within the case's DRAM aperture and retirement before timing stops."""
    words = directory / "program.hex"
    words.write_text("".join(f"{word:08x}\n" for word in np.frombuffer(image, "<u4")))
    target = load_target(grade.ROOT / "cca.json", grade.ROOT / "facts")
    path = lift(load_words(words), target, budget=100_000)
    status = path["status"]
    if status["reason"] not in ("ebreak", "ecall") or status["truncated"] or status["assumptions"]:
        raise ValueError(f"incomplete DMA address evidence: {status['reason']}")
    pending = set()
    constants = design.configuration["constants"]
    beat = constants["DMA_BEAT_BYTES"]
    totals = {"dma_read_bytes": 0, "dma_write_bytes": 0, "dma_waits": 0,
              "programmed_delay_cycles": 0, "vloads": 0, "vstores": 0}
    upper = 0
    for event in path["events"]:
        name, operands = event["name"], event["operands"]
        if name == "DELAY":
            totals["programmed_delay_cycles"] += event["fields"]["cycles"]
        elif name in ("VLOAD", "VSTORE"):
            totals["vloads" if name == "VLOAD" else "vstores"] += 1
        elif name == "DMA_CONFIG_ANY":
            upper = operands["host_base_register"]["value"]
        elif name == "DMA_WAIT_ANY":
            pending.discard(event["fields"]["channel"])
            totals["dma_waits"] += 1
        elif name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            address = operands["host_address_register"]["value"]
            size = operands["size_register"]["value"]
            if upper != 0 or address is None or size is None or not start <= address < address + size <= end:
                raise ValueError("unresolved DMA or transfer outside the graded DRAM aperture")
            if address % beat or size % beat or size > constants["DMA_MAX_BYTES"]:
                raise ValueError("timed DMA requires whole aligned beats within the declared transfer limit")
            totals["dma_read_bytes" if name == "DMA_LOAD_ANY" else "dma_write_bytes"] += size
            pending.add(event["fields"]["channel"])
    if pending:
        raise ValueError("DMA completion at halt is unproven for the timed window")
    return totals


def write_case(directory, image, design, seed):
    a, w, start, initial, expected = grade.buffers(design, seed)
    profile = transfers(design, image, directory, min(start, grade.A_BASE, grade.W_BASE), start + len(expected))
    with (directory / "case.h").open("w") as source:
        for name, addr in (("A_START", grade.A_BASE), ("W_START", grade.W_BASE), ("OUTPUT_START", start)):
            print(f"#define {name} {addr:#x}UL", file=source)
        for name, data in (("program", image), ("a_words", a), ("w_words", w), ("initial", initial), ("expected", expected)):
            values = ",".join(hex(int(word)) for word in np.frombuffer(data, "<u4"))
            print(f"static const uint32_t {name}[] = {{{values}}};", file=source)
    return {"cca": profile, "operands_sha256": sha256_bytes(a + w), "guarded_golden_sha256": sha256_bytes(expected)}


def measure(design, image, choice, tools, seed, directory):
    directory.mkdir()
    profile = write_case(directory, image, design, seed)
    host = directory / "mxu0_host.c"
    host.write_bytes(Path(__file__).with_name(host.name).read_bytes())
    elf = directory / "mxu0.elf"
    if error := tools.link([host], elf):
        raise engines.ToolsMissing(f"could not link trusted Atlas measurement harness: {error}")
    m, n, k = design.software["mappings"][grade.MAPPING]["tile"]
    outcome = engines.Outcome(grade.MAPPING, "matmul", {"m": m, "n": n, "k": k}, False)
    engine = choice.engine
    with engine.hold():
        engine.execute(tools, [engines.Job(elf, directory, design.name, outcome)], timeout_s=300)
    if not outcome.passed or not outcome.cycles or outcome.cycles <= 0:
        raise ValueError(f"RTL did not verify the complete timed product: {outcome.detail}")
    outcome.profile.update(profile, image_sha256=sha256_bytes(image), host_elf_sha256=sha256_file(elf))
    return outcome


def evaluate(repo, design, choice, tools, seeds, directory):
    """Compile once and check the same bytes on every operand pair assigned to this tier."""
    directory.mkdir()
    image = grade.compile_image(design, repo)
    grade.grade_image(design, image, scratch=directory)
    report = RunReport.chosen(choice, seeds[-1], [], str(directory))
    for seed in seeds:
        kind = "public" if seed == grade.PUBLIC_SEED else "held-out"
        outcome = measure(design, image, choice, tools, seed, directory / kind)
        if kind == "held-out":
            outcome.program += "/held-out"
        report.results.append(outcome)
    return report


def compare(repo, *, confirm=False, admit=False):
    baseline = None if admit else baseline_repo(None, True)
    if not admit and baseline is None:
        raise engines.ToolsMissing("staged timing requires the functional compiler in MERLIN_BASELINE")
    choice = engines.select("atlas", engine="verilator-atlas", sims=grade.ROOT / "sims")
    if choice.engine.fidelity != "cycle-accurate" or not choice.engine_build["pinned"]:
        raise engines.ToolsMissing("scored Atlas timing requires the pinned cycle-accurate RTL build")
    tools = Tools.find()
    design = load_design(grade.ROOT / "spec")
    seeds = [grade.PUBLIC_SEED]
    if confirm or admit:
        try:
            private = json.loads((grade.ROOT / "grader/held-out.json").read_text())
            seed = private["confirm" if confirm else "admit"]
            if type(seed) is not int or seed <= 0:
                raise ValueError("expected a positive private seed")
            seeds.append(seed)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise engines.ToolsMissing("missing or invalid held-out seed in the prepared Atlas kit") from exc
    # The engine directory is already private to graders, including across concurrently graded arms.
    with TemporaryDirectory(dir=grade.ROOT / "sims") as work:
        root = Path(work)
        if baseline is not None:
            try:
                base = evaluate(baseline, design, choice, tools, seeds, root / "baseline")
            except (ValueError, OSError, RuntimeError) as exc:
                raise engines.ToolsMissing(f"functional baseline cannot qualify this workload on RTL: {exc}") from exc
        current = evaluate(repo, design, choice, tools, seeds, root / "candidate")
    result = verdict(current) if admit else comparison(current, base, confirm=confirm)
    if baseline is not None:
        result["metrics"]["baseline_image_sha256"] = base.results[0].profile["image_sha256"]
    result["metrics"].update(design_sha256=design.sha256,
                             source_sha256=sha256_file(grade.ROOT / "public/program.mlir"),
                             harness_source_sha256=sha256_file(Path(__file__).with_name("mxu0_host.c")),
                             simulator_declaration_sha256=sha256_file(grade.ROOT / "sims/cycle-accurate.json"))
    return result


def comparison(current, baseline, *, confirm):
    if (current.engine != baseline.engine or current.fidelity != "cycle-accurate" or current.fidelity != baseline.fidelity
            or current.seed != baseline.seed or not current.engine_build or not current.engine_build.get("pinned")
            or current.engine_build != baseline.engine_build):
        raise ValueError("paired timing requires the same inputs and pinned RTL build")
    pairs = list(zip(current.results, baseline.results, strict=True))
    for row, base in pairs:
        if (row.program != base.program or row.shape != base.shape or
                any(not row.profile.get(k) or row.profile[k] != base.profile.get(k)
                    for k in ("operands_sha256", "guarded_golden_sha256"))):
            raise ValueError("paired timing requires the same inputs and pinned RTL build")
        if any(r.passed and (r.cycles is None or r.cycles <= 0) for r in (row, base)):
            raise ValueError("paired timing requires positive RTL cycles for each passing program")
    result = verdict(current, baseline)
    if confirm and result["passed"]:
        for row, base in pairs:
            gained = 100 * base.cycles >= 102 * row.cycles
            result["checks"].append({"name": f"{row.program} rtl-gain", "passed": gained,
                                     "detail": f"baseline {base.cycles}, candidate {row.cycles}; require 1.02x"})
            result["passed"] &= gained
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--admit", action="store_true", help="qualify the functional stage winner on RTL")
    modes.add_argument("--confirm", action="store_true", help="require the gain on held-out operands")
    args = parser.parse_args()
    try:
        result = compare(Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve(), confirm=args.confirm, admit=args.admit)
    except engines.ToolsMissing as exc:
        print(f"grader setup failed: {exc}", file=sys.stderr)
        sys.exit(2)
    except (ValueError, OSError, RuntimeError) as exc:
        result = {"passed": False, "summary": str(exc), "checks": [{"name": "rtl", "passed": False, "detail": str(exc)}]}
    print(json.dumps(result))
