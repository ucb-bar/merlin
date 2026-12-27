"""Measure verified Atlas images with the same trusted Shuttle driver."""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common import cpu_pool
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.oot import engines
from merlin.oot.grading.run import RunReport, baseline_repo, jobs_for, ordered, verdict
from merlin.runtime.device_image import load_image
from merlin.runtime.toolchain import Tools

if __package__:
    from . import grade
else:
    import grade

HOST = Path(__file__).with_name("host.c")


def write_case(directory, image, design, seed):
    initial, expected = grade.buffers(design, seed)
    events = grade.issued_events(design, image, directory)
    profile = grade.transfers(design, events, grade.A_BASE, grade.A_BASE + len(expected))
    m, n, _ = design.software["mappings"][grade.MAPPING]["tile"]
    write_frame(directory, design, image, grade.A_BASE, initial, expected, grade.C_BASE, 2 * m * n, [])
    return {"cca": profile, "operands_sha256": sha256_bytes(initial), "guarded_golden_sha256": sha256_bytes(expected)}


def write_frame(directory, design, image, start, initial, expected, output, size, refresh):
    """Set up one reusable frame. Only the listed input spans change during inference."""
    capacity = design.software["configuration"]["imem_bytes"]
    if (len(initial) != len(expected) or len(initial) % 4 or not 0 < len(image) <= capacity or len(image) % 4
            or not start <= output < output + size <= start + len(initial) or (output | size | start) % 4):
        raise ValueError("invalid Atlas frame or image size")
    off = output - start
    if (initial[:off] != expected[:off] or initial[off + size:] != expected[off + size:]
            or (refresh and initial[off:off + size] != b"\xff" * size)):
        raise ValueError("expected a poisoned output and identical guarded inputs")
    setup = bytearray(initial)
    spans = []
    previous = start
    for address, length in sorted(refresh):
        if not previous <= address < address + length <= output or (address | length) % 4:
            raise ValueError("expected distinct word-aligned input spans")
        previous = address + length
        offset = address - start
        spans.append((offset, initial[offset:offset + length]))
        # Before either call no live slot may already contain the desired data.
        setup[offset:offset + length] = bytes(x ^ 255 for x in initial[offset:offset + length])
    call = image, spans, off, size, expected[off:off + size]
    return _write_programs(directory, design, start, setup, expected, [call], repeated=bool(refresh))


def _write_programs(directory, design, start, initial, expected, calls, *, repeated):
    """Build a single Shuttle invocation. All spans in the Python interface count bytes."""
    capacity = design.software["configuration"]["imem_bytes"]
    live, spans, images, words = bytearray(), [], [], []
    golden = bytearray()
    arrays = []
    for i, (program, refresh, offset, size, output) in enumerate(calls):
        if not 0 < len(program) <= capacity or len(program) % 4:
            raise ValueError("invalid Atlas program size")
        first = len(spans)
        for position, data in refresh:
            spans.append(f"{{{position // 4},{len(data) // 4},{len(live) // 4}}}")
            live.extend(data)
        images.append(f"{{code{i},{first},{len(spans)},{offset // 4},{size // 4}}}")
        arrays.append((f"code{i}", program, capacity // 4))
        words.append(str(len(program) // 4))
        golden.extend(output)
    with (directory / "case.h").open("w") as source:
        print(f"#define FRAME_START {start:#x}UL", file=source)
        print(f"#define OUTPUT_WORDS {len(golden) // 4}", file=source)
        print(f"#define CALLS {2 if repeated else 1}", file=source)
        print("static const volatile unsigned program_words[] = {" + ",".join(words) + "};", file=source)
        print("static const struct { unsigned offset, words, source; } refresh[] = {"
              + ",".join(spans) + "};", file=source)
        arrays.extend((name, data, "") for name, data in (
            ("initial", initial), ("live", live), ("expected", expected), ("golden", golden)))
        for name, data, count in arrays:
            values = ",".join(hex(int(word)) for word in np.frombuffer(data, "<u4"))
            print(f"static const uint32_t {name}[{count}] __attribute__((aligned(64))) = {{{values}}};", file=source)
        print("static const struct { const uint32_t *code; unsigned first, limit, offset, size; } images[] = {"
              + ",".join(images) + "};", file=source)
    return len(live)


def write_plan(directory, design, plan, images, resident):
    """Share a frame across checked sibling images. A port can survive only at its original address."""
    start = grade.A_BASE - design.software["configuration"]["vmem_line_bytes"]
    inputs = {port for group in plan for port in group.inputs}
    outputs = [port for group in plan for port in group.outputs]
    if (not plan or outputs != list(range(len(outputs))) or any(type(i) is not int for i in resident)
            or not set(resident) < inputs or len(set(resident)) != len(resident)):
        raise ValueError("expected ordered outputs and a proper subset of resident inputs")
    frames = []
    owners = {}
    for index, (group, image) in enumerate(zip(plan, images, strict=True)):
        path = directory / str(index)
        if (path / "program.bin").read_bytes() != image.code:
            raise ValueError("program differs from the qualified image")
        frame = (path / "expected.bin").read_bytes()
        if frame != (path / "final.bin").read_bytes() or not frame:
            raise ValueError("unverified launch output")
        frames.append(frame)
        for kind, ports in (("inputs", group.inputs), ("outputs", group.outputs)):
            for port, slot in zip(ports, image.abi[kind], strict=True):
                owners.setdefault(slot["address"], set()).add((kind, port))

    # The ABI checker has proved the fixed slot stride and contiguous BF16 outputs.
    initial = bytearray([0x5a]) * max(map(len, frames))
    for image in images:
        for slot in image.abi["outputs"]:
            offset = slot["address"] - start
            initial[offset:offset + slot["bytes"]] = b"\xff" * slot["bytes"]
    expected = initial.copy()
    calls, state = [], {}
    pinned = 0
    for group, image, frame in zip(plan, images, frames, strict=True):
        refresh = []
        for port, slot in zip(group.inputs, image.abi["inputs"], strict=True):
            address = slot["address"]
            offset = address - start
            span = slice(offset, offset + slot["bytes"])
            data = frame[span]
            if state.get(address) == port:
                if expected[span] != data:
                    raise ValueError("shared input changed between images")
                continue
            if port in resident and len(owners[address]) == 1:
                initial[span] = data
                pinned += len(data)
            else:
                refresh.append((offset, data))
                if address not in state:
                    initial[span] = bytes(x ^ 255 for x in data)
            expected[span] = data
            state[address] = port
        results = image.abi["outputs"]
        for slot in results:
            state[slot["address"]] = None
        offset = results[0]["address"] - start
        size = sum(slot["bytes"] for slot in results)
        result = frame[offset:offset + size]
        expected[offset:offset + size] = result
        calls.append((image.code, refresh, offset, size, result))
    live = _write_programs(directory, design, start, initial, expected, calls, repeated=True)
    return {"live_bytes": live, "resident_bytes": pinned, "readback_bytes": sum(c[3] for c in calls)}


def phases(log, cycles, *, repeated, launches=1):
    """Use Shuttle's rdcycle boundaries. The poll already spans device execution and DMA."""
    setup, = re.findall(r"atlas-setup cycles=(\d+)", log)
    rows = re.findall(r"atlas-call stage=(\d+) upload=(\d+) launch_wait=(\d+) readback=(\d+)", log)
    timing = [dict(zip(("stage", "upload", "launch_wait", "readback"), map(int, row), strict=True)) for row in rows]
    if (not int(setup) or len(timing) != 1 + repeated or any(min(row.values()) <= 0 for row in timing)
            or cycles != (sum(timing[-1].values()) if repeated else timing[0]["launch_wait"])):
        raise ValueError("incomplete or inconsistent Atlas host timing")
    profile = {"setup": int(setup), "first_call": sum(timing[0].values()), **timing[-1]}
    # An optional passive RTL monitor samples execRun at launch and halt.
    # Its interval is inside the poll. It never contributes an extra score term.
    if "atlas-observe" in log:
        samples = re.findall(r"atlas-observe begin=(\d+) end=(\d+) cycles=(\d+) retired=(\d+) reason=(\d+)", log)
        if len(samples) != launches * len(timing) or log.count("atlas-observe") != len(samples):
            raise ValueError("incomplete Atlas activity trace")
        previous = 0
        for i, row in enumerate(timing):
            total = 0
            for sample in samples[i * launches:(i + 1) * launches]:
                begin, end, active, retired, reason = map(int, sample)
                total += active
                if (not previous <= begin < end or end - begin != active or total > row["launch_wait"]
                        or not retired or reason not in (2, 3)):
                    raise ValueError("inconsistent Atlas activity trace")
                previous = end
            profile["active_cycles"] = total
    return profile


def execute(directory, choice, tools, outcome, *, repeated, timeout, launches=1):
    host = directory / HOST.name
    host.write_bytes(HOST.read_bytes())
    elf = directory / "host.elf"
    with cpu_pool.slot(label="link Atlas SoC harness"):
        if error := tools.link([host], elf):
            raise engines.ToolsMissing(f"could not link trusted Atlas measurement harness: {error}")
    engine = choice.engine
    job = engines.Job(elf, directory, "atlas", outcome, unpinned=choice.engine_build.get("unpinned", False))
    with engine.hold(label=f"Atlas SoC {outcome.program}"):
        engine.execute(tools, [job], timeout_s=timeout)
    if not outcome.passed or not outcome.cycles or outcome.cycles <= 0:
        raise ValueError(f"RTL did not verify {outcome.program}: {outcome.detail}")
    log = (directory / f"{engine.name}.log").read_text()
    outcome.profile.update(host=phases(log, outcome.cycles, repeated=repeated, launches=launches),
                           host_elf_sha256=sha256_file(elf))
    return outcome


def measure(design, image, choice, tools, seed, directory):
    directory.mkdir()
    profile = write_case(directory, image, design, seed)
    m, n, k = design.software["mappings"][grade.MAPPING]["tile"]
    outcome = engines.Outcome(grade.MAPPING, "matmul", {"m": m, "n": n, "k": k}, False)
    outcome.profile.update(profile, image_sha256=sha256_bytes(image))
    return execute(directory, choice, tools, outcome, repeated=False, timeout=300)


def measure_placed(design, choice, tools, name, directory, receipt, resident, *, timeout):
    """Time a qualified placed image at the packed ABI with its fixed inputs in host DRAM."""
    if not receipt["passed"] or receipt["launches"] != 1:
        raise ValueError("SoC timing requires a single qualified image")
    if "regions" in receipt:
        receipt, = receipt["regions"]
        directory, = directory.glob("[0-9]*")
    image = load_image(directory / "compiled/compile.json", design, digest=receipt["compile_sha256"])
    source = directory / "execution"
    initial = (source / "initial.bin").read_bytes()
    expected = (source / "expected.bin").read_bytes()
    if image.code != (source / "program.bin").read_bytes() or expected != (source / "final.bin").read_bytes():
        raise ValueError("SoC timing requires the verified device image and guarded output")
    inputs, outputs = image.abi["inputs"], image.abi["outputs"]
    if (any(type(i) is not int or i not in range(len(inputs)) for i in resident)
            or len(set(resident)) != len(resident) or len(resident) == len(inputs)):
        raise ValueError("invalid resident input selection")
    refresh = [(slot["address"], slot["bytes"]) for i, slot in enumerate(inputs) if i not in resident]
    dest = directory / "soc"
    dest.mkdir()
    start = grade.A_BASE - design.software["configuration"]["vmem_line_bytes"]
    size = sum(slot["bytes"] for slot in outputs)
    live = write_frame(dest, design, image.code, start, initial, expected, outputs[0]["address"], size, refresh)
    outcome = engines.Outcome(name, image.record["mapping"], {}, False)
    outcome.profile.update(operands_sha256=sha256_bytes(initial), guarded_golden_sha256=sha256_bytes(expected),
                           image_sha256=sha256_bytes(image.code), image_bytes=len(image.code),
                           live_bytes=live, readback_bytes=size,
                           resident_bytes=sum(inputs[i]["bytes"] for i in resident))
    return execute(dest, choice, tools, outcome, repeated=True, timeout=timeout)


def placed_panel(design, cases, output, result, *, seed, baseline=None, workload=False, unpinned=False):
    """Replay the qualified bytes on Shuttle. Never combine clocks or estimate host costs."""
    if unpinned and baseline:
        raise ValueError("unpaired diagnostics only for unpinned SoC builds")
    if baseline and baseline[1]["panel_sha256"] != result["panel_sha256"]:
        raise ValueError("SoC timing requires identical panel inputs")
    tools = Tools.find(repo=grade.ROOT)
    choice = engines.select(design.name, engine="verilator-atlas", tools=tools,
                            sims=grade.ROOT / "sims", unpinned=unpinned)
    names = [name for name, entry in cases.items() if workload or entry.get("soc_probe")]
    if not names:
        raise ValueError("no SoC probes in this panel")

    def replay(directory, checked):
        def one(name):
            return measure_placed(design, choice, tools, name, directory / name, checked["cases"][name],
                                  cases[name]["resident_inputs"], timeout=14400 if workload else 1800)

        report = RunReport.chosen(choice, seed, [], str(directory))
        report.jobs = jobs_for(len(names))
        report.results = ordered(one, names, report.jobs)
        write_pretty_json(directory / "soc.json", report.to_dict())
        return report

    previous = replay(*baseline) if baseline else None
    current = replay(output, result)
    measured = comparison(current, previous, confirm=False) if previous else verdict(current)
    metrics = measured["metrics"]
    metrics.update(timing_scope="host+device (packed call)", panel_sha256=result["panel_sha256"],
                   harness_source_sha256=sha256_file(HOST),
                   launches_by_case={name: result["cases"][name]["launches"] for name in names})
    # Pair the measured phases with traffic from the same qualified image.
    profiles = metrics["profile_by_program"] = {}
    for row in current.results:
        profile = grade.feedback(result["cases"][row.program]["profile"])
        profile["cycles"] = row.profile["host"]
        for key in ("live_bytes", "resident_bytes", "readback_bytes", "image_bytes"):
            profile["bytes"][key] = row.profile[key]
        profiles[row.program] = profile
    if previous and measured["passed"]:
        gains = {row.program: base.cycles / row.cycles
                 for row, base in zip(current.results, previous.results, strict=True)}
        metrics["speedup_by_program"] = gains
        metrics["speedup"] = math.prod(gains.values()) ** (1 / len(gains))
    result["checks"].extend(measured["checks"])
    result["summary"] += f". {len(names)} packed calls checked twice on {current.engine}"
    result["passed"] &= measured["passed"]
    result["metrics"] = metrics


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
                             harness_source_sha256=sha256_file(HOST),
                             simulator_declaration_sha256=sha256_file(grade.ROOT / "sims/cycle-accurate.json"))
    return result


def comparison(current, baseline, *, confirm):
    if (current.engine != baseline.engine or current.fidelity != "cycle-accurate" or current.fidelity != baseline.fidelity
            or current.seed != baseline.seed or not current.engine_build or not current.engine_build.get("pinned")
            or current.engine_build != baseline.engine_build):
        raise ValueError("paired timing requires the same inputs and pinned RTL build")
    pairs = list(zip(current.results, baseline.results, strict=True))
    hashes = ("operands_sha256", "guarded_golden_sha256")
    traffic = ("live_bytes", "resident_bytes", "readback_bytes")
    for row, base in pairs:
        if (row.program != base.program or row.shape != base.shape or
                any(not row.profile.get(k) for k in hashes) or
                any(row.profile.get(k) != base.profile.get(k) for k in hashes + traffic)):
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
