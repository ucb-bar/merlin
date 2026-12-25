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
from merlin.contracts.numerics.recipes import scaled_recipe
from merlin.infra.processes import run
from merlin.oot import engines
from merlin.oot.grading.run import RunReport, baseline_repo, jobs_for, ordered, verdict
from merlin.runtime.artifact import llvm_tool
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


def write_frame(directory, design, image, start, initial, expected, output, size, refresh, *, produced=(), more=False):
    """Set up one reusable frame. Only the listed input spans change during inference."""
    capacity = design.software["configuration"]["imem_bytes"]
    if (len(initial) != len(expected) or len(initial) % 4 or not 0 < len(image) <= capacity or len(image) % 4
            or not start <= output < output + size <= start + len(initial) or (output | size | start) % 4):
        raise ValueError("invalid Atlas frame or image size")
    off = output - start
    if (initial[:off] != expected[:off] or initial[off + size:] != expected[off + size:]
            or ((refresh or produced) and initial[off:off + size] != b"\xff" * size)):
        raise ValueError("expected a poisoned output and identical guarded inputs")
    setup = bytearray(initial)
    live, spans = bytearray(), []
    previous = start
    for address, length in sorted([*refresh, *produced]):
        if not previous <= address < address + length <= output or (address | length) % 4:
            raise ValueError("expected distinct word-aligned input spans")
        previous = address + length
        offset = address - start
        if (address, length) in produced:
            # Poison host results independently of the expected probabilities and scale.
            setup[offset:offset + length] = b"\xff" * length
        else:
            spans.append(f"{{{offset // 4},{length // 4},{len(live) // 4}}}")
            live.extend(initial[offset:offset + length])
            setup[offset:offset + length] = bytes(x ^ 255 for x in initial[offset:offset + length])
    tag = "second" if produced else "first"
    with (directory / "case.h").open("a" if produced else "w") as source:
        if not produced:
            print(f"#define FRAME_START {start:#x}UL", file=source)
            print(f"#define CALLS {2 if refresh and not more else 1}", file=source)
        if not more:
            print(f"#define OUTPUT_WORDS {size // 4}", file=source)
        print(f"static const volatile unsigned {tag}_words = {len(image) // 4};", file=source)
        print(f"static const struct span {tag}_refresh[] = {{" + ",".join(spans) + "};", file=source)
        for name, data in (("program", image), ("initial", setup), ("live", live), ("expected", expected)):
            values = ",".join(hex(int(word)) for word in np.frombuffer(data, "<u4"))
            count = capacity // 4 if name == "program" else ""
            print(f"static const uint32_t {tag}_{name}[{count}] __attribute__((aligned(64))) = {{{values}}};",
                  file=source)
        print(f"static const struct image {tag} = {{&{tag}_words, {tag}_program, {tag}_initial, {tag}_live, "
              f"{tag}_expected, {tag}_refresh, {len(spans)}, {len(initial) // 4}, {off // 4}}};", file=source)
    return len(live)


def phases(log, cycles, *, repeated, linked=False):
    """Use Shuttle's rdcycle boundaries. The poll already spans device execution and DMA."""
    setup, = re.findall(r"atlas-setup cycles=(\d+)", log)
    rows = re.findall(r"atlas-call stage=(\d+) upload=(\d+) launch_wait=(\d+) readback=(\d+)", log)
    timing = [dict(zip(("stage", "upload", "launch_wait", "readback"), map(int, row), strict=True)) for row in rows]
    host = re.findall(r"atlas-host forward=(\d+) pack=(\d+)", log)
    if (not int(setup) or len(timing) != 1 + repeated + linked or any(min(row.values()) <= 0 for row in timing)
            or len(host) != int(linked)):
        raise ValueError("incomplete or inconsistent Atlas host timing")
    if linked:
        forward, pack = map(int, host[0])
        if repeated or min(forward, pack) <= 0 or cycles != forward + pack + sum(sum(row.values()) for row in timing):
            raise ValueError("inconsistent linked Atlas host timing")
        return {"setup": int(setup), "calls": timing, "forward": forward, "pack": pack}
    if cycles != (sum(timing[-1].values()) if repeated else timing[0]["launch_wait"]):
        raise ValueError("incomplete or inconsistent Atlas host timing")
    return {"setup": int(setup), "first_call": sum(timing[0].values()), **timing[-1]}


def execute(directory, choice, tools, outcome, *, repeated, timeout, region=None):
    host = directory / HOST.name
    host.write_bytes(HOST.read_bytes())
    elf = directory / "host.elf"
    with cpu_pool.slot(label="link Atlas SoC harness"):
        inputs = [host]
        flags = None
        if region is not None:
            (directory / "attention.h").write_bytes(HOST.with_name("attention.h").read_bytes())
            # Vectorize the integer pack/unpack loops. Keep Merlin's RISC-V
            # startup objects, libraries and linker.
            sysroot = Path(run([tools.cc, "-print-sysroot"]).output.strip())
            obj = host.with_suffix(".o")
            run([llvm_tool("clang"), "--target=riscv64-unknown-elf", "-isystem", sysroot / "include",
                 "-march=rv64gc_zve64x_zvl256b", "-mabi=lp64d", "-mcmodel=medany", "-O3", "-std=gnu99",
                 "-DATTENTION", "-fno-builtin-printf", "-c", host, "-o", obj], timeout=120, log=directory / "clang.log")
            inputs = [obj, region]
            flags = ("-Wl,--wrap=expf", "-lm", "-lgcc")
        if error := tools.link(inputs, elf, host=region is not None, link_inputs=flags):
            raise engines.ToolsMissing(f"could not link trusted Atlas measurement harness: {error}")
    engine = choice.engine
    job = engines.Job(elf, directory, "atlas", outcome, unpinned=choice.engine_build.get("unpinned", False))
    with engine.hold(label=f"Atlas SoC {outcome.program}"):
        engine.execute(tools, [job], timeout_s=timeout)
    if not outcome.passed or not outcome.cycles or outcome.cycles <= 0:
        raise ValueError(f"RTL did not verify {outcome.program}: {outcome.detail}")
    log = (directory / f"{engine.name}.log").read_text()
    outcome.profile.update(host=phases(log, outcome.cycles, repeated=repeated, linked=region is not None),
                           host_elf_sha256=sha256_file(elf))
    return outcome


def measure(design, image, choice, tools, seed, directory):
    directory.mkdir()
    profile = write_case(directory, image, design, seed)
    m, n, k = design.software["mappings"][grade.MAPPING]["tile"]
    outcome = engines.Outcome(grade.MAPPING, "matmul", {"m": m, "n": n, "k": k}, False)
    outcome.profile.update(profile, image_sha256=sha256_bytes(image))
    return execute(directory, choice, tools, outcome, repeated=False, timeout=300)


def _verified_frame(design, directory, receipt):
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
    return image, initial, expected


def _write_placed(design, dest, frame, *, resident=(), produced=(), more=False):
    """Stage live operands, leaving resident and host-produced inputs out of the copy list."""
    image, initial, expected = frame
    inputs, outputs = image.abi["inputs"], image.abi["outputs"]
    fixed = [*resident, *produced]
    if (any(type(i) is not int or i not in range(len(inputs)) for i in fixed)
            or len(set(fixed)) != len(fixed) or len(fixed) == len(inputs)):
        raise ValueError("invalid resident or host-produced input selection")
    slots = [(s["address"], s["bytes"]) for s in inputs]
    refresh = [s for i, s in enumerate(slots) if i not in fixed]
    start = grade.A_BASE - design.software["configuration"]["vmem_line_bytes"]
    size = sum(slot["bytes"] for slot in outputs)
    live = write_frame(dest, design, image.code, start, initial, expected, outputs[0]["address"], size, refresh,
                       produced=[slots[i] for i in produced], more=more)
    return live, size


def measure_placed(design, choice, tools, name, directory, receipt, resident, *, timeout):
    """Time a qualified placed image at the packed ABI with its fixed inputs in host DRAM."""
    frame = _verified_frame(design, directory, receipt)
    image, initial, expected = frame
    dest = directory / "soc"
    dest.mkdir()
    live, size = _write_placed(design, dest, frame, resident=resident)
    outcome = engines.Outcome(name, image.record["mapping"], {}, False)
    outcome.profile.update(operands_sha256=sha256_bytes(initial), guarded_golden_sha256=sha256_bytes(expected),
                           image_sha256=sha256_bytes(image.code), image_bytes=len(image.code),
                           live_bytes=live, readback_bytes=size,
                           resident_bytes=sum(image.abi["inputs"][i]["bytes"] for i in resident))
    return execute(dest, choice, tools, outcome, repeated=True, timeout=timeout)


def _attention_region(source, directory, design, outputs, inputs, link):
    """Bind the checked, single-head FP32 computation to the two physical layouts."""
    from merlin.compiler.frontend import ir
    from merlin.runtime.host_phase import HostProfile, compile_host

    path = source / "host.mlir"
    module = ir.parse(path.read_text())
    function = ir.entry_function(module)
    scores, *args = function.body.block.args
    batch, rows, cols = scores.type.get_shape()
    result, = function.function_type.outputs
    if batch != 1 or min(rows, cols) <= 0 or result != scores.type or str(scores.type.element_type) != "f32":
        raise ValueError("expected FP32 scores and matching FP32 probabilities")
    recipe = scaled_recipe(design, "mxu1_matmul", recipe=link["recipe"])
    tile, n, k = recipe["tile_mnk"]
    rule = recipe["probability"]
    value = link["value_exponent"]
    count = math.ceil(rows / tile) * math.ceil(cols / tile)
    slots = link["inputs"]
    scale, = [s for s in inputs if s["layout"] == "bf16_column_broadcast"]
    if (tile != n or tile != k or tile % 4 or len(outputs) != count or len(slots) != count
            or any(type(i) is not int or i not in range(len(inputs)) for i in slots) or len(set(slots)) != count
            or any(s["layout"] != "bf16_column_halves" or s["bytes"] != tile * tile * 2 for s in outputs)
            or any(inputs[i]["layout"] != "row_major" or inputs[i]["bytes"] != tile * tile for i in slots)
            or scale["bytes"] != tile * tile * 2 or type(value) is not int or not -127 <= value <= 127
            or not (rule in ("reference", "never_clip") or type(rule) is int and -127 <= rule <= 127)
            or design.reduction_policy("mxu1_matmul")["encoding"]["finite_max"] != 448):
        raise ValueError("incompatible attention tile handoff")
    # The vectorized reduction tripped Shuttle's FP scoreboard on EE290SimConfig.
    # Keep FP32 scalar, using Saturn only for integer packing in the driver.
    profile = HostProfile(optimize_host_ir=True)
    region = compile_host(path, directory, 2 + len(args), timeout=120, profile=profile, static=True)
    size = json.loads((directory / "compile.json").read_text())["temporary_bytes"]
    if size <= 0:
        raise ValueError("expected an attention region with static temporaries")
    start = grade.A_BASE - design.software["configuration"]["vmem_line_bytes"]
    mode = ("FIXED_EXPONENT", rule) if type(rule) is int else ("NEVER_CLIP", int(rule == "never_clip"))
    with (directory / "case.h").open("a") as header:
        for key, number in (("ROWS", rows), ("COLS", cols), ("TILE", tile), ("TILES_PER_ROW", math.ceil(cols / tile)),
                            ("TEMPORARY_BYTES", size), ("SCALE_POSITION", (scale["address"] - start) // 4),
                            ("VALUE_EXPONENT", value), mode):
            print(f"#define {key} {number}", file=header)
        positions = ",".join(str((inputs[i]["address"] - start) // 4) for i in slots)
        print(f"static const unsigned positions[] = {{{positions}}};", file=header)
        parameters = ["scores"]
        for i, arg in enumerate(args):
            data = (source / f"host-{i}.bin").read_bytes()
            width = {"i1": 1, "f32": 4}.get(str(arg.type.element_type))
            if not width or len(data) != math.prod(arg.type.get_shape()) * width:
                raise ValueError("expected a dense bool or FP32 attention input")
            parameters.append(f"mask{i}")
            print(f"static const uint8_t mask{i}[] __attribute__((aligned(64))) = "
                  "{" + ",".join(map(str, data)) + "};", file=header)
        print("extern void forward(" + "const void *, " * len(parameters) + "void *, void *);", file=header)
        print("static void forward_head(const void *scores, void *probs, void *scratch) {",
              f"    forward({', '.join(parameters)}, probs, scratch);", "}", sep="\n", file=header)

    return region, [*slots, scale["index"]], 2 * rows * cols


def measure_attention(design, choice, tools, directory, cases, receipts, name):
    """Use real QK readouts. The second image never stages precomputed probabilities."""
    case = cases[name]
    link = case["host"]
    pair = name, link["next"]
    if any(cases[key]["resident_inputs"] for key in pair):
        raise ValueError("expected live attention inputs")
    source = (grade.ROOT / "grader/workload" / case["bundle"]["path"]).parent.parent
    dest = directory / name / "soc"
    dest.mkdir()
    first, second = [_verified_frame(design, directory / key, receipts[key]) for key in pair]
    inputs = second[0].abi["inputs"]
    qk, _ = _write_placed(design, dest, first, more=True)
    region, made, read = _attention_region(source, dest, design, first[0].abi["outputs"], inputs, link)
    pv, size = _write_placed(design, dest, second, produced=made)
    outcome = engines.Outcome(case["score_group"], "attention", {}, False)
    outcome.profile.update(operands_sha256=[sha256_bytes(f[1]) for f in (first, second)],
                           guarded_golden_sha256=[sha256_bytes(f[2]) for f in (first, second)],
                           image_sha256=[sha256_bytes(f[0].code) for f in (first, second)],
                           image_bytes=sum(len(f[0].code) for f in (first, second)), live_bytes=qk + pv,
                           handoff_read_bytes=read, handoff_write_bytes=sum(inputs[i]["bytes"] for i in made),
                           resident_bytes=0, readback_bytes=size, host_region_sha256=sha256_file(region))
    return execute(dest, choice, tools, outcome, repeated=False, timeout=14400, region=region)


def placed_panel(design, cases, output, result, *, seed, baseline=None, workload=False, unpinned=False):
    """Replay the qualified bytes on Shuttle. Never combine clocks or estimate host costs."""
    if unpinned and baseline:
        raise ValueError("unpaired diagnostics only for unpinned SoC builds")
    if baseline and baseline[1]["panel_sha256"] != result["panel_sha256"]:
        raise ValueError("SoC timing requires identical panel inputs")
    tools = Tools.find(repo=grade.ROOT)
    choice = engines.select(design.name, engine="verilator-atlas", tools=tools,
                            sims=grade.ROOT / "sims", unpinned=unpinned)
    pairs = {name: entry["host"]["next"] for name, entry in cases.items() if workload and "host" in entry}
    if (len(set(pairs.values())) != len(pairs) or any(right not in cases or right in pairs
            or cases[left]["score_group"] != cases[right]["score_group"] for left, right in pairs.items())):
        raise ValueError("invalid linked workload")
    names = [name for name, entry in cases.items() if (workload or entry.get("soc_probe")) and name not in pairs.values()]
    groups = {cases[name]["score_group"] if name in pairs else name: [name, pairs[name]] if name in pairs else [name]
              for name in names}
    if not names:
        raise ValueError("no SoC probes in this panel")
    if len(groups) != len(names):
        raise ValueError("duplicate linked workload group")

    def replay(directory, checked):
        def one(name):
            if name in pairs:
                return measure_attention(design, choice, tools, directory, cases, checked["cases"], name)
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
    metrics.update(timing_scope="host+device (packed windows)" if pairs else "host+device (packed call)",
                   panel_sha256=result["panel_sha256"],
                   harness_source_sha256=sha256_file(HOST),
                   launches_by_case={group: sum(result["cases"][name]["launches"] for name in members)
                                     for group, members in groups.items()})
    if pairs:
        metrics["attention_source_sha256"] = sha256_file(HOST.with_name("attention.h"))
        metrics["linked_heads"] = {k: v for k, v in groups.items() if len(v) == 2}
    # Pair the measured phases with traffic from the same qualified image.
    metrics["profile_by_program"] = {
        row.program: {
            "cycles": row.profile["host"],
            "bytes": {k: v for k, v in row.profile.items() if k.endswith("_bytes")},
            "commands": {key: sum(result["cases"][name]["profile"][key] for name in groups[row.program])
                         for key in ("dma_loads", "dma_stores", "dma_waits")},
        } for row in current.results
    }
    if previous and measured["passed"]:
        gains = {row.program: base.cycles / row.cycles
                 for row, base in zip(current.results, previous.results, strict=True)}
        metrics["speedup_by_program"] = gains
        metrics["speedup"] = math.prod(gains.values()) ** (1 / len(gains))
    result["checks"].extend(measured["checks"])
    result["summary"] += f". {len(names) - len(pairs)} repeated calls and {len(pairs)} linked heads on {current.engine}"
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
    traffic = ("live_bytes", "resident_bytes", "readback_bytes", "handoff_read_bytes", "handoff_write_bytes")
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
