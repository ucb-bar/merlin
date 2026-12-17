"""Lift accelerator commands from a program, compare two lifted programs, and inspect the results."""

from __future__ import annotations

import json
from pathlib import Path

from merlin.common.digest import sha256_bytes, sha256_text
from merlin.infra.disassembly import instruction_line
from merlin.infra.processes import run
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.tools.cca import analysis, citations, comparison, report
from merlin.tools.cca.applicability import applicability
from merlin.tools.cca.lifting import ExecutedPath, load_elf, load_target, load_words
from merlin.tools.cca.lifting import lift as lift_program

_NORMAL_HALTS = {"ecall", "ebreak", "ran past the last instruction"}


def disassembly(elf: Path) -> tuple[dict[int, str], str | None]:
    """``pc -> text`` from llvm-objdump when it is available, with the tool's identity."""
    try:
        tool = resolve("llvm-objdump")
    except ToolNotFound:
        return {}, None
    out = run([tool.path, "-d", "--no-show-raw-insn", "-M", "no-aliases", elf], check=False).output
    rows = {}
    for line in out.splitlines():
        if (row := instruction_line(line)) is not None:
            pc, instruction = row
            rows[pc] = " ".join(instruction.split())
    return rows, f"{tool.path} ({tool.version().split(';')[1].strip() if ';' in tool.version() else tool.version()})"


def _program(elf: Path | None, words: Path | None, source: Path | None, place: dict | None, object_base: int):
    """The program to lift, and llvm-objdump's text of it (a placed object's addresses are not the file's)."""
    if (elf is None) == (words is None):
        raise ValueError("pass exactly one of elf or words")
    if words is not None:
        return load_words(Path(words), Path(source) if source else None), {}, None
    program = load_elf(Path(elf), place, object_base=object_base)
    objdump, tool = disassembly(Path(elf)) if program.kind == "elf" else ({}, None)
    return program, objdump, tool


def lift(*, target: Path, facts: Path, out: Path, elf: Path | None = None, words: Path | None = None,
         source: Path | None = None, entry: str | None = None, registers: dict[str, int] | None = None,
         budget: int = 1_000_000_000, max_events: int = 5_000, assume_branches: dict | None = None,
         assume_jumps: dict | None = None, path: ExecutedPath | None = None, place: dict[str, int] | None = None,
         buffers: dict | None = None, html: bool = True) -> dict:
    """Write ``lifted.json`` to ``out``, with ``report.html`` when ``html`` is enabled.

    ``elf`` is a linked RISC-V executable, or a relocatable object whose sections ``place`` puts at
    addresses by name (``objects.py``; the rest follow one another). ``words`` is one hexadecimal
    instruction word per line (``source`` optionally gives the assembly it came from, one
    instruction per line). ``buffers`` binds argument registers to buffers (:func:`lifting.lift`).
    ``assume_branches`` maps a branch pc, or ``(pc, visit)`` for its visit-th execution, to the
    direction taken (``True``) or not, followed when the branch's operands are unknown, such as a
    program's check of results only the accelerator wrote; ``assume_jumps`` gives the target of an
    indirect jump through an unknown register the same way, and ``path`` decides the rest as one
    recorded execution went (:class:`merlin.tools.cca.lifting.Decisions`).
    """
    tgt = load_target(Path(target), Path(facts))
    program, objdump, tool = _program(elf, words, source, place, tgt.object_base)
    lifted = lift_program(program, tgt, entry=entry, registers=registers, budget=budget, objdump=objdump,
                          max_events=max_events, assume_branches=assume_branches, assume_jumps=assume_jumps,
                          path=path, buffers=buffers)
    lifted["program"]["disassembler"] = tool or "merlin (no llvm-objdump selected)"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lifted.json").write_text(json.dumps(lifted, indent=1) + "\n")
    if html:
        (out / "report.html").write_text(report.render(lifted))
    return lifted


def explore(*, target: Path, facts: Path, out: Path, elf: Path | None = None,
            words: Path | None = None, source: Path | None = None, entry: str | None = None,
            registers: dict | None = None, buffers: dict | None = None,
            budget: int = 50_000, max_runs: int = 7, max_assumptions: int = 3,
            max_events: int = 5_000) -> dict:
    """Explore hypothetical conditional outcomes within explicit execution and memory bounds."""
    from collections import deque

    if any(type(n) is not int or n < 1 for n in (budget, max_runs, max_assumptions)):
        raise ValueError("path exploration bounds must be positive integers")
    tgt = load_target(Path(target), Path(facts))
    loaded, objdump, tool = _program(elf, words, source, None, tgt.object_base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pending = deque([{}])
    runs = []
    depth_limited = 0
    while pending and len(runs) < max_runs:
        assumptions = pending.popleft()
        result = lift_program(loaded, tgt, entry=entry, registers=registers, buffers=buffers,
                              budget=budget, max_events=max_events, objdump=objdump,
                              assume_branches=assumptions, explore_branches=True)
        result["program"]["disassembler"] = tool or "merlin (no llvm-objdump selected)"
        status = result["status"]
        branch = status.get("unresolved_branch")
        if branch and len(assumptions) < max_assumptions:
            key = branch["pc"], branch["visit"]
            for taken in (False, True):
                pending.append(assumptions | {key: taken})
        elif branch:
            depth_limited += 1
        name = f"path-{len(runs):03d}"
        directory = out / name
        directory.mkdir()
        (directory / "lifted.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        runs.append({"artifact": f"{name}/lifted.json", "reason": status["reason"],
                     "assumptions": status["assumptions"], "unresolved_branch": branch,
                     "commands": status["commands"], "derived_branches": status.get("derived_branches", [])})
    receipt = {"schema": "merlin.cca_path_exploration.v1", "scope": "speculative_branch_paths",
               "max_runs": max_runs, "max_assumptions": max_assumptions, "steps_per_run": budget,
               "pending_paths": len(pending), "depth_limited_paths": depth_limited, "runs": runs}
    (out / "exploration.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def load(out: Path) -> dict:
    return json.loads((Path(out) / "lifted.json").read_text())


def lift_batch(inputs, *, target, facts, out, kind, sources=None, registers=None, entry=None,
               budget=1_000_000_000, max_events=5_000):
    """Lift each program and index the bounded outcomes in `index.json`.

    `sources` optionally maps word inputs to their original assembly files.
    Normal program halts and incomplete execution paths are recorded separately.
    """
    if kind not in ("elf", "words") or (sources and kind != "words"):
        raise ValueError("choose ELF or word input; assembly sources are only used for words")
    programs = sorted(map(Path, inputs))
    if not programs or len({program.stem for program in programs}) != len(programs):
        raise ValueError("batch inputs must have distinct filename stems")
    sources = {Path(program): source for program, source in (sources or {}).items()}
    if sources.keys() - set(programs):
        raise ValueError("assembly source mapping includes an input outside the batch")
    for path in (*programs, *map(Path, sources.values())):
        if not path.is_file():
            raise FileNotFoundError(path)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "index.json").exists():
        raise FileExistsError(out / "index.json")
    (out / "kernels").mkdir()
    rows = []
    for program in programs:
        directory = out / "kernels" / program.stem
        source = sources.get(program)
        result = lift(target=target, facts=facts, out=directory, source=source, registers=registers, entry=entry,
                      budget=budget, max_events=max_events, html=False, **{kind: program})
        status = result["status"]
        reason = status["reason"]
        rows.append({
            "name": program.name,
            "input": str(program),
            "input_sha256": result["program"]["sha256"],
            "spec_sha256": (result["target"]["spec"] or {}).get("sha256"),
            "steps": status["steps"],
            "commands": status["commands"],
            "events_kept": status["events_kept"],
            "hardware_loops": sum(status["hardware_loops"].values()),
            "complete": reason in _NORMAL_HALTS or reason.startswith(("returned from the entry", "the program called ")),
            "stop_pc": f"0x{status['pc']:x}",
            "stop": reason,
            "unknown": status.get("unknown", []),
            "lift": (directory / "lifted.json").relative_to(out).as_posix(),
        })
        if source is not None:
            rows[-1].update(command_sites_with_source=sum(bool(site["source"]) for site in result["sites"]),
                            command_sites=len(result["sites"]))
    (out / "index.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def compare(a: Path, b: Path, out: Path | None = None, *, html: bool = True) -> dict:
    """Differences between two lifts; for lifts of one design, the RTL capabilities bearing on them."""
    la, lb = load(a), load(b)
    result = comparison.compare(la, lb)
    if (la["target"]["description"], la["target"]["facts"]) == (lb["target"]["description"], lb["target"]["facts"]):
        result["applicability"] = applicability(la, lb)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compare.json").write_text(json.dumps(result, indent=1, default=list) + "\n")
        if html:
            (out / "compare.html").write_text(report.render_comparison(result))
    return result


def _expert_record(path: Path, data: bytes) -> dict:
    record = json.loads(data)
    if (record.get("schema") != "merlin.cca_analysis" or "expert" in record
            or not isinstance(record.get("candidate"), dict)):
        raise ValueError(f"{path.name}: expected a single-path CCA analysis")
    return record["candidate"]


def _catalog_expert(catalog: Path, expert_id: str):
    contents = catalog.read_bytes()
    doc = json.loads(contents)
    if doc.get("schema") != "merlin.cca_expert_catalog" or not isinstance(doc.get("experts"), dict):
        raise ValueError(f"{catalog.name}: expected a CCA expert catalog")
    row = doc["experts"].get(expert_id)
    if not isinstance(row, dict) or set(row) != {"analysis", "analysis_sha256", "program_sha256", "scope"}:
        raise ValueError(f"unknown or malformed CCA expert {expert_id!r}")
    if any(not isinstance(value, str) or not value for value in row.values()):
        raise ValueError(f"invalid CCA expert fields for {expert_id!r}")
    base = catalog.parent.resolve()
    relative = Path(row["analysis"])
    path = (base / relative).resolve()
    if relative.is_absolute() or any(part == ".." for part in relative.parts) or not path.is_relative_to(base):
        raise ValueError(f"{expert_id}: catalog evidence must be relative to its catalog")
    data = path.read_bytes()
    if sha256_bytes(data) != row["analysis_sha256"]:
        raise ValueError(f"{expert_id}: expert analysis digest differs from the catalog")
    record = _expert_record(path, data)
    if record.get("program_sha256") != row["program_sha256"]:
        raise ValueError(f"{expert_id}: expert binary digest differs from the catalog")
    return record, {"id": expert_id, **row}, sha256_bytes(contents)


def analyze(candidate: Path, out: Path, *, expert: Path | None = None,
            expert_catalog: Path | None = None, expert_id: str | None = None,
            transfer: bool = False, destination_spec: Path | None = None,
            destination_program: Path | None = None):
    """Write structured evidence for compiler transformations suggested by lifted commands."""
    result, _ = analyze_with_citations(candidate, out, expert=expert, expert_catalog=expert_catalog,
                                        expert_id=expert_id, transfer=transfer,
                                        destination_spec=destination_spec, destination_program=destination_program)
    return result


def analyze_with_citations(candidate: Path, out: Path, *, expert: Path | None = None,
                           expert_catalog: Path | None = None, expert_id: str | None = None,
                           transfer: bool = False, destination_spec: Path | None = None,
                           destination_program: Path | None = None):
    """Analyze the same bytes the receipts identify, with no authority from artifact filenames."""
    if (expert_catalog is None) != (expert_id is None):
        raise ValueError("provide both expert catalog and expert ID")
    if expert_catalog is not None and expert is not None:
        raise ValueError("choose either a direct expert path or an expert catalog")
    if ((destination_spec is None) != (destination_program is None)
            or destination_spec is not None and not transfer):
        raise ValueError("destination comparison requires transfer, a spec and a prepared program")
    if transfer and expert is None and expert_catalog is None:
        raise ValueError("choose an expert for cross-target hypothesis transfer")
    candidate_data = (Path(candidate) / "lifted.json").read_bytes()
    inputs = {"candidate_lift_sha256": sha256_bytes(candidate_data)}
    left = analysis.analyze(json.loads(candidate_data))
    if expert_catalog is not None:
        right, selected, catalog_sha256 = _catalog_expert(Path(expert_catalog), expert_id)
        inputs.update(expert={"kind": "catalog", "id": expert_id, "catalog_sha256": catalog_sha256,
                              "analysis_sha256": selected["analysis_sha256"]})
        result = analysis.compare_observations(left, right) | {"selected_expert": selected}
    elif expert is None:
        result = {"schema": "merlin.cca_analysis", "candidate": left}
    else:
        expert = Path(expert)
        if expert.is_dir():
            data = (expert / "lifted.json").read_bytes()
            right = analysis.analyze(json.loads(data))
            kind = "lift"
        else:
            data = expert.read_bytes()
            right = _expert_record(expert, data)
            kind = "analysis"
        inputs.update(expert={"kind": kind, "sha256": sha256_bytes(data)})
        result = analysis.compare_observations(left, right)
    if transfer:
        from .transfer import hypotheses

        result["compiler_hints"] = hypotheses(left, right)
        inputs["comparison"] = "cross_target_hypotheses"
    if destination_spec is not None:
        from merlin.contracts import load_design
        from .transfer import bind_to_program

        design = load_design(destination_spec)
        if design.sha256 != left["target"]["spec_sha256"]:
            raise ValueError("destination spec differs from the target of the candidate lift")
        source = Path(destination_program).read_text(encoding="utf-8")
        result["compiler_hints"] = bind_to_program(result["compiler_hints"], design, source)
        inputs["destination"] = {"spec_sha256": design.sha256, "program_sha256": sha256_text(source)}
    result["inputs"] = inputs
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(result, indent=2) + "\n"
    (out / "analysis.json").write_text(data, encoding="utf-8")
    return result, citations.issue(result, sha256_text(data))


def show(out: Path, event: int | None = None) -> str:
    lifted = load(out)
    return report.show_event(lifted, event) if event is not None else report.show_summary(lifted)


def _code_words(program):
    """``(pc, word)`` of every 32-bit instruction in the program's executable sections, by RISC-V length."""
    if program.kind == "words":
        yield from enumerate(program.words)
        return
    for first, end in program.code:
        segment = next(((base, data) for base, data, _ in program.segments if base <= first and end <= base + len(data)),
                       None)
        if segment is None:
            continue
        base, data = segment
        pc = first
        while pc + 4 <= end:
            half = int.from_bytes(data[pc - base:pc - base + 2], "little")
            if half & 3 != 3:
                pc += 2
                continue
            yield pc, int.from_bytes(data[pc - base:pc - base + 4], "little")
            pc += 4


def check(*, target: Path, facts: Path, elf: Path | None = None, words: Path | None = None,
          source: Path | None = None, design: Path | None = None, entry: str | None = None,
          registers: dict[str, int] | None = None, budget: int = 1_000_000_000, max_events: int = 5_000,
          assume_branches: dict | None = None, place: dict[str, int] | None = None,
          buffers: dict | None = None) -> dict:
    """Every command of a program that a design forbids a compiler to emit.

    The policy is the ``compiler_use`` of the ISA rows of ``design`` (a ``spec`` directory), by
    default the design the target description names. Commands join design instructions through
    the target's layouts, as in :func:`lift`. Each finding has its pc, command class, instruction,
    rule and how often the lift executed it. A command in the code that the lift did not reach (it
    stopped, or a branch went the other way) is reported with ``executed`` 0. ``elf`` may be a
    relocatable object, lifted from ``entry`` with its sections placed as in :func:`lift`.
    """
    from merlin.contracts.io import load_design
    from merlin.contracts.isa.policy import forbidden

    tgt = load_target(Path(target), Path(facts))
    program, objdump, _ = _program(elf, words, source, place, tgt.object_base)
    if design is None:
        if tgt.spec is None:
            raise ValueError(f"{target}: the target names no design description; pass the design")
        design = Path(tgt.spec["path"])
    spec = load_design(design)
    policy = forbidden(spec)
    lifted = lift_program(program, tgt, entry=entry, registers=registers, budget=budget, objdump=objdump,
                          max_events=max_events, assume_branches=assume_branches, buffers=buffers)

    def instruction(name):
        layout = tgt.layouts.get(name)
        return layout.spec if layout is not None and layout.spec else name

    found = {}
    for site in lifted["sites"]:
        if instruction(site["name"]) in policy:
            found[site["pc"]] = {"pc": site["pc"], "class": site["name"], "executed": site["count"],
                                 "text": site.get("text")}
    for pc, word in _code_words(program):
        pattern = tgt.classify(word)
        if pattern is not None and pc not in found and instruction(pattern.name) in policy:
            found[pc] = {"pc": pc, "class": pattern.name, "executed": 0, "text": objdump.get(pc)}
    findings = []
    for pc in sorted(found):
        rule = policy[instruction(found[pc]["class"])]
        findings.append({**found[pc], "instruction": instruction(found[pc]["class"]), "rule": rule.source,
                         "reason": rule.reason})
    return {"schema": "merlin.cca_check", "program": lifted["program"]["path"], "design": str(design),
            "target": spec.name, "forbidden": sorted(policy), "findings": findings,
            "lift": {"reason": lifted["status"]["reason"], "commands": lifted["status"]["commands"],
                     "code_words": sum(1 for _ in _code_words(program))}}
