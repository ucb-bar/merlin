"""Does each pass of a compiler keep what a program computes?

The compiler is built once per pass: with none of its passes, with the first, with the first two, and so on. Every
version compiles the same program, and the commands of neighbouring versions are compared
(:mod:`merlin.verification.same_results`). So each pass is judged by its effect on real programs: a library pass, an edited
copy or one an agent wrote, at any level and for any target with a spec. No pass has to say what it does.

Passes that only work together are judged together: a version that does not compile without a later pass is left out,
and one whose results are wrong until a later pass completes them is compared again with that pass in place.

A pass that changes no program has not been verified, and is reported so. Products of a few chosen shapes are added to
the drawn programs, to give every pass something to change.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from merlin.common import cache, cpu_pool
from merlin.common.digest import canonical_sha256, sha256_file
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import command_checks
from merlin.oot.grading.probe import Program, _run, left_out, matmul_program
from merlin.oot.repository import hooks
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification.command_stream import Abstained, Refuted
from merlin.verification.same_results import HostAccess, check_same_results

RULE = "pass_results"
UNCHANGED = "the compiled program is the same without it"
IGNORE = (".git", "__pycache__", ".pytest_cache")


@dataclass
class Version:
    """A program as one version of the compiler built it: what it did, and the digest of the binary."""

    params: list[dict]
    events: list[dict]
    binary: str
    host: str | None  # the digest of the host code Merlin compiled around the device routines, if it did
    left_out: dict = field(default_factory=dict)  # what each pass wanted and Merlin refused while compiling


@dataclass
class Outcome:
    """What one program showed about the passes added since the last usable version."""

    passes: list[str]
    status: str  # "same", "unused", "wrong" or "undecided"
    detail: str = ""


@dataclass
class ProgramPasses:
    program: str
    outcomes: list[Outcome] = field(default_factory=list)


def chosen(design) -> list[Program]:
    """Products of several whole tiles, of cut tiles, and of a single step in K."""
    tile = next((row["tile"] for row in design.software.get("mappings", {}).values() if row["operation"] == "matmul"), None)
    if tile is None:
        return []
    m, n, k = tile
    return [Program(f"chosen_{'x'.join(map(str, shape))}", matmul_program(*shape), dict(zip("mkn", shape)))
            for shape in ((4 * m, 4 * k, 4 * n), (3 * m // 2, 3 * k // 2, 3 * n // 2), (4 * m, 1, 4 * n))]


def order(repo: Path) -> list[str]:
    """The repository's own passes in the order they run."""
    manifest = load(repo)
    if not manifest.pipeline:  # Native compilers expose only the executable entry point.
        return []
    declared = hooks.load(repo, manifest)
    mine = {entry.name for entry in declared.passes}
    return [name for name in hooks.staged_pass_names(declared) if name in mine]


def versions(repo: Path, out: Path) -> list[tuple[list[str], Path]]:
    """``(passes, directory)`` with none of the passes, then one more each time; the last is the repository itself."""
    names, found, unused = order(repo), [], shutil.ignore_patterns(*IGNORE)
    outside = lambda folder, inside: {*unused(folder, inside), *(n for n in inside if Path(folder, n) == out.parent)}  # noqa: E731
    for count in range(len(names)):
        copy = cache.copy_tree(repo, out / f"first-{count}", ignore=outside)
        for name in names[count:]:
            hooks.without_pass(copy, name)
        found.append((names[:count], copy))
    return [*found, (names, repo)]


def compare(design, names: list[list[str]], traces: list) -> list[Outcome]:
    """Judge neighbouring versions of one program; a trace is a string when that version could not be used."""
    usable = [(passes, trace) for passes, trace in zip(names, traces, strict=True) if not isinstance(trace, str)]
    failed = traces[-1] if isinstance(traces[-1], str) else None
    if not usable:
        return [Outcome(names[-1], "undecided", failed)] if names[-1] else []
    outcomes, at = [], 0
    if first := usable[0][0]:
        outcomes.append(Outcome(first, "undecided", f"the program does not work without them: {traces[len(first) - 1]}"))
    while at + 1 < len(usable):
        found = [judge(design, usable[at][1], usable[at + 1][1])]
        end = at + 1
        if found[0][0] == "wrong":
            # A later pass may complete this one. They are one change then: the first alone was never the compiler.
            found += [judge(design, usable[at][1], trace) for _, trace in usable[at + 2:]]
            end += next((i for i, (status, _) in enumerate(found) if status in ("same", "unused")), 0)
        status, detail = found[end - at - 1]
        if end > at + 1:
            alone = usable[at + 1][0][len(usable[at][0]):]
            detail += f"; {', '.join(alone)} needs the later passes: alone, {found[0][1]}"
        passes, refused = usable[end][0][len(usable[at][0]):], usable[end][1].left_out
        if refused := {name: refused[name] for name in passes if name in refused}:
            detail += f"; Merlin refused {json.dumps(refused)}"
        outcomes.append(Outcome(passes, status, detail))
        at = end
    if failed is not None:
        outcomes.append(Outcome(names[-1][len(usable[-1][0]):], "undecided", failed))
    return outcomes


def stream(design, events):
    """The commands, fences and host accesses of a trace, in order."""
    issued = {c.event: c for c in command_checks.decoded(design, events)}
    for at, event in enumerate(events):
        if event["op"] in ("load", "store"):
            yield at, HostAccess(event["op"], event["in_routine"]), {"address": event["addr"], "size": event["size"]}
        elif event["op"] == "fence":
            yield at, None, {}
        elif at in issued:
            if (command := issued[at]).name is None:
                raise Refuted(f"command {at} does not decode: {command.error}")
            yield at, f"{command.name}.{command.form}", command.fields


def judge(design, before, after) -> tuple[str, str]:
    if before.binary == after.binary:
        return "unused", UNCHANGED
    same_host = before.host is not None and before.host == after.host
    try:
        found = check_same_results(design, *((stream(design, version.events), version.params) for version in (before, after)),
                                   same_host=same_host)
    except Refuted as error:
        return "wrong", str(error)
    except Abstained as error:
        return "undecided", str(error)
    return "same", f"all {found['bytes']} output bytes are equal"


def summarize(outcomes: list[Outcome]) -> command_checks.Check:
    """One grading check for a program: it fails when a pass changed a result."""
    say = lambda status: "; ".join(f"{', '.join(o.passes)}: {o.detail}" for o in outcomes if o.status == status)  # noqa: E731
    if wrong := say("wrong"):
        return command_checks.Check(RULE, "error", "fail", f"a pass changes what the program computes: {wrong}",
                                    expected="the same results with and without the pass", got=wrong,
                                    fix_hint="compare the commands with and without the first pass named")
    if undecided := say("undecided"):
        return command_checks.Check(RULE, "error", "not_run", undecided)
    kept = [name for o in outcomes for name in o.passes if o.status == "same"]
    return command_checks.Check(RULE, "error", "pass", f"every pass keeps the results; changed the commands: "
                                                       f"{', '.join(kept) or 'none'}")


def unverified(passes: list[str], results: list[ProgramPasses]) -> dict[str, str]:
    """The passes no program showed to be right or wrong, and why."""
    why = {}
    for name in passes:
        found = [o for r in results for o in r.outcomes if name in o.passes]
        if not any(o.status in ("same", "wrong") for o in found):
            why[name] = next((o.detail for o in found if o.detail != UNCHANGED), UNCHANGED)
    return why


def host_code(compiled: Path) -> str | None:
    """The digest of the host objects; None when the compiler under test produced the host code itself."""
    record = json.loads((compiled / "compile.json").read_text())
    device = (record.get("host_compilation") or {}).get("device_artifact")
    if not device:
        return None
    objects = sorted(p for p in (compiled / device).parent.glob("*.o") if p.name not in (Path(device).name, "linked.o"))
    return canonical_sha256([[p.name, sha256_file(p)] for p in objects])


def check_passes(repo: Path, programs, design, seed: int, out: Path, *, tools, timeout_s=300.0, jail=None, env=None,
                 isa=None) -> tuple[list[command_checks.Check], dict[str, str]]:
    """One check per program, and the passes that stay unverified; ``passes.json`` in ``out`` has every outcome."""
    from merlin.oot.grading.rtlchecks import _trace
    from merlin.oot.grading.run import jobs_for, ordered

    out.mkdir(parents=True, exist_ok=True)
    built = versions(repo, out / "compilers")
    if len(built) == 1:
        # The main trace still checks every program, including the three boundary probes.
        reason = "no declared passes to compare"
        (out / "passes.json").write_text(json.dumps({
            "unverified": {}, "programs": {p.name: [] for p in programs}, "reason": reason,
        }, indent=1) + "\n")
        return [command_checks.Check(RULE, "error", "not_run", reason) for _ in programs], {}

    def prepare(directory):
        manifest = load(directory)
        error = None
        if manifest.build and directory != repo:
            with cpu_pool.slot(label="build pass variant"):
                error = _run(manifest.build, directory, {}, timeout_s * 4, jail, env)
        return error, manifest, resolve(directory)

    def trace(job):
        (index, program), (number, (_, directory)) = job
        error, manifest, plan = ready[number]
        if error:
            return f"build: {error}"
        dest = out / program.name / str(number)
        with cpu_pool.slot(label=f"pass {number} {program.name}"):
            try:
                found = _trace(directory, manifest.compile, plan, program, index, seed, dest, design, tools=tools,
                               timeout_s=timeout_s, jail=jail, env=env, isa=isa, every=True)
            except NotMeasured as exc:
                found = f"trace: {exc}"
        if isinstance(found, str) or found.error:
            return found if isinstance(found, str) else found.error
        return Version(found.params, found.events, sha256_file(dest / f"{program.name}.trace.elf"),
                       host_code(dest / "compile"), left_out(dest / "compile"))

    jobs = [(program, version) for program in enumerate(programs) for version in enumerate(built)]
    ready = ordered(prepare, [directory for _, directory in built], jobs_for(len(built)))
    # Initialize lowering once before concurrent use.
    traces = [trace(jobs[0]), *ordered(trace, jobs[1:], jobs_for(len(jobs) - 1))] if jobs else []
    results = []
    for index, program in enumerate(programs):
        mine = traces[index * len(built):(index + 1) * len(built)]
        results.append(ProgramPasses(program.name, compare(design, [names for names, _ in built], mine)))
    missing = unverified(built[-1][0], results)
    (out / "passes.json").write_text(json.dumps({"unverified": missing, "programs": {
        r.program: [vars(o) for o in r.outcomes] for r in results}}, indent=1) + "\n")
    shutil.rmtree(out / "compilers", ignore_errors=True)
    return [summarize(r.outcomes) for r in results], missing
