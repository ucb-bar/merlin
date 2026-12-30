"""Annotated Spike: Spike with a timing model that estimates the timed window's cycles.

A fork of Spike (the declaration names its repository)
that observes every executed instruction, and each accelerator command through a separate
provider library, against a resource and price model, and estimates the target cycles of one
window. It does not change execution or the guest's cycle counters: correctness comes from the
harness's output under Spike's functional model, and the cycle count is the model's estimate
for the instructions between the harness's two cycle-counter reads around ``forward()``.

Fidelity ``cycle-approx``: a fast estimate for feedback (milliseconds for a small program),
not a measurement; the declaration says how far it has been qualified.

Roles a declaration names:

``spike``      the observer build (``timing/build.py``)
``provider``   the target's timing provider library
``model``      the timing profile (a JSON file)
``extension``  the functional extension the profile was bound to

and ``run``: ``extension`` (its ``--extension`` name), ``memory`` (Spike's ``-m`` memory map of
the profile's SoC), ``isa`` (default: the profile's) and ``scope`` (``function`` and ``callee``
whose cycle-counter reads bound the window; default ``main`` and ``forward``). The profile pins
the spike source identity and the digests of both libraries, in load order; any other build
runs functionally but reports no estimate. Each job writes:

``spike-timing-scope.json``           ``merlin.spike_scope_binding``: the two counter-read PCs
``spike-timing-scope-evidence.json``  the disassembly they were read from (its sha256 is the evidence)
``spike-timing.json``                 the engine's report (``merlin.annotated_spike_report``)
``spike-timing-timeout.json``         Merlin's simulator timeout receipt, when applicable
``spike-timing-startup.json``         the native startup report archived after a timeout
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.infra.disassembly import assembly, function_header, instruction_line
from merlin.oot.engines.base import Engine, Job, ToolsMissing, register

SCOPE, EVIDENCE, REPORT = "spike-timing-scope.json", "spike-timing-scope-evidence.json", "spike-timing.json"
TIMEOUT_RECEIPT = "spike-timing-timeout.json"
STARTUP_REPORT = "spike-timing-startup.json"
SCOPE_SCHEMA = "merlin.spike_scope_binding"
REPORT_SCHEMA = "merlin.annotated_spike_report"
OBJDUMP = "riscv64-unknown-elf-objdump"
ROLES = ("spike", "provider", "model", "extension")


class ScopeError(ValueError):
    """The ELF has no single timed window: one ``forward`` call bracketed by two cycle-counter reads."""


# ---- the timed window -------------------------------------------------------------------------

COUNTERS = ("cycle", "mcycle")


def _reads_cycles(op: str, args: str) -> bool:
    """A read of the cycle counter: ``rdcycle rd``, or ``csrr``/``csrrs`` of ``cycle`` or ``mcycle``."""
    operands = [a.strip() for a in args.split("#")[0].split(",")]
    if op == "rdcycle":
        return True
    return op in ("csrr", "csrrs") and len(operands) >= 2 and operands[1] in COUNTERS


def counter_window(disassembly: str, *, function: str = "main", callee: str = "forward") -> dict[str, Any]:
    """The cycle-counter reads around the one call to ``callee`` in ``function``, from ``objdump -d`` text.

    Returns the begin and end PCs and the disassembled lines (begin, call, end) they came from.
    """
    body: list[tuple[int, str, str, str]] = []
    inside = False
    for line in disassembly.splitlines():
        if (header := function_header(line)) is not None:
            inside = header == function
            continue
        if inside and (found := instruction_line(line)) is not None:
            pc, raw = found
            op, args = assembly(raw)
            body.append((pc, op, args, line.strip()))
    if not body:
        raise ScopeError(f"no function <{function}> in the disassembly")
    calls = [i for i, (_, op, args, _) in enumerate(body) if op in ("jal", "jalr", "call", "tail")
             and f"<{callee}>" in args]  # fmt: skip
    if len(calls) != 1:
        raise ScopeError(f"<{function}> calls <{callee}> {len(calls)} times; the timed window needs exactly one call")
    (call,) = calls
    before = [i for i in range(call) if _reads_cycles(body[i][1], body[i][2])]
    after = [i for i in range(call + 1, len(body)) if _reads_cycles(body[i][1], body[i][2])]
    if not before or not after:
        raise ScopeError(f"no cycle-counter read on both sides of the call to <{callee}> in <{function}>")
    begin, end = body[before[-1]], body[after[0]]
    return {"function": function, "callee": callee, "begin_pc": begin[0], "end_pc": end[0],
            "lines": [begin[3], body[call][3], end[3]]}  # fmt: skip


def read_window(tools, elf: Path, **names) -> dict[str, Any]:
    """:func:`counter_window` of a linked ELF; raises ScopeError or ToolsMissing."""
    objdump = tools.bin / OBJDUMP if tools is not None else None
    if objdump is None or not objdump.is_file():
        raise ToolsMissing(f"no {OBJDUMP} in the RISC-V toolchain")
    proc = subprocess.run([str(objdump), "-d", "--no-show-raw-insn", str(elf)], capture_output=True,
                          text=True, timeout=120, stdin=subprocess.DEVNULL, env=cpu_pool.child_env())  # fmt: skip
    if proc.returncode != 0:
        raise ScopeError(f"objdump failed: {proc.stderr.strip()[-200:]}")
    return counter_window(proc.stdout, **names)


def scope_binding(window: dict[str, Any], *, elf_sha256: str, scope_sha256: str) -> tuple[dict, dict]:
    """(binding, evidence) for ``window``: the binding names the evidence by its sha256.

    The harness embeds its inputs in the ELF, so the input identity is the ELF's.
    """
    evidence = {"schema": "merlin.oot.spike_timing_scope_evidence", "elf_sha256": elf_sha256, **window}
    binding = {
        "schema": SCOPE_SCHEMA, "elf_sha256": elf_sha256, "input_sha256": elf_sha256, "scope_sha256": scope_sha256,
        "begin_pc": window["begin_pc"], "end_pc": window["end_pc"], "occurrence": 0,
        "evidence_sha256": hashlib.sha256(_canonical(evidence)).hexdigest(),
    }  # fmt: skip
    return binding, evidence


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=1) + "\n").encode()


# ---- the report -------------------------------------------------------------------------------


def summarize(report: dict[str, Any], path: Path | None = None, *, model_path=None) -> dict[str, Any]:
    """The profile of one run: the window's estimate, busy cycles per unit and instruction classes.

    ``estimated_cycles`` is None unless the report says its timing is complete. Busy cycles are
    the model's reservations per resource within the window (they overlap; they do not sum to
    the estimate). Zero counts are left out.
    """
    if report.get("schema") != REPORT_SCHEMA:
        raise ValueError(f"not a {REPORT_SCHEMA} report: {report.get('schema')!r}")
    complete = bool(report.get("timing_complete"))
    windows = report.get("counter_windows") or []
    binding = report.get("scope_binding") or {}
    window = windows[binding.get("occurrence", 0)] if len(windows) > binding.get("occurrence", 0) else {}
    observation = report.get("feature_observation") or {}
    counts = report.get("feature_counts") or {}
    classes = observation.get("primary_cpu_features") or sorted(k for k in counts if k.count(".") == 1)
    scoped = report.get("scoped_resource_activity") or {}
    busy = {r["name"]: r["busy_unit_cycles"] for r in scoped.get("resources") or []
            if complete and scoped.get("complete") is not False and r.get("busy_unit_cycles")}
    unresolved = list(dict.fromkeys([*(report.get("unresolved") or []), *(observation.get("unresolved") or [])]))
    profile = {
        "estimated_cycles": report.get("estimated_cycles") if complete else None,
        "timing_complete": complete,
        "engine_qualification": report.get("engine_qualification"),
        "instructions": window.get("instructions", observation.get("scope_instructions")),
        "busy_cycles": busy,
        "instruction_classes": {c: counts[c] for c in classes if counts.get(c)},
        "target_commands": {key.removeprefix("target.class."): value for key, value in counts.items()
                            if key.startswith("target.class.") and value},
        "model_sha256": report.get("model_sha256"),
        "report": str(path) if path else None,
    }
    if complete:
        from merlin.oot.engines.drivers.activity import analyze

        activity = analyze(report, model_path=model_path, directory=path.parent if path else None)
        if activity:
            profile["activity"] = activity
            if "resources" in activity["missing"]:
                profile["busy_cycles"] = {}
    if unresolved:
        profile["unresolved"] = unresolved[:8]
        # Only expose a stable category to author feedback. Raw diagnostics
        # may include grader paths. Full and partial writes share this epoch.
        if "typed masked-write source epoch intersects unsupported external shared-cache service before full fence" in unresolved:
            profile["timing_refusal"] = "write_epoch_shared_cache"
        elif "posted LOAD requires source-bound local packet mapping" in unresolved:
            profile["timing_refusal"] = "load_packet_mapping"
    return profile


# ---- the engine -------------------------------------------------------------------------------


@register
class AnnotatedSpike(Engine):
    driver = "annotated-spike"

    def files(self) -> dict[str, Path]:
        """The declared build's files; raises ToolsMissing when one is absent."""
        missing = [role for role in ROLES if role not in self.option.binaries]
        if missing:
            raise ToolsMissing(f"{self.option.where} declares no {', '.join(missing)}")
        return {role: self.option.locate(role) for role in ROLES}

    def binaries(self, tools) -> dict[str, Path]:
        return self.files()

    def scope(self) -> tuple[str, str]:
        scope = self.option.run.get("scope") or {}
        return scope.get("function", "main"), scope.get("callee", "forward")

    def check_available(self, tools) -> None:
        # Scope binding is per ELF. Preflight validates the build and the profile first.
        self._command_prefix(None)

    def _command_prefix(self, isa):
        files, run = self.files(), self.option.run
        model = json.loads(files["model"].read_text())
        argv = [str(files["spike"]), f"--extlib={files['extension']}", f"--extlib={files['provider']}",
                *([f"--extension={run['extension']}"] if run.get("extension") else []), "-p1",
                f"--isa={isa or run.get('isa') or model['cpu']['isa']}",
                *([run["memory"]] if run.get("memory") else [])]  # fmt: skip
        return argv, files["model"]

    def command(self, tools, elf: Path, *, isa: str | None = None,
                scope_path: Path | None = None, report_path: Path | None = None) -> list[str]:
        argv, model = self._command_prefix(isa)
        scope = scope_path or elf.parent / SCOPE
        if not scope.is_file():
            raise ScopeError("Annotated Spike requires a bound timing window")
        binding = json.loads(scope.read_text())
        argv += [f"--timing-model={model}", f"--timing-report={report_path or elf.parent / REPORT}",
                 f"--timing-scope-binding={scope}", f"--timing-input-sha256={binding['input_sha256']}"]
        return [*argv, *self.args(elf)]

    def bind(self, tools, job: Job) -> dict[str, Any]:
        """Write the scope binding (and its evidence) for ``job``'s ELF; raises ScopeError or ToolsMissing."""
        function, callee = self.scope()
        window = read_window(tools, job.elf, function=function, callee=callee)
        model = json.loads(self.files()["model"].read_text())
        elf_sha256 = sha256_file(job.elf)
        binding, evidence = scope_binding(window, elf_sha256=elf_sha256, scope_sha256=model["domain"]["scope_sha256"])
        (job.elf.parent / EVIDENCE).write_bytes(_canonical(evidence))
        (job.elf.parent / SCOPE).write_text(json.dumps(binding) + "\n")
        return binding

    def run_one(self, tools, job: Job, timeout_s: float) -> None:
        for name in (SCOPE, EVIDENCE, REPORT, f"{REPORT}.partial", STARTUP_REPORT, TIMEOUT_RECEIPT):
            (job.elf.parent / name).unlink(missing_ok=True)
        if job.outcome.profile.pop("timeout_receipt", None) is not None:
            job.outcome.profile.pop("unresolved", None)
        try:
            self.bind(tools, job)
        except ScopeError as exc:
            job.outcome.passed, job.outcome.cycles = False, None
            job.outcome.detail = f"cannot bind timing window: {exc}"
            job.outcome.profile = {"timing_complete": False, "report": None, "unresolved": [str(exc)]}
            return
        super().run_one(tools, job, timeout_s)
        self.finish(job)

    def finish(self, job: Job) -> None:
        """Use only the observer estimate, including when a command trace was requested."""
        outcome = job.outcome
        if outcome.passed is None:
            self._record_timeout(job)
            return
        estimate = outcome.profile.get("estimated_cycles")
        outcome.cycles = estimate
        if not outcome.passed:
            return
        if estimate is not None:
            outcome.detail = f"{estimate} cycles (cycle-approx)"
            return
        reasons = outcome.profile.get("unresolved") or ["timing incomplete"]
        more = f" (+{len(reasons) - 1} more in {REPORT})" if len(reasons) > 1 else ""
        outcome.detail = f"correct; no cycle estimate: {reasons[0] + more}"

    def _record_timeout(self, job: Job) -> None:
        path = job.elf.parent / REPORT
        observer_report = None
        if path.is_file():
            observer_report = path
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                record = None
            if (isinstance(record, dict) and record.get("schema") == REPORT_SCHEMA
                    and record.get("status") == "running" and record.get("timing_complete") is False):
                observer_report = path.rename(path.with_name(STARTUP_REPORT))
        receipt = path.with_name(TIMEOUT_RECEIPT)
        write_pretty_json(receipt, {
            "schema": "merlin.oot.spike_timing_timeout.v1",
            "status": "timed_out",
            "timeout_s": job.outcome.profile["timeout_s"],
            "console": f"{self.name}.log",
            "scope_binding": SCOPE if (job.elf.parent / SCOPE).is_file() else None,
            "observer_report": None if observer_report is None else observer_report.name,
        })
        job.outcome.profile.update(estimated_cycles=None, timing_complete=False, report=None,
                                   timeout_receipt=str(receipt), unresolved=["timing process timed out"])

    def profile(self, job: Job, log: str) -> dict[str, Any]:
        path = job.elf.parent / REPORT
        if not path.is_file():
            reason = "no timed window" if not (job.elf.parent / SCOPE).is_file() else "no timing report"
            return {"estimated_cycles": None, "timing_complete": False, "report": None, "unresolved": [reason]}
        try:
            return summarize(json.loads(path.read_text()), path, model_path=self.files()["model"])
        except (ValueError, KeyError, TypeError) as exc:
            return {"estimated_cycles": None, "timing_complete": False, "report": str(path),
                    "unresolved": [f"unreadable report: {exc}"]}  # fmt: skip

