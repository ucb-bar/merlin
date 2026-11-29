"""Annotated Spike (``spike-timing``): Spike with a timing model that estimates the timed window's cycles.

A fork of Spike (git@github.com:copparihollmann/riscv-isa-sim-gemmini.git) that observes
every executed instruction, and each Gemmini command through a separate provider library,
against a resource and price model, and estimates the target cycles of one window. It does
not change execution or the guest's ``mcycle``: correctness comes from the harness's output
under Spike's functional model, and the cycle count is the model's estimate for the
instructions between the harness's two ``csrr mcycle`` reads around ``forward()``.

Fidelity ``approximate``: a fast estimate for feedback (milliseconds for a small program),
not a measurement. No timing profile has passed the fork's held-out accuracy gates
(``engine_qualification: not_established``); grade cycles on an ``rtl`` or ``fpga`` engine.

``$MERLIN_EXT_SPIKE_TIMING`` (environment or ``.env``) names a directory with:

``spike``                  the observer build (``timing/build.py``)
``libtiming_provider.so``  the target's timing provider (the source-service provider)
``model.json``             the timing profile (``merlin.annotated_spike_model.v1``)
``lib<target>.so``         the functional extension the profile was bound to

The profile pins the spike source identity and the digests of both libraries, in load
order; any other build runs functionally but reports no estimate. Each job writes:

``spike-timing-scope.json``           ``merlin.spike_scope_binding.v1``: the two ``mcycle`` PCs
``spike-timing-scope-evidence.json``  the disassembly they were read from (its sha256 is the evidence)
``spike-timing.json``                 the engine's report (``merlin.annotated_spike_report.v2``)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from merlin.common.paths import env as config_env
from merlin.oot.engines import Engine, Job, ToolsMissing, register

ENV = "MERLIN_EXT_SPIKE_TIMING"
SCOPE, EVIDENCE, REPORT = "spike-timing-scope.json", "spike-timing-scope-evidence.json", "spike-timing.json"
SCOPE_SCHEMA = "merlin.spike_scope_binding.v1"
REPORT_SCHEMA = "merlin.annotated_spike_report.v2"
# The memory map of the profile's SoC (16 GiB of DRAM at 0x80000000), as the profile's runtime ran it.
MEMORY = "-m0x80000000:0x400000000"
OBJDUMP = "riscv64-unknown-elf-objdump"


class ScopeError(ValueError):
    """The ELF has no single timed window: one ``forward`` call bracketed by two ``mcycle`` reads."""


# ---- the timed window -------------------------------------------------------------------------

_FUNCTION = re.compile(r"^[0-9a-f]+ <(?P<name>[^>]+)>:\s*$")
# "    800027e0:\tb0002473          \tcsrr\ts0,mcycle" (the raw encoding is optional).
_INSN = re.compile(
    r"^\s*(?P<pc>[0-9a-f]+):\s+(?:[0-9a-f]{4}(?:[0-9a-f]{4}| [0-9a-f]{4})?\s+)?(?P<op>\S+)\s*(?P<args>.*)$"
)


def _reads_mcycle(op: str, args: str) -> bool:
    operands = [a.strip() for a in args.split("#")[0].split(",")]
    return op in ("csrr", "csrrs") and len(operands) >= 2 and operands[1] == "mcycle"


def counter_window(disassembly: str, *, function: str = "main", callee: str = "forward") -> dict[str, Any]:
    """The ``mcycle`` reads around the one call to ``callee`` in ``function``, from ``objdump -d`` text.

    Returns the begin and end PCs and the disassembled lines (begin, call, end) they came from.
    """
    body: list[tuple[int, str, str, str]] = []
    inside = False
    for line in disassembly.splitlines():
        header = _FUNCTION.match(line)
        if header:
            inside = header["name"] == function
            continue
        found = _INSN.match(line) if inside else None
        if found:
            body.append((int(found["pc"], 16), found["op"], found["args"].strip(), line.strip()))
    if not body:
        raise ScopeError(f"no function <{function}> in the disassembly")
    calls = [i for i, (_, op, args, _) in enumerate(body) if op in ("jal", "jalr", "call", "tail")
             and f"<{callee}>" in args]  # fmt: skip
    if len(calls) != 1:
        raise ScopeError(f"<{function}> calls <{callee}> {len(calls)} times; the timed window needs exactly one call")
    (call,) = calls
    before = [i for i in range(call) if _reads_mcycle(body[i][1], body[i][2])]
    after = [i for i in range(call + 1, len(body)) if _reads_mcycle(body[i][1], body[i][2])]
    if not before or not after:
        raise ScopeError(f"no csrr mcycle on both sides of the call to <{callee}> in <{function}>")
    begin, end = body[before[-1]], body[after[0]]
    return {"function": function, "callee": callee, "begin_pc": begin[0], "end_pc": end[0],
            "lines": [begin[3], body[call][3], end[3]]}  # fmt: skip


def scope_binding(window: dict[str, Any], *, elf_sha256: str, scope_sha256: str) -> tuple[dict, dict]:
    """(binding, evidence) for ``window``: the binding names the evidence by its sha256.

    The harness embeds its inputs in the ELF, so the input identity is the ELF's.
    """
    evidence = {"schema": "merlin.oot.spike_timing_scope_evidence.v1", "elf_sha256": elf_sha256, **window}
    binding = {
        "schema": SCOPE_SCHEMA, "elf_sha256": elf_sha256, "input_sha256": elf_sha256, "scope_sha256": scope_sha256,
        "begin_pc": window["begin_pc"], "end_pc": window["end_pc"], "occurrence": 0,
        "evidence_sha256": hashlib.sha256(_canonical(evidence)).hexdigest(),
    }  # fmt: skip
    return binding, evidence


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=1) + "\n").encode()


# ---- the report -------------------------------------------------------------------------------


def summarize(report: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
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
    busy = {r["name"]: r["busy_unit_cycles"] for r in scoped.get("resources") or [] if r.get("busy_unit_cycles")}
    unresolved = list(dict.fromkeys([*(report.get("unresolved") or []), *(observation.get("unresolved") or [])]))
    profile = {
        "estimated_cycles": report.get("estimated_cycles") if complete else None,
        "timing_complete": complete,
        "engine_qualification": report.get("engine_qualification"),
        "instructions": window.get("instructions", observation.get("scope_instructions")),
        "busy_cycles": busy,
        "instruction_classes": {c: counts[c] for c in classes if counts.get(c)},
        "model_sha256": report.get("model_sha256"),
        "report": str(path) if path else None,
    }
    if unresolved:
        profile["unresolved"] = unresolved[:8]
    return profile


# ---- the engine -------------------------------------------------------------------------------


def _build() -> Path:
    root = config_env(ENV)
    if not root:
        raise ToolsMissing(f"no spike-timing build: set {ENV} (environment or .env) to its directory")
    return Path(root)


class SpikeTiming(Engine):
    name = "spike-timing"
    fidelity = "approximate"

    def files(self, target: str) -> dict[str, Path]:
        """The build's files for ``target``; raises ToolsMissing when one is absent."""
        root = _build()
        files = {"spike": root / "spike", "provider": root / "libtiming_provider.so", "model": root / "model.json",
                 "extension": root / f"lib{target}.so"}  # fmt: skip
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise ToolsMissing(f"incomplete spike-timing build in {root} (${ENV}): no {', '.join(missing)}")
        return files

    def binaries(self, tools, target: str) -> dict[str, Path]:
        """The pinned files keyed as in ``pins/spike-timing.json``: the simulator and the target's extension."""
        files = self.files(target)
        return {"*": files["spike"], target: files["extension"]}

    def command(self, tools, elf: Path, target: str, *, isa: str | None = None) -> list[str]:
        files = self.files(target)
        model = json.loads(files["model"].read_text())
        argv = [str(files["spike"]), f"--extlib={files['extension']}", f"--extlib={files['provider']}",
                f"--extension={target}", "-p1", f"--isa={isa or model['cpu']['isa']}", MEMORY]  # fmt: skip
        scope = elf.parent / SCOPE
        if scope.is_file():  # without a binding the model refuses to time, so run functionally
            binding = json.loads(scope.read_text())
            argv += [f"--timing-model={files['model']}", f"--timing-report={elf.parent / REPORT}",
                     f"--timing-scope-binding={scope}", f"--timing-input-sha256={binding['input_sha256']}"]  # fmt: skip
        return [*argv, str(elf)]

    def bind(self, tools, job: Job) -> dict[str, Any]:
        """Write the scope binding (and its evidence) for ``job``'s ELF; raises ScopeError or ToolsMissing."""
        objdump = tools.bin / OBJDUMP
        if not objdump.is_file():
            raise ToolsMissing(f"no {OBJDUMP} in {tools.bin}")
        proc = subprocess.run([str(objdump), "-d", "--no-show-raw-insn", str(job.elf)], capture_output=True,
                              text=True, timeout=120, stdin=subprocess.DEVNULL)  # fmt: skip
        if proc.returncode != 0:
            raise ScopeError(f"objdump failed: {proc.stderr.strip()[-200:]}")
        model = json.loads(self.files(job.target)["model"].read_text())
        elf_sha256 = hashlib.sha256(job.elf.read_bytes()).hexdigest()
        binding, evidence = scope_binding(counter_window(proc.stdout), elf_sha256=elf_sha256,
                                          scope_sha256=model["domain"]["scope_sha256"])  # fmt: skip
        (job.elf.parent / EVIDENCE).write_bytes(_canonical(evidence))
        (job.elf.parent / SCOPE).write_text(json.dumps(binding) + "\n")
        return binding

    def run_one(self, tools, job: Job, timeout_s: float) -> None:
        for name in (SCOPE, EVIDENCE, REPORT, f"{REPORT}.partial"):
            (job.elf.parent / name).unlink(missing_ok=True)
        unbound = ""
        try:
            self.bind(tools, job)
        except ScopeError as exc:
            unbound = str(exc)
        super().run_one(tools, job, timeout_s)
        outcome = job.outcome
        estimate = outcome.profile.get("estimated_cycles")
        outcome.cycles = estimate
        if not outcome.passed:
            return
        if estimate is not None:
            outcome.detail = f"{estimate} cycles (approximate)"
            return
        reasons = outcome.profile.get("unresolved") or ["timing incomplete"]
        more = f" (+{len(reasons) - 1} more in {REPORT})" if len(reasons) > 1 else ""
        outcome.detail = f"correct; no cycle estimate: {unbound or reasons[0] + more}"

    def profile(self, job: Job, log: str) -> dict[str, Any]:
        path = job.elf.parent / REPORT
        if not path.is_file():
            reason = "no timed window" if not (job.elf.parent / SCOPE).is_file() else "no timing report"
            return {"estimated_cycles": None, "timing_complete": False, "report": None, "unresolved": [reason]}
        try:
            return summarize(json.loads(path.read_text()), path)
        except (ValueError, KeyError, TypeError) as exc:
            return {"estimated_cycles": None, "timing_complete": False, "report": str(path),
                    "unresolved": [f"unreadable report: {exc}"]}  # fmt: skip


register(SpikeTiming())
