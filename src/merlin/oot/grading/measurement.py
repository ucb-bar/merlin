"""Resume a named measurement from its evaluator-owned case receipts."""

import json
import math
import os
import shutil
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from merlin.common import cache
from merlin.common.digest import canonical_sha256, is_sha256
from merlin.infra.build_receipts import FRESH_ENV
from merlin.oot.engines import Outcome

INDEX = "measurement.json"
SCHEMA = "merlin.oot.measurement.v1"
PENDING_METRIC = "measurement_incomplete"
FIRST_PROTOCOL = "merlin.first_complete_measure_once.v1"
WARM_PROTOCOL = "merlin.warm_once_complete_measure_once.v1"
_IGNORE = shutil.ignore_patterns(".git", ".build", "build", "out", "__pycache__", ".pytest_cache")
_ACTIVE = {"compiling", "queued", "simulating"}


def invocation_protocol(invocation, *, default_warm):
    """First means no preceding call. It makes no assumption about cache contents."""
    if invocation not in (None, "first", "warm"):
        raise ValueError("expected first or warm invocation")
    warm = default_warm if invocation is None else invocation == "warm"
    return WARM_PROTOCOL if warm else FIRST_PROTOCOL


def compiler_identity(repo, commit=None):
    return commit or cache.tree_digest(repo, ignore=_IGNORE)


def design_identity(spec):
    """Pin the authored views and the final platform before authoring starts."""
    spec = Path(spec)
    hardware = spec.parent / "sims" / "fpga-sim.json"
    return {"spec": compiler_identity(spec), "fpga": cache.sha256(hardware) if hardware.is_file() else None}


def retryable(outcome):
    return outcome.passed is None or outcome.cycles is None and (outcome.passed or "with no result" in outcome.detail)


def status(passed, cycles):
    return ("not_measured" if passed is None else "failed" if not passed
            else "timed" if genuine_cycles(cycles) else "untimed")


def toolchain_identity(tools):
    from merlin.runtime.artifact import llvm_tool

    binaries = [tools.cc, tools.objcopy, tools.bin / "riscv64-unknown-elf-objdump"]
    for name in ("clang", "mlir-opt", "mlir-translate", "llc"):
        binaries.append(llvm_tool(name))
    if tools.profile and tools.profile.optimize_host_ir:
        binaries.append(llvm_tool("opt"))
    paths = ("env", "benchmarks/common") if tools.native is None else (*tools.native.startup, tools.native.linker_script)
    with cache.batched():
        return {"tools": {str(path): cache.sha256(path) for path in binaries},
                "startup": [compiler_identity(tools.tests / name) if (tools.tests / name).is_dir()
                            else cache.sha256(tools.tests / name) for name in paths]}


def final_evaluation() -> bool:
    return "1" in (os.getenv("MERLIN_FINAL"), os.getenv("MERLIN_FROZEN_EVALUATION"))


def fresh() -> bool:
    """Bypass persistent development receipts. Final evaluations also isolate lanes."""
    return final_evaluation() or os.getenv(FRESH_ENV) == "1"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    cache.write_artifact(path, (json.dumps(value, indent=2) + "\n").encode())


def genuine_cycles(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def verify_replays(stage, verdict, *, required=False):
    """Match fresh objective replays to the promoted run and report timing drift."""
    metrics = verdict["metrics_by_tier"]
    replays = {t.removeprefix("replay-"): v for t, v in metrics.items() if t.startswith("replay-")}
    if not required and not replays:
        return {}
    objective = stage["plan"]["objective"]
    if not objective or replays.keys() != {objective["tier"], *objective.get("also", ())}:
        raise ValueError("frozen replay differs from the scored objective")
    changes = {}
    for tier, replay in replays.items():
        original = stage.get("measured", {}).get(tier, {})
        cases = replay.get("cycles_by_program")
        prior = original.get("cycles_by_program")
        checks = [c["name"].partition("/")[2] for c in verdict["checks"]
                  if c["name"].partition("/")[0] == f"replay-{tier}"]
        identity = ("workload_sha256", "invocation_protocol", "engine_build", "fidelity")
        if (not is_sha256(replay.get("workload_sha256"))
                or replay.get("invocation_protocol") not in (FIRST_PROTOCOL, WARM_PROTOCOL)
                or replay.get("fidelity") != "cycle-approx" or not replay.get("engine_build")
                or any(replay.get(k) != original.get(k) for k in identity)
                or not isinstance(cases, dict) or not cases or not isinstance(prior, dict)
                or len(checks) != len(cases) or set(checks) != cases.keys() or cases.keys() != prior.keys()
                or not all(genuine_cycles(n) for series in (cases, prior) for n in series.values())):
            raise ValueError(f"{tier}: frozen replay changed the workloads, simulator or protocol, or lacks timings")
        changes[tier] = {name: cases[name] - prior[name] for name in cases if cases[name] != prior[name]}
    return changes


@contextmanager
def claim(directory):
    """Serialize access before extracting revisions or writing measurement outputs."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".measurement.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"measurement already active in {directory}") from exc
        yield


def open_measurement(directory, identity):
    manifest = directory / INDEX
    document = {"schema": SCHEMA, "identity": identity}
    fingerprint = canonical_sha256(document)
    if manifest.exists():
        if read(manifest)["sha256"] != fingerprint:
            raise ValueError(f"measurement inputs changed in {directory}; use a new output directory")
    else:
        entries = {p.name for p in directory.iterdir()} - {".measurement.lock", "revisions"}
        if entries:
            raise ValueError(f"expected an empty measurement directory: {directory}")
    write(manifest, document | {"sha256": fingerprint, "pid": os.getpid(), "start": _process_start(os.getpid())})
    return Measurement(directory, fingerprint)


class Measurement:
    def __init__(self, root, fingerprint):
        self.root = root
        self.fingerprint = fingerprint

    def update(self, side, index, case, status, *, outcome=None, scope=None):
        path = self.root / "receipts" / side / f"{index:04d}.json"
        row = {"measurement_sha256": self.fingerprint, "side": side, "case": case, "status": status,
               "updated": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
        if outcome is not None:
            row["outcome"] = asdict(outcome)
        if scope is not None:
            row["scope"] = scope
        write(path, row)

    def completed(self, side, index, case):
        path = self.root / "receipts" / side / f"{index:04d}.json"
        if not path.is_file():
            return None
        row = read(path)
        if (row["status"] != "finished" or row["measurement_sha256"] != self.fingerprint or row["case"] != case):
            return None
        outcome = Outcome(**row["outcome"])
        if not outcome.elf:
            return None
        try:
            if cache.sha256(Path(outcome.elf)) != outcome.sha256:
                return None
        except OSError:
            return None
        outcome.reused = True
        return outcome

    def finish(self, side, index, case, outcome):
        """Accept only complete timing evidence for the ELF whose outputs passed."""
        path = outcome.profile.get("report")
        try:
            timing = read(Path(path)) if path else {}
        except (OSError, ValueError):
            timing = {}
        scope = counter_scope(timing)
        complete = (outcome.passed and genuine_cycles(outcome.cycles) and timing.get("timing_complete") is True
                    and timing.get("estimated_cycles") == outcome.cycles
                    and timing.get("execution_completed") is True
                    and timing.get("elf_sha256") == scope.get("elf_sha256") == outcome.sha256
                    and outcome.sha256 is not None)
        if outcome.passed and not complete:
            outcome.cycles = None
            outcome.detail += "; no complete ELF-bound timing receipt"
        status = "finished" if complete else "retryable" if retryable(outcome) else "failed"
        self.update(side, index, case, status, outcome=outcome, scope=scope)


def describe(directory):
    manifests = list((directory / "oot-run").glob("*/measurement.json"))
    manifests += list(directory.glob("final/*/oot-run/*/measurement.json"))
    manifests += list(directory.glob("stages/*/grades/*/oot-run/*/measurement.json"))
    manifests += list(directory.glob("stages/*/gen-*/arm-*/oot-run/*/measurement.json"))
    for manifest in sorted(manifests):
        yield from _describe(manifest)
    if (directory / INDEX).is_file():
        yield from _describe(directory / INDEX)


def _describe(manifest):
    session = read(manifest)
    live = session.get("start") is not None and session["start"] == _process_start(session["pid"])
    status = {}
    for path in sorted(manifest.parent.glob("receipts/*/*.json")):
        row = read(path)
        status.setdefault(row["side"], []).append(row)
    name = manifest.parent.name
    for side, rows in status.items():
        counts = Counter("interrupted" if row["status"] in _ACTIVE and not live else row["status"] for row in rows)
        current = ", ".join(row["case"] for row in rows if row["status"] in _ACTIVE)
        summary = ", ".join(f"{count} {state}" for state, count in sorted(counts.items()))
        yield f"{name} {side}: {summary}" + (f" ({current})" if current else "")
    if not status:
        yield f"{name}: " + ("preparing measurement" if live else "interrupted before measurement")


def _process_start(pid):
    """Use PID and process start ticks so a reused PID cannot hide stale work."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return fields[19] if fields[0] != "Z" else None
    except (OSError, IndexError):
        return None


def counter_scope(timing):
    """Return the declared counter binding when the engine observed that window."""
    scope = timing.get("scope_binding") or {}
    occurrence = scope.get("occurrence", 0)
    windows = timing.get("counter_windows") or []
    window = windows[occurrence] if type(occurrence) is int and 0 <= occurrence < len(windows) else {}
    return scope if all(key in scope and scope[key] == window.get(key) for key in ("begin_pc", "end_pc")) else {}
