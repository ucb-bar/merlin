"""Reuse only the execution of an identical, self-checking development ELF.

Compilation, admission and post-execution checks still run on each snapshot.
A failed attempt can suppress duplicate work briefly but never supplies a score.
"""

from __future__ import annotations

import os
import time
from fcntl import LOCK_EX, flock
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.infra.build_receipts import ENV
from merlin.oot.engines.base import read_result
from merlin.oot.engines.drivers import annotated_spike as spike
from merlin.oot.grading import measurement

RETRY_AFTER_S = 3600


def directory(choice, kind: str) -> Path | None:
    path = os.environ.get(ENV)
    if (
        not path
        or kind not in {"dense", "performance", "functional", "residual-blocks"}
        or measurement.fresh()
        or choice.engine.driver != "annotated-spike"
        or choice.engine.batch != 1
        or not choice.engine_build.get("pinned")
    ):
        return None
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _valid(report, log, binding, model, engine):
    return (
        report.get("execution_completed") is True
        and report.get("functional_status") == "PASS"
        and report.get("raw_functional_exit_code") == 0
        and report.get("timing_complete") is True
        and measurement.genuine_cycles(report.get("estimated_cycles"))
        and report.get("elf_sha256") == binding["elf_sha256"]
        and report.get("input_sha256") == binding["input_sha256"]
        and report.get("model_sha256") == model
        and report.get("scope_binding") == binding
        and read_result(log, 0, engine)[0]
    )


def execute(job, choice, tools, timeout_s, root, policy, *, priority=None):
    """Serialize identical jobs before taking CPU slots. Publish validated successes atomically."""
    engine, outcome = choice.engine, job.outcome
    binding = engine.bind(tools, job)
    if binding["elf_sha256"] != outcome.sha256:
        raise ValueError("linked ELF changed before evaluation")
    pins = choice.engine_build["sha256"]
    identity = {
        "schema": "merlin.development_execution.v1",
        "target": job.target,
        "isa": job.isa,
        "engine": engine.name,
        "pins": pins,
        "settings": engine.option.run,
        "scope": binding,
        "timeout": timeout_s,
        "policy": policy,
        "grader": sha256_file(Path(__file__)),
        "observer": sha256_file(Path(spike.__file__)),
    }
    key = canonical_sha256(identity)
    path = root / f"{key}.json"
    log_file = job.dest / f"{engine.name}.log"
    report_file = job.dest / spike.REPORT
    started = time.monotonic()
    with path.with_suffix(".lock").open("a") as lease:
        flock(lease, LOCK_EX)
        event = {
            "key": key,
            "wait_s": round(time.monotonic() - started, 3),
            "status": "executed",
        }
        try:
            record = measurement.read(path)
            if record["digest"] != canonical_sha256(record["payload"]):
                raise ValueError("receipt checksum mismatch")
            data = record["payload"]
            if canonical_sha256(data["identity"]) != key:
                raise ValueError("receipt identity mismatch")
            if data["status"] == "timeout":
                if 0 <= time.time() - data["at"] < RETRY_AFTER_S:
                    event.update(
                        status="timeout_backoff", retry_at=data["at"] + RETRY_AFTER_S
                    )
                    outcome.passed, outcome.cycles = False, None
                    outcome.detail = f"{engine.name}: identical ELF timed out after {timeout_s:g}s (retry pending)"
                    outcome.profile.update(
                        execution=event,
                        timing_complete=False,
                        estimated_cycles=None,
                        timeout_s=timeout_s,
                        unresolved=[outcome.detail],
                    )
                    return
            elif data["status"] == "passed" and _valid(
                data["report"], data["log"], binding, pins["model"], engine.name
            ):
                profile = spike.summarize(data["report"], report_file, model_path=engine.files()["model"] if isinstance(engine, spike.AnnotatedSpike) else None)
                measurement.write(report_file, data["report"])
                log_file.write_text(data["log"])
                outcome.passed, outcome.reused = True, True
                outcome.cycles = profile["estimated_cycles"]
                outcome.detail = f"{outcome.cycles} cycles (identical checked ELF)"
                event.update(status="reused", saved_s=data["seconds"])
                outcome.profile.update(profile, execution=event)
                return
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
            pass  # Missing or corrupt evidence requires fresh execution.

        with engine.hold(priority=priority, label=f"{engine.name} {outcome.program}"):
            start = time.monotonic()
            engine.execute(tools, [job], timeout_s)
            seconds = time.monotonic() - start
        outcome.seconds = round(outcome.seconds + seconds, 2)
        outcome.profile["execution"] = event
        data = {"identity": identity, "seconds": seconds, "at": time.time()}
        if outcome.profile.get("timeout_s") == timeout_s and not outcome.passed:
            data.update(status="timeout")
        elif outcome.passed and outcome.profile.get("timing_complete") is True:
            report, log = measurement.read(report_file), log_file.read_text()
            if (
                not _valid(report, log, binding, pins["model"], engine.name)
                or report["estimated_cycles"] != outcome.cycles
            ):
                return
            data.update(status="passed", report=report, log=log)
        else:
            return
        measurement.write(path, {"payload": data, "digest": canonical_sha256(data)})
