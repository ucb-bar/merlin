"""Sample a staged study without exposing private results to author processes."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from merlin.agent.codex.accounting import reconcile_rounds, saved_reading
from merlin.agent.state import STATE_FILE
from merlin.common import cpu_pool
from merlin.common.digest import is_sha256, sha256_file

log = logging.getLogger("merlin.agent")


def process_seconds(root: int) -> float:
    """Linux process tree, including reaped children via cutime/cstime. Sampled, not billing data."""
    ticks = 0
    pending = [root]
    visited = set()
    while pending:
        pid = pending.pop()
        if pid in visited:
            continue
        visited.add(pid)
        directory = Path("/proc") / str(pid)
        try:
            # Only children of the process running this arm are in scope.
            for thread in (directory / "task").iterdir():
                try:
                    pending.extend(map(int, (thread / "children").read_text().split()))
                except FileNotFoundError:
                    continue
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            ticks += sum(map(int, fields[11:15]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return ticks / os.sysconf("SC_CLK_TCK")


def trajectory(record):
    """Only independent integration decisions contribute to the promoted trajectory."""
    result = []
    for stage in record.get("stages", []):
        for generation in stage.get("generations", []):
            team = generation.get("team", {})
            for proposal in team.get("proposals", {}).values():
                if proposal.get("status") == "accepted":
                    result.append(
                        {
                            "stage": stage["name"],
                            "time": proposal["decided_at"],
                            "commit": proposal["combined"],
                            "scores": proposal["scores"],
                        }
                    )
    return sorted(result, key=lambda row: row["time"])


@contextmanager
def monitor(root: Path, interval: int):
    if not interval:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    pid, capacity = os.getpid(), cpu_pool.capacity()
    start, initial = time.monotonic(), process_seconds(pid)
    stop = threading.Event()

    def sample():
        try:
            status = cpu_pool.status()
            now = time.monotonic()
            elapsed = now - start
            used = process_seconds(pid) - initial
            row = {
                "time": time.time(),
                "pid": pid,
                "elapsed_s": round(elapsed, 3),
                "capacity": capacity,
                "cpu_s": round(used, 3),
                "held": status["held_cpus"],
                "queued": status["queued"],
            }
            stages = root / "stages.json"
            if stages.exists():
                record = json.loads(stages.read_text())
                points = trajectory(record)
                row.update(
                    accepted=len(points),
                    latest=points[-1] if points else None,
                    stages={s["name"]: s["status"] for s in record["stages"]},
                )
            with (root / "utilization.jsonl").open("a") as output:
                output.write(json.dumps(row) + "\n")
        except (OSError, ValueError, KeyError):
            log.warning("Could not sample study utilization", exc_info=True)

    def record_samples():
        while not stop.wait(interval):
            sample()

    sample()
    thread = threading.Thread(
        target=record_samples, name="study-telemetry", daemon=True
    )
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()


def phase_totals(root: Path) -> dict:
    """Aggregate logged subprocess work. Elapsed seconds overlap across workers."""
    totals = {}
    excluded = {"workspace", "snapshot", "trees", "oot-run", "baseline", "final", "oot.git", ".git"}
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in excluded]
        if "phase-usage.jsonl" not in files:
            continue
        path = Path(folder) / "phase-usage.jsonl"
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue
                    try:
                        row = json.loads(line)
                        phase = row["phase"]
                        if phase == "reuse":
                            if row["step"] in {"lower", "object", "link", "proof"} and type(row["hit"]) is bool:
                                group = totals.setdefault("reuse", {}).setdefault(row["step"], {"hits": 0, "misses": 0})
                                group["hits" if row["hit"] else "misses"] += 1
                            continue
                        if phase == "slot":
                            wait, held = float(row["wait_s"]), float(row["held_s"]) * int(row["cpus"])
                            group = totals.setdefault(phase, dict(count=0, wait_s=0., max_wait_s=0., held_cpu_s=0.))
                            group["count"] += 1
                            group["wait_s"] += wait
                            group["max_wait_s"] = max(group["max_wait_s"], wait)
                            group["held_cpu_s"] += held
                            if row.get("integration"):
                                group["integration_count"] = group.get("integration_count", 0) + 1
                                group["integration_wait_s"] = group.get("integration_wait_s", 0.) + wait
                                group["integration_cpu_s"] = group.get("integration_cpu_s", 0.) + held
                            continue
                        if phase not in ("compile", "link", "simulate", "verify"):
                            continue
                        cpu = float(row["user_s"]) + float(row["system_s"])
                        elapsed = float(row["elapsed_s"])
                        failed = int(row["exit_code"] != 0)
                    except (TypeError, ValueError, KeyError):
                        continue
                    group = totals.setdefault(phase, dict(count=0, cpu_s=0., elapsed_s=0., failed=0))
                    group["count"] += 1
                    group["cpu_s"] += cpu
                    group["elapsed_s"] += elapsed
                    group["failed"] += failed
        except (OSError, UnicodeError):
            continue
    return totals


def _measurement_summary(result: dict) -> dict:
    """Separate partial timing coverage from the metrics of a passing grade."""
    metrics = result.get("metrics") or {}
    profiles = metrics.get("profile_by_program") or {}
    row = {
        "passed": result.get("passed"),
        "wall_s": result.get("wall_seconds"),
        "timed": sum(value is not None for value in (metrics.get("cycles_by_program") or {}).values()),
        "executions": dict(Counter(
            event["status"] for profile in profiles.values()
            if isinstance(profile, dict) and isinstance(event := profile.get("execution"), dict)
            and isinstance(event.get("status"), str)
        )),
    }
    proofs = Counter(
        "reused" if proof.get("reused") is True else proof["status"]
        for profile in profiles.values()
        if isinstance(profile, dict) and isinstance(proof := profile.get("program_result"), dict)
        and isinstance(proof.get("status"), str)
    )
    if proofs:
        row["proofs"] = dict(proofs)
    if result.get("passed") and not result.get("error"):
        row.update({k: metrics[k] for k in ("cycles", "peak_percent", "speedup") if k in metrics})
    return row


def _milestones(record, candidates):
    """Use the grader's clock for a result and the controller's clock for feedback and promotion."""
    result = {}
    for stage in record.get("stages", []):
        name = stage["name"]
        start = stage.get("authoring_started_at") or stage.get("started_at")
        if start is None:
            continue
        values = {"first_gate_pass": None, "first_score": None, "promoted_s": None}
        provisional = {}
        for candidate in candidates:
            if candidate["worker"].split("/", 1)[0] != name:
                continue
            for tier, row in candidate.get("first_cases", {}).items():
                elapsed = row["completed_at"] - start
                if elapsed < 0 or (tier in provisional and elapsed >= provisional[tier]["elapsed_s"]):
                    continue
                provisional[tier] = dict(worker=candidate["worker"], round=candidate["round"],
                                         program=row["program"], elapsed_s=round(elapsed, 3))
        if provisional:
            values["first_provisional_case"] = provisional
        if stage.get("promoted_at") and stage.get("commit"):
            values["promoted_s"] = round(stage["promoted_at"] - start, 3)
        rows = [c for c in candidates if c["worker"].split("/", 1)[0] == name
                and c["qualified"] and c["grader_finished_at"] is not None and c["grader_finished_at"] >= start]
        if rows:
            def gate_time(row):
                return row["gates_finished_at"] or row["grader_finished_at"]

            first = min(rows, key=gate_time)
            values["first_gate_pass"] = {
                "worker": first["worker"], "round": first["round"], "commit": first["commit"],
                "elapsed_s": round(gate_time(first) - start, 3), "upper_bound": first["gates_finished_at"] is None,
            }
        scored = [c for c in rows if c["objective_score"] is not None]
        if scored:
            first = min(scored, key=lambda row: row["grader_finished_at"])
            values["first_score"] = {
                "worker": first["worker"], "round": first["round"], "commit": first["commit"],
                "elapsed_s": round(first["grader_finished_at"] - start, 3), "score": first["objective_score"],
                "feedback_delay_s": first["feedback_delay_s"],
            }
        result[name] = values
    return result


def _first_cases(worker, row):
    """An individual timing can arrive before any complete, promotable grade."""
    from merlin.agent.nodes.steps.brief import _progress_rows
    from merlin.oot.grading.measurement import genuine_cycles

    cases = {}
    if row.get("digest"):
        folder = worker / "rounds" / f"{row['index']:03d}"
        for timing in _progress_rows(folder, row["digest"]):
            tier, stamp = timing["tier"], timing.get("completed_at")
            if genuine_cycles(stamp) and (tier not in cases or stamp < cases[tier]["completed_at"]):
                cases[tier] = dict(completed_at=stamp, program=timing["program"])
    return cases


def development_work(root: Path) -> dict | None:
    """Completed broker sessions. Replay elapsed times can overlap and are not CPU usage."""
    from merlin.common.disk import open_text

    counts = Counter()
    for pattern in ("*/gen-*/*/broker", "*/gen-*/recovery/*/broker"):
        for folder in (root / "stages").glob(pattern):
            for extension in ("", ".gz", ".zst"):
                path = folder / ("author.development.jsonl" + extension)
                if not path.is_file() or path.is_symlink():
                    continue
                try:
                    with open_text(path) as stream:
                        for line in stream:
                            if not line.endswith("\n"):
                                continue
                            batch = json.loads(line)
                            counts["sessions"] += 1
                            for job in batch["jobs"]:
                                counts["submitted"] += 1
                                counts["queue_seconds"] += job["queued_s"]
                                counts["job_seconds"] += job["running_s"]
                                counts["speculative"] += int(job["speculative"])
                                if job["finished"] is None:
                                    counts["cancelled" if job["started"] is not None else "never_started"] += 1
                                    counts["cancelled_seconds"] += job["running_s"]
                                else:
                                    counts["finished"] += 1
                                    counts["collected"] += int(job["collected"])
                                    counts["nonzero_exit"] += int(job["exit_code"] != 0)
                except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError):
                    counts["incomplete_logs"] += 1
    return dict(counts) or None


def summarize(root: Path, *, session_home: Path | None = None, state_file: str = STATE_FILE) -> dict:
    """Read live or completed study evidence. Keep local scores separate from promotions."""
    from merlin.agent.config import _objective
    from merlin.agent.nodes.steps.decide import objective_value
    from merlin.agent.nodes.steps.grade import Verdict

    record = json.loads((root / "stages.json").read_text())
    stages = {s["name"]: s for s in record.get("stages", [])}
    candidates = []
    overruns = []
    calls = Counter()
    usage = Counter()
    complete = True
    paths = [
        path
        for pattern in (f"*/gen-*/*/{state_file}", f"*/gen-*/recovery/*/{state_file}")
        for path in (root / "stages").glob(pattern)
    ]
    for path in sorted(paths):
        state = json.loads(path.read_text())
        complete &= state.get("usage_complete", True)
        usage.update(state.get("usage", {}))
        worker = path.parents[len(Path(state_file).parts) - 1]
        relative = worker.relative_to(root / "stages")
        stage = stages.get(relative.parts[0], {})
        plan = stage.get("plan", {})
        objective = _objective(plan.get("objective") or None)
        gates = set(stage.get("gates") or ())
        readings = reconcile_rounds(session_home, state) if session_home is not None else {}
        # A speculative turn after a stop still spends tokens. The aggregate state
        # already charges it, but it can never contribute a grade or milestone.
        occurrences = Counter()
        for row in state.get("overrun", ()):
            index = row["index"]
            occurrences[index] += 1
            reading = saved_reading(worker, row, overrun=occurrences[index])
            confirmed = row.get("usage") is not None and row.get("usage_complete", False)
            complete &= confirmed
            calls.update(row.get("tool_calls", {}))
            overruns.append({
                "worker": str(relative), "round": index, "occurrence": occurrences[index],
                "turn_status": row.get("turn_status"), "author_s": row.get("duration_s"),
                "usage": row.get("usage"), "usage_complete": confirmed,
                "counter_reconciled": bool(reading and reading.reconciled),
                "responses": [{"timestamp": stamp, **delta.to_dict()} for stamp, delta in reading.responses]
                    if reading else [],
            })
        for row in state["rounds"]:
            reading = readings.get(row["index"]) or saved_reading(worker, row)
            tokens = row.get("usage")
            source = "worker" if tokens is not None else None
            if tokens is None and reading and reading.usage:
                tokens = reading.usage.to_dict()
                usage.update(tokens)
                source = "session"
            calls.update(row.get("tool_calls", {}))
            complete &= tokens is not None and row.get("usage_complete", False)
            verdict = row.get("verdict") or {}
            checks = verdict.get("checks", [])
            finished, collected = row.get("grader_finished_at"), row.get("graded_at")
            checked = {c["name"].partition("/")[0] for c in checks if c.get("name")}
            qualified = bool(gates and gates <= checked and not row.get("pending") and row.get("commit")
                             and (row.get("audit") or {}).get("clean") is True
                             and verdict.get("passed") is True and not verdict.get("error")
                             and all(c["passed"] is True for c in checks))
            score = objective_value(Verdict.from_dict(verdict), objective) if qualified and objective else None
            candidates.append(
                {
                    "worker": str(relative),
                    "first_cases": _first_cases(worker, row),
                    "qualified": qualified,
                    "objective_score": score,
                    "gates_finished_at": verdict.get("gates_finished_at"),
                    "feedback_delay_s": round(collected - finished, 3) if finished is not None
                        and collected is not None and collected >= finished else None,
                    "round": row["index"],
                    "commit": row.get("commit"),
                    "digest": row.get("digest"),
                    "helper_threads": row.get("helper_threads", 0),
                    "turn_status": row.get("turn_status"),
                    "author_s": row.get("duration_s"),
                    "started_at": reading.started_at if reading else None,
                    "ended_at": reading.ended_at if reading else None,
                    "usage": tokens,
                    "usage_source": source,
                    "counter_reconciled": bool(reading and reading.reconciled),
                    "responses": [
                        {"timestamp": stamp, **delta.to_dict()}
                        for stamp, delta in reading.responses
                    ] if reading else [],
                    "usage_complete": tokens is not None and row.get("usage_complete", False),
                    "clean": (row.get("audit") or {}).get("clean"),
                    "graded_at": row.get("graded_at"),
                    "grader_finished_at": row.get("grader_finished_at"),
                    "passed": verdict.get("passed"),
                    "tool_calls": row.get("tool_calls", {}),
                    "checks": len(checks),
                    "untested": sum((c.get("detail") or "").startswith("not run:") for c in checks),
                    "correct": sum(c["passed"] is True for c in checks),
                    "pending": row.get("pending", False),
                    "grade_s": row.get("grade_s"),
                    "queued_s": row.get("queued_s"),
                    "same_as": row.get("same_as"),
                    "measured": {
                        k: _measurement_summary(v) for k, v in verdict.get("measured", {}).items()
                    },
                }
            )
    samples = root / "utilization.jsonl"
    runs = []
    pressure = Counter()
    if samples.is_file():
        for line in samples.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue  # Writer is still appending this sample.
            sample = json.loads(line)
            # Pool occupancy is shared, sampled and distinct from process CPU time.
            if "held" in sample and "queued" in sample:
                pressure["samples"] += 1
                pressure["idle"] += int(sample["held"] == 0 and sample["queued"] == 0)
                pressure["saturated"] += int(sample["held"] >= sample["capacity"])
                pressure["queued"] += int(sample["queued"] > 0)
            if (
                runs
                and runs[-1]["pid"] == sample["pid"]
                and runs[-1]["elapsed_s"] <= sample["elapsed_s"]
            ):
                runs[-1] = sample
            else:
                runs.append(sample)
    cpu_seconds = sum(r["cpu_s"] for r in runs)
    total = sum(r["elapsed_s"] * r["capacity"] for r in runs)
    return {
        "status": record["status"],
        "authoring_deadline": record.get("authoring_deadline"),
        "cpu_seconds": cpu_seconds if runs else None,
        "subprocesses": phase_totals(root),
        "background_replays": development_work(root),
        "cpu_fraction": round(cpu_seconds / total, 5) if total else None,
        "pool_samples": dict(pressure) or None,
        "latest_sample": runs[-1] if runs else None,
        "attempts": candidates,
        "overruns": overruns,
        "stage_milestones": _milestones(record, candidates),
        "usage": dict(usage),
        "usage_complete": bool(candidates) and complete,
        "tool_calls": dict(calls),
        "proposal_status": dict(
            Counter(
                proposal["status"]
                for stage in record.get("stages", [])
                for gen in stage.get("generations", [])
                for proposal in gen.get("team", {}).get("proposals", {}).values()
            )
        ),
        "promotions": trajectory(record),
    }


def _measurements(root: Path, stage: dict, commit: str) -> tuple[dict, list[str]]:
    path = root / "stages" / stage["name"] / "grades" / f"{commit}.json"
    grade = json.loads(path.read_text())
    if grade.get("error") or not grade["passed"]:
        raise ValueError(f"{commit} lacks independent correctness evidence")
    if not grade.get("checks") or not all(check["passed"] for check in grade["checks"]):
        raise ValueError(f"{commit} lacks passing checks")
    return _timing_domains(stage["plan"], grade, commit), sorted(check["name"] for check in grade["checks"])


def _timing_domains(plan, grade, commit):
    """A single compiler can score directly or against a second, fixed baseline."""
    from merlin.oot.grading.measurement import FIRST_PROTOCOL, WARM_PROTOCOL

    objective = plan["objective"]
    names = [objective["tier"], *objective.get("also", ())]
    assignments = {name for group in plan.get("case_tiers", ()) for name in group}
    if len(set(names)) != len(names) or assignments - set(names):
        raise ValueError("timing assignments differ from the objective")
    families = {}
    for name in names:
        result = grade.get("measured", {}).get(name) or {}
        metrics = result.get("metrics") or {}
        build = metrics.get("engine_build") or {}
        cycles = metrics.get("cycles_by_program") or {}
        baseline = metrics.get("baseline_cycles_by_program")
        paired = baseline is not None or any(key in metrics for key in (
            "qualified_baseline_sha256", "paired_timing_count", "paired_count"))
        if (
            result.get("passed") is not True
            or result.get("error")
            or build.get("pinned") is not True or not build.get("sha256")
            or not is_sha256(metrics.get("workload_sha256"))
            or metrics.get("invocation_protocol") not in (FIRST_PROTOCOL, WARM_PROTOCOL)
            or not cycles or any(type(n) is not int or n <= 0 for n in cycles.values())
            or metrics.get("candidate_timed_count", len(cycles)) != len(cycles)
            or metrics.get("baseline_failed") or metrics.get("lost_timing")
            or (paired and (
                metrics.get("paired_timing_count") != len(cycles)
                or not baseline or baseline.keys() != cycles.keys()
                or any(type(n) is not int or n <= 0 for n in baseline.values())
            ))
        ):
            raise ValueError(f"{commit} has incomplete timing for {name}")
        families[name] = {
            "engine": metrics["engine"],
            "fidelity": metrics["fidelity"],
            "identity": build["sha256"],
            "protocol": metrics["invocation_protocol"],
            "workload": metrics["workload_sha256"],
            "baseline": metrics.get("qualified_baseline_sha256"),
            "baseline_cycles": baseline,
            "cycles": cycles,
        }
    return families


def _prepared_prompts(prep, record):
    """Resolve the recorded run variant without assuming a single-config recipe."""
    if "run_configs" in prep:
        key = Path(record["config"]).name
        if variant := record.get("config_variant"):
            key += "#" + variant
        pin = prep["run_configs"].get(key)
        if not pin or pin["sha256"] != record["config_sha256"]:
            raise ValueError(f"run does not match prepared variant {key}")
        return pin["prompts"]
    if prep["run_config_sha256"] != record["config_sha256"]:
        raise ValueError("run differs from prepared configuration")
    return prep["prompt_sha256s"]


def _author_settings(root: Path) -> dict:
    """Read only the model and effort from the recorded exec commands."""
    settings = set()
    for path in (root / "stages").glob(
        "*/gen-*/arm-*/rounds/*/author/attempt-*/argv.json"
    ):
        args = json.loads(path.read_text())
        model = args[args.index("-m") + 1] if "-m" in args else None
        effort = next(
            (
                arg.partition("=")[2].strip('"')
                for arg in args
                if arg.startswith("model_reasoning_effort=")
            ),
            None,
        )
        settings.add((model, effort))
    if len(settings) != 1 or not all(next(iter(settings))):
        raise ValueError(f"missing or inconsistent Codex model and effort in {root}")
    model, effort = settings.pop()
    return {"model": model, "effort": effort}


def _source_pin(run: Path) -> str | None:
    """Resolve a run manifest or the enclosing snapshot's source/out/<study> layout."""
    manifest = run / "sources.sha256"
    if not manifest.is_file() and run.parent.name == "out":
        manifest = run.parent.parent / "files.sha256"
    return sha256_file(manifest) if manifest.is_file() else None


def compare_continuations(roots: list[Path]) -> dict:
    """Compare independently checked compiler stages that started from a common timed seed."""
    if len(roots) < 2 or len({path.resolve() for path in roots}) != len(roots):
        raise ValueError("supply at least two distinct study runs")
    common = None
    results = []
    for root in roots:
        record = json.loads((root / "stages.json").read_text())
        if (
            not record.get("continuation")
            or len(record["stages"]) != 1
            or record["status"] != "done"
        ):
            raise ValueError(
                f"expected a completed single-stage continuation in {root}"
            )
        stage = record["stages"][0]
        start = stage["authoring_started_at"]
        seed = stage["seed"]["commit"]
        seed_grades, checks = _measurements(root, stage, seed)
        summary = summarize(root)
        run = root.parent.parent
        prep = json.loads((run / "prep.json").read_text())
        if not summary["latest_sample"]:
            raise ValueError(f"missing CPU telemetry in {root}")
        protocol = {
            "author": _author_settings(root),
            "sources": _source_pin(run),
            "evaluation": record.get("evaluation"),
            "prompts": _prepared_prompts(prep, record),
            "phase_inputs": prep["phase_input_sha256s"],
            "checks": checks,
            "drain_s": round(record["grading_deadline"] - record["authoring_deadline"]),
            "seed": seed,
            "panels": prep["file_sha256s"],
            "bundles": prep["bundle_sha256s"],
            "measurements": seed_grades,
            "gates": stage["gates"],
            "objective": stage["plan"]["objective"],
            "authoring_s": round(record["authoring_deadline"] - start),
            "cpu_budget": summary["latest_sample"]["capacity"],
            "eval_seed": stage["select_seed"],
        }
        if common is None:
            common = protocol
        elif protocol != common:
            changed = [key for key in protocol if protocol[key] != common[key]]
            raise ValueError("mismatched study controls: " + ", ".join(changed))
        final = stage["commit"]
        measurements, final_checks = _measurements(root, stage, final)
        if checks != final_checks:
            raise ValueError(f"{final} changed the correctness panel")
        speedups = {}
        for name, before in seed_grades.items():
            after = measurements[name]
            if (
                any(after[k] != before[k] for k in before if k != "cycles")
                or before["cycles"].keys() != after["cycles"].keys()
            ):
                raise ValueError(f"{name} changed the cases or measurement domain")
            speedups[name] = {
                case: cycles / after["cycles"][case]
                for case, cycles in before["cycles"].items()
            }
        points = summary["promotions"]
        results.append(
            {
                "run": run.name,
                "configuration": root.parent.name,
                "commit": final,
                "authors": stage["plan"]["arms"],
                "seed_qualification_s": round(
                    start - stage["seed_qualification_started_at"], 3
                ),
                "first_promotion_s": round(points[0]["time"] - start, 3)
                if points
                else None,
                "cycles": {name: row["cycles"] for name, row in measurements.items()},
                "speedup_over_seed": speedups,
                "telemetry": summary,
            }
        )
    return {"protocol": common, "results": results}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect a staged run's CPU samples, grades and promotions."
    )
    parser.add_argument(
        "run",
        type=Path,
        nargs="+",
        help="one live run or matched completed continuations",
    )
    parser.add_argument(
        "--recover-usage", action="store_true",
        help="Supplement one run with local counters for interrupted CLI turns.",
    )
    args = parser.parse_args()
    roots = args.run
    home = None
    if args.recover_usage:
        if len(roots) != 1:
            parser.error("--recover-usage expects a single run")
        from merlin.agent.codex.sandbox import codex_home

        home = codex_home()
    print(
        json.dumps(
            summarize(roots[0], session_home=home) if len(roots) == 1 else compare_continuations(roots),
            indent=2,
        )
    )
