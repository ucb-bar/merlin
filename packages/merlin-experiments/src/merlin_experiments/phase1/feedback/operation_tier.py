"""Run an operator-selected operation suite on a compiler and publish its verdict.

``MERLIN_OPERATION_TIER`` holds a JSON object naming a grading command with the fields
of ``merlin.agent.config.GradeTier`` (``name``, ``argv``, ``cwd``, ``timeout_s``). The
command prints one verdict (:mod:`merlin.agent.nodes.steps.grade`), so the same suite
can be a tier of an ``Architect`` run. The author never sees the command or its files.

The command must run the compiler in the sandbox named by ``MERLIN_TIER_SANDBOX``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path

from merlin.agent.nodes.steps.grade import Verdict, parse_verdict
from merlin.targetgen import package_runtime as P

ENV = "MERLIN_OPERATION_TIER"
SANDBOX_ENV = "MERLIN_TIER_SANDBOX"


def selected() -> dict | None:
    raw = os.environ.get(ENV)
    if not raw:
        return None
    tier = json.loads(raw)
    if set(tier) != {"name", "argv", "cwd", "timeout_s"} or not tier["argv"]:
        raise ValueError(f"{ENV} must name one grading command")
    return tier


def run(candidate, *, work_root) -> Verdict:
    """Grade ``candidate`` inside the active recorded sandbox; a grader fault is an error, never a pass."""
    from .inrun_execution import InRunExecutor

    tier = selected()
    if tier is None:
        raise ValueError("no operation suite is selected")
    executor = P.active_package_executor()
    if not isinstance(executor, InRunExecutor):
        raise ValueError("the operation suite requires the recorded compiler sandbox")
    Path(work_root).mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="operations-", dir=work_root) as temporary:
        sandbox = Path(temporary) / "sandbox.json"
        sandbox.write_text(json.dumps(executor.sandbox.document()))
        environment = {
            **os.environ,
            "MERLIN_LOOP_WORKSPACE": str(Path(candidate).resolve()),
            "MERLIN_LOOP_RUN_DIR": temporary,
            SANDBOX_ENV: str(sandbox),
        }
        with subprocess.Popen(
            tier["argv"],
            cwd=tier["cwd"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=tier["timeout_s"])
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return Verdict(False, tier=tier["name"], error=f"timed out after {tier['timeout_s']}s")
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                raise
    try:
        verdict = parse_verdict(stdout)
        if verdict.passed and (process.returncode or not verdict.checks or verdict.failing()):
            raise ValueError(
                f"the suite claims a pass with exit {process.returncode} and "
                f"{verdict.n_passed} of {len(verdict.checks)} checks passing"
            )
        return verdict
    except ValueError as exc:
        print(f"[operations] exit {process.returncode}: {stderr[-2000:]}", flush=True)
        return Verdict(False, tier=tier["name"], error=str(exc))


def public(verdict: Verdict) -> dict:
    """What an author may read: each operation's outcome and the compiler's own scrubbed error."""
    from merlin.common.path_scrub import scrub_host_paths

    return {
        "suite": "operations",
        "all_pass": verdict.passed and verdict.error is None,
        "n_passed": verdict.n_passed,
        "n_cases": len(verdict.checks),
        "summary": verdict.summary,
        "error": verdict.error,
        "failing": [{"case": c.name, "detail": scrub_host_paths(c.detail)} for c in verdict.failing()],
    }


def grade(candidate, *, work_root) -> dict | None:
    """The author's view of the suite inside a loop grade; ``None`` when no suite is selected."""
    if selected() is None:
        return None
    try:
        return public(run(candidate, work_root=work_root))
    except Exception as exc:  # noqa: BLE001 -- a suite fault must not lose the capsule evidence
        return {"suite": "operations", "all_pass": False, "error": type(exc).__name__}


def attach(verdict: dict, result: dict | None) -> None:
    """Record the suite beside the capsules; clean capsules cannot converge while an operation fails."""
    if result is None:
        return
    verdict["operations"] = result
    if verdict.get("all_pass") and not result["all_pass"]:
        verdict["all_pass"] = False
        verdict["not_converged_reason"] = "the public operation suite is incomplete"


def cli(args, *, context) -> int:
    from .compiler_profile_runtime import selfcheck_execution

    work_root, submission = Path(args.out).with_suffix(".profile"), Path(args.submission).resolve()
    with selfcheck_execution(
        args.compiler_bundle_manifest, context=context, submission=submission, work_root=work_root
    ):
        document = public(run(submission, work_root=work_root))
    text = json.dumps(document, indent=2)
    Path(args.out).write_text(text)
    print(text)
    return 0 if document["all_pass"] else 1
