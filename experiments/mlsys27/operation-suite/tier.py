#!/usr/bin/env python3
"""Public operation suite: the 57 device operations on every public program, as one grading tier.

``form-cases.jsonl`` holds quantized and exact forms of each operation; ``spec-cases.jsonl`` holds the reduced
core-ATen cases (``build_spec_cases.py``).  A case passes only when the compiler lowers it on the device with exact
values, host work within the grader's budget and a passing instruction trace.  Prints one verdict in the protocol of
``merlin.agent.nodes.steps.grade``.  The compiler runs only inside the sandbox recorded for its run.

    MERLIN_LOOP_WORKSPACE=<compiler package> MERLIN_TIER_SANDBOX=<sandbox.json> tier.py [CASE NAME PREFIX...]
"""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SUITE = Path(__file__).resolve().parent
TOOLS = SUITE.parent / "h193/tools"
sys.path.insert(0, str(TOOLS))
WORKERS = int(os.environ.get("OPERATION_TIER_WORKERS", "4"))
TIMEOUT = 120
# No case starts after this many seconds, so a slow compiler still gets a verdict before the caller's own limit.
START_LIMIT = float(os.environ.get("OPERATION_TIER_START_LIMIT", "300"))


def load_cases(prefixes=()):
    cases = []
    for source in ("form-cases.jsonl", "spec-cases.jsonl"):
        cases += [json.loads(line) for line in (SUITE / source).read_text().splitlines()]
    return [c for c in cases if not prefixes or c["name"].startswith(tuple(prefixes))]


def sandboxed_entry(package_path, work_root):
    """Replace the suite's direct compiler call with the run's recorded sandbox."""
    from merlin_experiments.phase1.feedback.inrun_execution import InRunExecutor, RecordedSandbox

    from merlin.targetgen import package_runtime

    executor = InRunExecutor(RecordedSandbox.load(os.environ["MERLIN_TIER_SANDBOX"], package_path), work_root)
    package = package_runtime.load_package(package_path)

    def run_entry(pkg, man, name, input_mlir, output_json, *, out, log, timeout, stdout_path=None):
        started = time.time()
        done = executor.run_entrypoint(package, name, input_mlir, output_json, timeout=timeout)
        if stdout_path:
            Path(stdout_path).write_text(done.stdout)
        result = subprocess.CompletedProcess(done.args, done.returncode, done.stdout.encode(), done.stderr.encode())
        return result, time.time() - started

    return run_entry


def run_one(job):
    package, form, out, start_before = job
    if time.time() > start_before:
        return
    import bva_lib
    import run_case

    Path(out).mkdir(parents=True)
    bva_lib.run_entry = run_case.run_entry = sandboxed_entry(Path(package), Path(out).parents[2] / "calls")
    sys.argv = ["run_case", "--pkg", package, "--case", form, "--out", out, "--policy", "exact"]
    sys.argv += ["--entry-timeout", str(TIMEOUT), "--spike-timeout", str(TIMEOUT)]
    with contextlib.redirect_stdout(io.StringIO()):
        run_case.main()


def write_forms(cases, root):
    """The directory layout the 193-overload tools read, one entry per case."""
    roster = []
    for index, case in enumerate(cases):
        number = f"{index:03d}"
        form = root / "forms93" / number
        form.mkdir(parents=True)
        (form / "capsule.linalg.mlir").write_text(case["program"])
        (form / "inputs.json").write_text(json.dumps(case["inputs"]))
        (form / "golden.json").write_text(json.dumps(case["golden"]))
        request = dict(expected=case["expected"], comparison="equal", comparison_parameters={}, case_id=case["name"])
        (form / "request.json").write_text(json.dumps(request))
        (form / "capsule_meta.json").write_text(json.dumps(dict(source=f"public {case['name']}", capsule={})))
        roster.append(
            dict(
                n=number,
                overload=case["overload"],
                klass="DEVICE57",
                form_slug=number,
                form_testable=True,
                form_lane="PUBLIC",
                ref_placement="device",
                ref_policy="native_host_exact",
            )
        )
    (root / "canon193.json").write_text(json.dumps(roster))
    return roster


def judge(case, row, record):
    if row["meets_full"] == "YES":
        return dict(name=case["name"], passed=True, detail="")
    if not record.is_file():
        reason = f"not run: earlier cases used the suite's {START_LIMIT:g} seconds, so the compiler is too slow"
        return dict(name=case["name"], passed=False, detail=reason)
    error = json.loads(record.read_text()).get("error")
    parts = [row["result"], row["reason"]]
    if row["numerical"] == "pass":
        parts += [f"host_compute={row['host_compute']}", row["host_compute_why"]]
        parts += [f"trace={row['trace_check']}", row["trace_reason"]]
    return dict(name=case["name"], passed=False, detail="; ".join(filter(None, [*parts, (error or "")[-600:]])))


def grade(package, cases):
    with tempfile.TemporaryDirectory(prefix="operations-", dir=os.environ.get("MERLIN_LOOP_RUN_DIR")) as temporary:
        root = Path(temporary)
        run = root / "runs193/T"
        run.mkdir(parents=True)
        roster = write_forms(cases, root)
        start_before = time.time() + START_LIMIT
        jobs = [(str(package), str(root / "forms93" / r["n"]), str(run / f"f_{r['n']}"), start_before) for r in roster]
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(run_one, jobs))
        steps = (("fullcheck.py", [str(run), str(root / "forms93"), str(WORKERS)]), ("aggregate193.py", ["T", "tier"]))
        for script, arguments in steps:
            command = [sys.executable, "-B", str(TOOLS / script), *arguments]
            environment = {**os.environ, "H193_H": str(root), "R": str(root), "FULL": "1"}
            done = subprocess.run(command, capture_output=True, text=True, env=environment)
            if done.returncode:
                raise SystemExit(f"{script}: {done.stderr[-1500:]}")
        with (root / "result-193-T.csv").open() as table:
            rows = {row["n"]: row for row in csv.DictReader(table)}
        return [judge(c, rows[r["n"]], run / f"f_{r['n']}/result.json") for c, r in zip(cases, roster, strict=True)]


def verdict(cases, checks):
    operations = {}
    for case, check in zip(cases, checks, strict=True):
        operations.setdefault(case["overload"], []).append(check["passed"])
    whole = sum(map(all, operations.values()))
    passed = sum(check["passed"] for check in checks)
    summary = f"{whole}/{len(operations)} operations and {passed}/{len(checks)} cases pass"
    return dict(passed=passed == len(checks) > 0, score=passed / max(len(checks), 1), summary=summary, checks=checks)


if __name__ == "__main__":
    selected = load_cases(sys.argv[1:])
    print(json.dumps(verdict(selected, grade(Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve(), selected))))
