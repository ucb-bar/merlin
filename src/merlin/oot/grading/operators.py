"""Check every core ATen operation: some on the device by a generated compiler, the others on the CPU by Merlin.

The caller lists the operations that belong to the device. Without a list, they are the ones that the derived suite of
``merlin design support`` covers. A device operation passes when all its derived programs do. Merlin compiles each other
one from the core suite of ``merlin design core``, and the program runs without the accelerator.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.engines.base import WRONG
from merlin.oot.grading.phase import qualify_phase
from merlin.runtime.native import run_host_session
from merlin.verification.numerical import load_program

ABSOLUTE, RELATIVE = 1e-5, 1e-4  # Of a CPU float. PyTorch and the C library round elementary functions differently.


def check_operators(repo, derived, core, out, *, device=None, design=None, sims=None, unpinned=False, sandbox=False,
                    jobs=None, timeout_s=600.0) -> dict:
    """One row for each operation of the ``core`` suite, and for each side a program whose corrupted reference must fail.
    The compiler's code must not grow with the tensor (:mod:`merlin.oot.grading.code_growth`).

    ``device`` names the operations of the device, by default those that the derived suite covers. ``sandbox`` hides both
    suites from the compiler."""
    derived, core, out = (Path(path).resolve() for path in (derived, core, out))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"the operator check needs an empty output directory: {out}")
    operators = json.loads((core / "core.json").read_text())["operators"]
    if not operators:
        raise ValueError(f"{core}: the core suite names no operation")
    overloads = {row["overload"] for row in operators}
    if unknown := sorted(set(device or ()) - overloads):
        raise ValueError("not an operation of the core suite: " + ", ".join(unknown))
    covered = _derived_programs(derived, overloads)
    if device is not None:
        covered = {name: covered.get(name, [(None, "the derived suite does not cover it")]) for name in device}
    options = {"design": design, "sims": sims, "unpinned": unpinned, "timeout_s": timeout_s}
    jobs = jobs or cpu_pool.capacity()

    def on_device(bundle, names, place, **limits):
        if not names:
            return {}
        verdict = qualify_phase(repo, bundle, program=names, fidelity="functional", limit_host_work=True,
                                exact_float=True, sandbox=sandbox, jobs=jobs, out=place,
                                private_inputs=(derived, core), **limits, **options)
        found = {check["name"]: None if check["passed"] is True else check["detail"] or "failed" for check in verdict["checks"]}
        if missing := names - found.keys():
            raise ValueError(f"no verdict for {sorted(missing)}: {verdict['checks'][:1]}")
        return found

    def on_cpu(name, place, corrupt=False):
        single = _single(core / "programs", name, place / "bundle", corrupt=corrupt)
        return _host_problem(single, name, place / "run", options)

    names = {name for cases in covered.values() for name, _ in cases if name}
    problems = on_device(derived / "programs", names, out / "device", limit_code_growth=True)
    growth = {name: problems[name] for name in problems if name not in names}
    rows = []
    for row in operators:
        if cases := covered.get(row["overload"]):
            failed = [f"{name or 'not in the bundle'}: {problem}" for name, problem in
                      ((name, refusal or problems[name]) for name, refusal in cases) if problem]
            rows.append({"operation": row["overload"], "side": "device", "programs": len(cases), "failed": failed})
        else:
            rows.append({"operation": row["overload"], "side": "cpu", "programs": 1, "program": row.get("program"),
                         "failed": [] if "program" in row else [f"not captured: {row['refusal']}"]})
    cpu = [row for row in rows if row["side"] == "cpu" and not row["failed"]]
    with ThreadPoolExecutor(jobs) as pool:
        for row, problem in zip(cpu, pool.map(lambda row: on_cpu(row["program"], out / "cpu" / row["program"]), cpu),
                                strict=True):
            row["failed"] = [problem] if problem else []

    controls = {}
    if right := next((name for name in sorted(names) if problems[name] is None), None):
        bundle = _single(derived / "programs", right, out / "control-device/bundle", corrupt=True)
        controls["device"] = on_device(bundle, {right}, out / "control-device/run")[right]
    if right := next((row["program"] for row in cpu if not row["failed"] and _compared(core / "programs", row["program"])), None):
        controls["cpu"] = on_cpu(right, out / "control-cpu", corrupt=True)
    sides = {row["side"] for row in rows}
    checks = [{"name": f"corrupted reference on the {side}", "passed": _by_value(controls.get(side) or ""),
               "detail": controls.get(side) or ("it passed" if side in controls else "no passing program to corrupt")}
              for side in sorted(sides)]
    passed = sum(not row["failed"] for row in rows)
    result = {"passed": passed == len(rows) and all(check["passed"] for check in checks)
              and not any(growth.values()), "operations": len(rows),
              "passing": passed, "rows": rows, "controls": checks, "code_growth": growth}
    write_pretty_json(out / "operators.json", result)
    return result


def _by_value(problem):
    """Whether a program failed by its values. One that crashed or was not measured says nothing about the comparison."""
    return re.match(rf"\d+ {WRONG}|result \d+: \d+ of \d+ values differ", problem) is not None


def _derived_programs(derived, operations):
    """``{operation: [(program, None) or (None, why no program holds the case)]}`` for the operations that the suite covers."""
    report = json.loads((derived / "support.json").read_text())
    if report.get("schema") != "merlin.design_support":
        raise ValueError(f"{derived}: not the output of `merlin design support`")
    packed = {row["name"] for row in json.loads((derived / "programs/bundle.json").read_text())["programs"]}
    covered = {overload: {} for overload in report["matched_overloads"] if overload in operations}
    for case in report["cases"]:
        if (overload := case.get("overload")) in operations and "host_only" not in case:
            name = Path(case.get("directory", "")).name.replace("-", "_")
            reason = case.get("frontend_refusal") or case.get("reason") or case["status"]
            cases = covered.setdefault(overload, {})
            cases[case.get("directory", len(cases))] = (name, None) if name in packed else (None, reason)
    return {overload: [*cases.values()] or [(None, "the suite kept no case")] for overload, cases in covered.items()}


def _single(bundle, name, dest, *, corrupt=False):
    """Write a bundle that holds one program of ``bundle``, with one wrong value in its reference if ``corrupt``."""
    manifest = json.loads((bundle / "bundle.json").read_text())
    record, = (row for row in manifest["programs"] if row["name"] == name)
    shutil.copytree(bundle / record["dir"], dest / record["dir"])
    if corrupt:
        golden = next(row for row in record["results"] if 0 not in row["shape"])
        path = dest / record["dir"] / golden["golden"]
        with np.load(path) as stored:
            values = {key: stored[key].copy() for key in stored.files}
        first = values[golden["key"]].reshape(-1)[:1]
        first[:] = ~first if first.dtype == bool else 1 if not np.isfinite(first[0]) else \
            first ^ 1 if first.dtype.kind in "iu" else first + 1 + np.abs(first)
        np.savez(path, **values)
        record["files"][path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    (dest / "bundle.json").write_text(json.dumps({**manifest, "bindings": [], "programs": [record]}) + "\n")
    return dest


def _compared(bundle, name):
    """Whether the reference of a program holds values to compare."""
    record, = (row for row in json.loads((bundle / "bundle.json").read_text())["programs"] if row["name"] == name)
    return record.get("comparison") != "metadata" and any(0 not in row["shape"] for row in record["results"])


def _host_problem(bundle, name, out, options):
    """Compile one program with Merlin, run it, and say what is wrong with it."""
    record, = json.loads((bundle / "bundle.json").read_text())["programs"]
    try:
        actual = run_host_session(bundle, out, fidelity="functional", **options)
        expected = load_program(bundle, name, io_only=True).goldens
    except Exception as error:  # noqa: BLE001 - every failure is this operation's result
        return f"{type(error).__name__}: {' '.join(str(error).split())[:400]}"
    if len(actual) != len(expected):
        return f"{len(actual)} results instead of {len(expected)}"
    values = record.get("comparison") != "metadata"
    differing = [f"result {i}: {problem}" for i, pair in enumerate(zip(actual, expected, strict=True))
                 if (problem := difference(*pair, values=values))]
    return "; ".join(differing) or None


def difference(actual, expected, *, values=True):
    """How a CPU result differs from PyTorch's. Integers are exact. A float may be off by the tolerance above."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return f"{actual.dtype}{list(actual.shape)} instead of {expected.dtype}{list(expected.shape)}"
    if not values:
        return None
    same = actual == expected
    if expected.dtype.kind == "f":
        a, e = actual.astype(np.float64), expected.astype(np.float64)
        with np.errstate(invalid="ignore"):
            same |= (np.isnan(a) & np.isnan(e)) | (np.isfinite(e) & (np.abs(a - e) <= ABSOLUTE + RELATIVE * np.abs(e)))
    return None if same.all() else f"{np.count_nonzero(~same)} of {same.size} values differ"


def table(result) -> str:
    """One line for each operation, then the controls and the total."""
    width = max(len(row["operation"]) for row in result["rows"])
    lines = [f"{row['operation']:<{width}}  {row['side']:<6}  {len(row['failed']) and 'FAIL' or 'pass'}"
             f"  {row['programs'] - len(row['failed'])}/{row['programs']} programs"
             + (f"  {row['failed'][0][:200]}" if row["failed"] else "") for row in result["rows"]]
    lines += [f"{check['name']}: {'fails, as it must' if check['passed'] else 'NOT DETECTED, ' + check['detail']}"
              for check in result["controls"]]
    lines += [f"{name}: FAIL, {problem}" for name, problem in result["code_growth"].items() if problem]
    for side in ("device", "cpu"):
        rows = [row for row in result["rows"] if row["side"] == side]
        lines.append(f"{side}: {sum(not row['failed'] for row in rows)} of {len(rows)}")
    return "\n".join([*lines, f"total: {result['passing']} of {result['operations']} operations pass"])
