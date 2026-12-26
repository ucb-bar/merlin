"""Generate the tests of a design, check them, and run them if there is a simulator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from merlin.common.digest import write_pretty_json

from .cases import cause, check_case, device_programs, generate, known_examples, written_examples
from .program import execute_all
from .sizes import Description


def tally(target, program, found, rows):
    """Add what ``Program.compare`` found to ``rows``, and return what went wrong. A row counts the ``results`` with their
    ``elements``, and the ``wrong`` ones. A result without any element that has one right value is ``not compared``."""
    problems = []
    for region, result in zip(program.regions, found):
        example = program.examples[region.example]
        row = rows.setdefault(example.case.title(target), dict.fromkeys(("results", "elements", "wrong", "not compared"), 0))
        row["results" if result["judged"] else "not compared"] += 1
        row["elements"] += result["judged"]
        if result["problems"]:
            row["wrong"] += 1
            problems.append(f"{example.label(target)}: {'; '.join(result['problems'])}")
    return problems


def _run(target, programs, out, tools, engine, processes):
    """({operation and formats: the counts of ``tally``}, [what went wrong], [the examples as the device ran them])"""
    rows, problems, written = {}, [], []
    for name, found in execute_all(programs, out, tools, engine, processes).items():
        if isinstance(found, str):
            problems.append(found)
            continue
        problems += [f"{name}: {problem}" for problem in tally(target, programs[name], found, rows)]
        written += written_examples(programs[name], found)
    return rows, problems, written


def run_suite(design, out, *, only=None, tools=None, engine=None, processes=4, table=None):
    """Write the cases of a design and their device programs to ``out``, and return the report that is written there too.

    ``only`` picks operations. With an ``engine`` the programs run on it. ``table`` has the ATen operators of each
    computation, and then PyTorch checks the results a second time: those of the device, or the expected ones of an
    operation that did not run."""
    target, out = Description(design), Path(out)
    if unknown := set(only or ()) - set(target.operations):
        raise ValueError(f"{design.name} has no operation {', '.join(sorted(unknown))}")
    cases, checks, problems = list(generate(target, only)), Counter(), []
    skipped, failed = ({case.title(target): case.detail for case in cases if case.group == group} for group in ("skipped", "failed"))
    cases = [case for case in cases if case.group not in ("skipped", "failed")]
    if not target.operations:
        problems.append(f"{design.name} describes no operation")
    for case in cases:
        try:
            checks += check_case(target, case)
        except Exception as error:
            problems.append(f"{case.label(target)}: {cause(error)}")
    programs, refused, stopped = device_programs(target, cases)
    failed |= stopped
    problems += [f"{title}: {reason}" for title, reason in failed.items()]
    if engine is None:
        for name, program in programs.items():
            (out / name).mkdir(parents=True, exist_ok=True)
            program.write(out / name, name)
    write_pretty_json(out / "cases.json", [
        {"group": case.group, "operation": case.operation, "formats": case.formats(target), "case": case.detail,
         "sizes": case.sizes, **({"options": case.options} if case.options else {})} for case in cases],
                      mkdir=True)
    report = {"design": design.name, "checks": dict(sorted(checks.items())), "skipped": skipped, "not run": refused}
    examples = []
    if engine:
        report["device"], wrong, examples = _run(target, programs, out, tools, engine, processes)
        problems += wrong
        if target.operations and not any(row["results"] for row in report["device"].values()):
            problems.append("no result was compared")
    if table is not None:
        from .pytorch import compare
        ran = {one.case.title(target) for one in examples}
        report["pytorch"] = compare(target, examples + known_examples(
            target, [case for case in cases if case.title(target) not in {*ran, *failed}]), table)
        problems += [f"{title} is not what PyTorch computes: {row}" for title, row in report["pytorch"].items()
                     if isinstance(row, dict) and row["wrong"]]
    report["problems"] = problems
    write_pretty_json(out / "report.json", report)
    return report
