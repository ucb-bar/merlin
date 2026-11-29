"""``merlin oot``: check, probe, compile with, create and export out-of-tree compiler repositories.

``check`` and ``probe`` take ``--verdict`` to print a grading verdict, so they can be
grader tiers; with no repository argument they grade ``$MERLIN_LOOP_WORKSPACE``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from merlin.oot import layout, probe, scaffold, versions
from merlin.oot.manifest import FLAVORS


def _repo(args) -> Path:
    if args.repo is not None:
        return args.repo.resolve()
    return Path(os.environ.get("MERLIN_LOOP_WORKSPACE", ".")).resolve()


def _check(args) -> int:
    forbid = list(args.forbid)
    if args.forbid_file:
        forbid += [line.strip() for line in args.forbid_file.read_text().splitlines() if line.strip()]
    report = layout.check(_repo(args), forbid=forbid)
    if args.verdict:
        checks = [{"name": f"{f.severity}/{f.code}", "passed": f.severity != "error", "detail": f.message}
                  for f in report.findings] or [{"name": "layout", "passed": True}]  # fmt: skip
        errors, warnings = len(report.errors), len(report.findings) - len(report.errors)
        summary = f"merlin.oot.v1 layout: {errors} errors, {warnings} warnings"
        print(json.dumps({"passed": report.ok, "summary": summary, "checks": checks}))
        return 0
    for f in report.findings:
        print(f"{f.severity:<7} {f.code:<11} {f.message}")
    comp = report.composition
    if comp is not None and comp.base is not None:
        print(f"\nchain: {comp.chain_text}")
        for op, owners in sorted(comp.owners.items()):
            print(f"  {op:<36} {' + '.join(owners)}")
    print("ok" if report.ok else f"{len(report.errors)} errors")
    return 0 if report.ok else 1


def _probe(args) -> int:
    report = probe.probe(_repo(args), count=args.count, seed=args.seed, timeout_s=args.timeout, sandbox=args.sandbox)
    if args.verdict:
        checks = [{"name": r.program, "passed": r.passed, "detail": r.detail} for r in report.results]
        if report.build_error:
            checks = [{"name": "build", "passed": False, "detail": report.build_error}]
        passed = sum(c["passed"] for c in checks)
        summary = f"{passed}/{len(checks)} unseen programs compiled through every level (seed {report.seed})"
        print(json.dumps({"passed": report.passed, "summary": summary, "checks": checks}))
        return 0
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


def _compile(args) -> int:
    try:
        record = probe.compile(_repo(args), args.input, args.out, timeout_s=args.timeout, sandbox=args.sandbox)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for stage in record["stages"]:
        print(f"{stage['level']:<12} {args.out / stage['ir']}")
    return 0


def _new(args) -> int:
    levels = [x for x in args.levels.split(",") if x]
    files = scaffold.create(
        args.dest, target=args.target, flavor=args.flavor, levels=levels,
        base=args.extends, base_commit=args.base_commit, unit=args.unit,
    )  # fmt: skip
    print(f"wrote {len(files)} files to {args.dest}")
    return 0


def _export(args) -> int:
    git_dir = args.run_dir / "oot.git" if (args.run_dir / "oot.git").is_dir() else args.run_dir
    versions.export(git_dir, args.dest)
    print(f"{args.dest}: {', '.join(versions.versions(git_dir)) or 'no versions yet'}")
    return 0


def register(commands) -> None:
    check = commands.add_parser("check", help="check the merlin.oot.v1 layout and compiler-not-library rules")
    check.add_argument("repo", type=Path, nargs="?")
    check.add_argument(
        "--forbid", action="append", default=[], metavar="NAME", help="a case/model name code must not use"
    )
    check.add_argument("--forbid-file", type=Path, help="one forbidden name per line")
    check.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    check.set_defaults(func=_check)
    pr = commands.add_parser("probe", help="compile unseen programs through every dialect level")
    pr.add_argument("repo", type=Path, nargs="?")
    pr.add_argument("--count", type=int, default=6)
    pr.add_argument("--seed", type=int, help="default: a fresh seed each time")
    pr.add_argument("--timeout", type=float, default=300.0, help="seconds per program")
    pr.add_argument("--verdict", action="store_true", help="print a grading verdict (JSON)")
    pr.add_argument(
        "--sandbox",
        action="store_true",
        help="run the repository's code under codex sandbox ($MERLIN_LOOP_DENY hidden)",
    )
    pr.set_defaults(func=_probe)
    comp = commands.add_parser("compile", help="compile one program with a repository's driver and check its record")
    comp.add_argument("repo", type=Path)
    comp.add_argument("input", type=Path, help="a program in the repository's input format")
    comp.add_argument("--out", type=Path, required=True)
    comp.add_argument("--timeout", type=float, default=600.0)
    comp.add_argument("--sandbox", action="store_true", help="run the repository's code under codex sandbox")
    comp.set_defaults(func=_compile)
    new = commands.add_parser("new", help="create a repository in the merlin.oot.v1 layout")
    new.add_argument("dest", type=Path)
    new.add_argument("--target", required=True)
    new.add_argument("--flavor", choices=FLAVORS, required=True)
    new.add_argument("--levels", required=True, help="dialect levels from the input side down, e.g. tile,isa")
    new.add_argument("--extends", type=Path, help="a base repository to inherit (copied to base/<target>-mlir, pinned)")
    new.add_argument("--base-commit", help="the base's commit, when it is not a git checkout")
    new.add_argument("--unit", help="the hardware unit the extension adds (default <target>_unit)")
    new.set_defaults(func=_new)
    export = commands.add_parser("export", help="clone a run's compiler history (every round and version)")
    export.add_argument("run_dir", type=Path, help="an agent run directory, or a git directory")
    export.add_argument("dest", type=Path)
    export.set_defaults(func=_export)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m merlin.oot")
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
