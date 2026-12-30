"""``merlin out``: what the generated-output folder holds, and how to keep it small (:mod:`merlin.common.out`).

    merlin out ls [--json]                       experiments: runs, size, last used, status
    merlin out du [--json]                       size per top-level area (a hard link counts once)
    merlin out index                             write out/INDEX.md
    merlin out archive EXP... [--older-than D]   pack an experiment (or its old runs) into archive/
    merlin out restore NAME...                   unpack an archive where it came from
    merlin out gc [--dry-run]                    old scratch/ entries and empty dirs; reports idle experiments

``EXP`` is ``<design>/<name>`` (the whole experiment) or ``<design>/<name>/<run id>`` (one run). Nothing
here touches ``cached/``: that is ``merlin cache gc``. See docs/12-output-directories-and-cache/README.md.
"""

from __future__ import annotations

import argparse
import json
import sys

from merlin.common import out, paths
from merlin.common.disk import human


def _ls(args) -> int:
    rows = out.experiments()
    if args.json:
        print(json.dumps([r.to_dict() for r in rows], indent=1))
        return 0
    if not rows:
        print(f"no experiments in {paths.experiments_dir()}")
        return 0
    width = max(len(f"{r.design}/{r.name}") for r in rows)
    print(f"{'experiment':<{width}}  {'runs':>4}  {'size':>8}  {'last used':<16}  {'age':>4}  status")
    for r in rows:
        runs = f"{r.runs}" + (f" ({r.archived_runs} archived)" if r.archived_runs else "")
        print(f"{r.design + '/' + r.name:<{width}}  {runs:>4}  {human(r.bytes):>8}  {out.day(r.last_used):<16}  "
              f"{out.age(r.last_used):>4}  {r.status}")  # fmt: skip
    return 0


def _du(args) -> int:
    sizes = out.du()
    if args.json:
        print(json.dumps(sizes, indent=1))
        return 0
    for name, row in sizes.items():
        note = "" if row["known"] else "  (not in the layout)"
        print(f"{name + '/':<14} {human(row['bytes']):>8}  {row['files']:>9} files  {out.day(row['newest'])}{note}")
    print(f"{'total':<14} {human(sum(r['bytes'] for r in sizes.values())):>8}  (a hard-linked file counts once)")
    return 0


def _index(args) -> int:
    print(out.write_index())
    return 0


def _archive(args) -> int:
    held = out.open_files()
    status = 0
    for spec in args.experiments:
        try:
            results = out.archive(spec, older_than_days=args.older_than, dry_run=args.dry_run, force=args.force,
                                  held=held)  # fmt: skip
        except out.Refused as exc:
            print(f"refused {spec}: {exc}", file=sys.stderr)
            status = 1
            continue
        for r in results:
            if r.skipped:
                print(f"skipped {r.target}: {r.skipped}")
            elif r.problems:
                status = 1
                print(f"refused {r.target}: " + "; ".join(r.problems), file=sys.stderr)
            elif args.dry_run:
                print(f"would archive {r.target} ({human(r.bytes)}, {r.files} files) -> archive/{r.archive}")
            else:
                print(f"archived {r.target}: {human(r.bytes)} -> archive/{r.archive} ({human(r.packed_bytes)})")
    return status


def _restore(args) -> int:
    status = 0
    for name in args.names:
        try:
            result = out.restore(name, keep=args.keep, dry_run=args.dry_run)
        except (out.Refused, OSError) as exc:
            print(f"refused {name}: {exc}", file=sys.stderr)
            status = 1
            continue
        verb = "restored" if result["restored"] else "would restore"
        print(f"{verb} {result['archive']} -> {result['target']}")
    return status


def _gc(args) -> int:
    plan = out.gc(days=args.days, idle_days=args.idle_days, dry_run=args.dry_run, force=args.force)
    verb = "would remove" if args.dry_run else "removed"
    for row in plan.removed:
        print(f"{verb} {row['path']} ({human(row['bytes'])}, idle {row['idle_days']} d)")
    for row in plan.refused:
        print(f"kept {row['path']}: " + "; ".join(row["why"]))
    for path in plan.empty_dirs:
        print(f"{verb} empty {path}")
    print(f"{verb} {len(plan.removed)} scratch entries ({human(plan.bytes_freed)}) and {len(plan.empty_dirs)} "
          f"empty directories")  # fmt: skip
    if plan.candidates:
        print(f"\narchive candidates (unused for {args.idle_days:g} days; nothing was archived):")
        for e in plan.candidates:
            print(f"  merlin out archive {e.design}/{e.name}    # {human(e.bytes)}, last used {out.day(e.last_used)}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    ls = sub.add_parser("ls", help="experiments with run count, size, last use and status")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=_ls)
    du = sub.add_parser("du", help="disk use per top-level area of out/ (a hard-linked file counts once)")
    du.add_argument("--json", action="store_true")
    du.set_defaults(func=_du)
    sub.add_parser("index", help="write out/INDEX.md: areas, experiments, models, tools, archives").set_defaults(
        func=_index)
    ar = sub.add_parser("archive", help="pack an experiment, or its runs, into archive/ and leave a stub")
    ar.add_argument("experiments", nargs="+", metavar="EXP", help="<design>/<name> or <design>/<name>/<run id>")
    ar.add_argument("--older-than", type=float, metavar="DAYS",
                    help="archive the experiment's runs unused for this many days, one archive each")
    ar.add_argument("--dry-run", action="store_true")
    ar.add_argument("--force", action="store_true", help="also archive what was modified in the last 2 hours")
    ar.set_defaults(func=_archive)
    rs = sub.add_parser("restore", help="unpack an archive back where it came from")
    rs.add_argument("names", nargs="+", metavar="NAME",
                    help="an archive file name (with or without .tar.zst/.tar.gz) or <design>/<name>[/<run id>]")
    rs.add_argument("--keep", action="store_true", help="keep the archive file after restoring")
    rs.add_argument("--dry-run", action="store_true")
    rs.set_defaults(func=_restore)
    gc = sub.add_parser("gc", help="remove old scratch/ entries and empty dirs; report idle experiments")
    gc.add_argument("--days", type=float, default=out.SCRATCH_DAYS, help="scratch entries older than this go")
    gc.add_argument("--idle-days", type=float, default=out.IDLE_DAYS,
                    help="report experiments unused for this many days as archive candidates")
    gc.add_argument("--dry-run", action="store_true")
    gc.add_argument("--force", action="store_true", help="also remove what was modified in the last 2 hours")
    gc.set_defaults(func=_gc)
