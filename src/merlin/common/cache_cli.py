"""``merlin cache``: where the shared store is, what it holds, and how to shrink it (:mod:`merlin.common.cache`)."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from merlin.common import cache, cpu_pool
from merlin.common.paths import env as config_env

_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def _size(text: str) -> int:
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*", text.lower())
    if not found:
        raise argparse.ArgumentTypeError(f"{text!r} is not a size (e.g. 200G, 512M)")
    return int(float(found.group(1)) * _UNITS[found.group(2)])


def _human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if abs(n) < 1024 or unit == "T":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n}"


def _where(args) -> int:
    base = cache.root()
    print(f"{cache.ROOT_ENV}={base}")
    for name in cache.AREAS:
        print(f"  {name:10s} {base / name}")
    device = base.stat().st_dev if base.exists() else None
    for label in ("MERLIN_OUT_ROOT", "TMPDIR"):
        other = os.environ.get(label) or config_env(label)
        if device is not None and other and Path(other).exists() and Path(other).stat().st_dev != device:
            print(f"warning: {label}={other} is on another filesystem: runs there copy instead of hard-linking")
    print("environment for the processes Merlin starts:")
    for key, value in cache.env().items():
        print(f"  {key}={value}")
    return 0


def _cpus(args) -> int:
    found = cpu_pool.status()
    if args.json:
        print(json.dumps(found, indent=1))
        return 0
    print(f"{found['held_cpus']}/{found['capacity']} CPUs held, {found['queued']} waiting  (pool: {found['pool']})")
    names = {v: k for k, v in cpu_pool.NAMES.items()}
    for row in sorted(found["holders"], key=lambda r: (r["priority"] or 0, r["label"] or "")):
        print(f"  {row['cpus']:>3}  {names.get(row['priority'], row['priority'])!s:<8} pid {row['pid']}  "
              f"{row['label'] or ''}")  # fmt: skip
    for name, limit in found["limits"].items():
        print(f"  limit {name}: {limit['held']} running, {limit['queued']} waiting")
    return 0


def _du(args) -> int:
    sizes = cache.du()
    if args.json:
        print(json.dumps(sizes, indent=1))
        return 0
    for name, size in sizes.items():
        print(f"{name:10s} {_human(size):>8s}")
    print(f"{'total':10s} {_human(sum(sizes.values())):>8s}")
    for entry in sorted(cache.entries(), key=lambda e: -e.size)[: args.top]:
        print(f"  {entry.area}/{entry.key}  {_human(entry.size)}")
    return 0


def _gc(args) -> int:
    plan = cache.gc(max_bytes=args.max_size, older_than_s=args.older_than * 86400 if args.older_than else None,
                    dry_run=args.dry_run)  # fmt: skip
    verb = "would remove" if args.dry_run else "removed"
    for row in plan.removed:
        print(f"{verb} {row['area']}/{row['key']} ({_human(row['bytes'])}, idle {row['idle_s'] // 86400} d)")
    for row in plan.kept:
        print(f"kept {row['area']}/{row['key']}: {row['why']}")
    print(f"{verb} {len(plan.removed)} entries and {plan.objects_removed} unreferenced objects: "
          f"{_human(plan.bytes_freed)}")  # fmt: skip
    return 0


def _pin(args) -> int:
    for path in args.paths:
        cache.pin(path, on=args.command == "pin")
    print("\n".join(cache.pins()))
    return 0


def _dedupe(args) -> int:
    for directory in args.directories:
        result = cache.dedupe(directory, threshold=args.min_size, dry_run=args.dry_run)
        verb = "would free" if args.dry_run else "freed"
        print(f"{directory}: {result.files} large files, {result.already} already shared, "
              f"{verb} {_human(result.bytes_saved)}")  # fmt: skip
    return 0


def _put(args) -> int:
    entry_key = args.key or cache.key(args.label or args.directory.name, {"sha256": _tree_digest(args.directory)})
    print(cache.publish(args.area, entry_key, args.directory, inputs=args.label, move=args.move))
    return 0


def _register(args) -> int:
    inputs = dict(item.split("=", 1) for item in args.input)
    if not inputs:
        from merlin.oot.engines.declarations import git_state

        state = git_state(args.path)
        inputs = {"commit": state[0], "changes": len(state[1])} if state else {"path": str(args.path.resolve())}
    print(cache.register(args.area, cache.key(args.label or args.path.name, inputs), args.path, inputs=inputs))
    return 0


def _tree_digest(directory: Path) -> str:
    rows = sorted(f"{p.relative_to(directory)}:{cache.sha256(p)}" for p in directory.rglob("*") if p.is_file())
    return cache.key("tree", rows)


def _env(args) -> int:
    for key, value in cache.env().items():
        print(f"export {key}={value}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    sub.add_parser("where", help="the cache root, its areas and the variables processes get").set_defaults(
        func=_where)
    du = sub.add_parser("du", help="disk use per area (a hard-linked file counts once) and the largest entries")
    du.add_argument("--top", type=int, default=10)
    du.add_argument("--json", action="store_true")
    du.set_defaults(func=_du)
    gc = sub.add_parser("gc", help="remove least recently used entries and unreferenced objects")
    gc.add_argument("--max-size", type=_size, help="keep the entry areas under this size (e.g. 300G)")
    gc.add_argument("--older-than", type=float, metavar="DAYS", help="remove entries unused for this many days")
    gc.add_argument("--dry-run", action="store_true")
    gc.set_defaults(func=_gc)
    for name, helptext in (("pin", "keep these paths through gc"), ("unpin", "let gc remove these paths again")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("paths", nargs="+", type=Path)
        p.set_defaults(func=_pin)
    dd = sub.add_parser("dedupe", help="replace large files with hard links to shared objects (read-only after)")
    dd.add_argument("directories", nargs="+", type=Path)
    dd.add_argument("--min-size", type=_size, default=cache.LINK_MIN)
    dd.add_argument("--dry-run", action="store_true")
    dd.set_defaults(func=_dedupe)
    put = sub.add_parser("put", help="publish a directory as a cache entry (bundles, weights, tests, builds)")
    put.add_argument("area", choices=cache.ENTRY_AREAS)
    put.add_argument("directory", type=Path)
    put.add_argument("--label", help="a readable name; the key adds the digest of the directory's files")
    put.add_argument("--key", help="the exact entry key (default: label + content digest)")
    put.add_argument("--move", action="store_true", help="move the directory in instead of copying it")
    put.set_defaults(func=_put)
    reg = sub.add_parser("register", help="index an existing build or checkout in place (a symlink; never moved)")
    reg.add_argument("area", choices=cache.ENTRY_AREAS)
    reg.add_argument("path", type=Path)
    reg.add_argument("--label", help="a readable name (default: the directory's name)")
    reg.add_argument("--input", action="append", default=[], metavar="K=V",
                     help="what produced it (default: a checkout's commit, else its path)")
    reg.set_defaults(func=_register)
    cpus = sub.add_parser("cpus", help="the host's shared CPU pool: who holds slots, who waits (merlin.common.cpu_pool)")
    cpus.add_argument("--json", action="store_true")
    cpus.set_defaults(func=_cpus)
    sub.add_parser("env", help="shell exports pointing package and model caches at the store").set_defaults(func=_env)
