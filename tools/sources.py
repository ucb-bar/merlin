#!/usr/bin/env python3
"""Read pinned source revisions without installing or changing their checkouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys


LOCK = Path(__file__).resolve().parent.parent / "sources.lock.json"


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def load_sources() -> dict:
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("sources"), dict):
        raise ValueError("unsupported source lock format")
    for name, source in data["sources"].items():
        for field in ("commit", "tree"):
            value = source.get(field, "")
            if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name}: invalid {field} identity")
    return data["sources"]


def verify(repo: Path, source: dict) -> None:
    commit = source["commit"]
    kind = git(repo, "cat-file", "-t", commit).decode().strip()
    if kind != "commit":
        raise ValueError(f"{commit} is not a commit")
    tree = git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    if tree != source["tree"]:
        raise ValueError(f"source tree differs from the lock: {tree}")


def show(repo: Path, source: dict, name: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\x00" in name:
        raise ValueError("file must be a repository-relative path without '..'")
    # An exact object lookup avoids interpreting the file as a Git path pattern.
    spec = f"{source['commit']}:{path.as_posix()}"
    if git(repo, "cat-file", "-t", spec).decode().strip() != "blob":
        raise ValueError("requested path is not a file")
    sys.stdout.buffer.write(git(repo, "cat-file", "blob", spec))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list pinned sources")
    check = commands.add_parser("check", help="verify pinned objects in an existing repository")
    check.add_argument("source")
    check.add_argument("--repo", type=Path, required=True)
    display = commands.add_parser("show", help="write one pinned source file to stdout")
    display.add_argument("source")
    display.add_argument("file")
    display.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    try:
        sources = load_sources()
        if args.command == "list":
            for name, source in sources.items():
                print(f"{name:24} {source['commit']}  {source['branch']}")
            return 0
        if args.source not in sources:
            raise ValueError(f"unknown source: {args.source}")
        source = sources[args.source]
        verify(args.repo, source)
        if args.command == "show":
            show(args.repo, source, args.file)
        else:
            print(json.dumps({"source": args.source, "commit": source["commit"],
                              "tree": source["tree"], "verified": True}, indent=2))
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            detail = exc.stderr.decode(errors="replace").strip()
            print(f"source check failed: {detail}", file=sys.stderr)
        else:
            print(f"source check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
