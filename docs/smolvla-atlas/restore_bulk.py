#!/usr/bin/env python3
"""Restore the large generated files that feat/smolvla-atlas leaves out of git.

Every file in bulk-manifest.json exists byte-for-byte on an archive branch
(archive/smolvla-atlas/<task>) of the same repo. This script fetches those
branches, writes each file into a checkout of feat/smolvla-atlas and checks
its sha256.

usage:
  python docs/smolvla-atlas/restore_bulk.py --repo merlin=/path/to/merlin \
      [--repo model2mlir=/path/to/model2mlir] [--repo chipyard=/path/to/chipyard] \
      [--only examples/atlas/whole-model/fixtures/quantized_chain_mlp_layer0]

Repos you do not pass are skipped. --only restricts to paths with that prefix.
Existing files with the right hash are left alone; a wrong hash is an error.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

MANIFEST = Path(__file__).with_name("bulk-manifest.json")


def git(repo, *args, binary=False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=not binary)
    if r.returncode:
        sys.exit(f"git {' '.join(args)} failed in {repo}:\n{r.stderr}")
    return r.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", action="append", default=[], help="NAME=PATH of a feat/smolvla-atlas checkout")
    p.add_argument("--only", default="", help="restore only paths starting with this prefix")
    p.add_argument("--remote", default=None, help="git remote to fetch from (default: the manifest URL)")
    args = p.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    targets = dict(item.split("=", 1) for item in args.repo)
    unknown = set(targets) - set(manifest["repos"])
    if unknown:
        sys.exit(f"unknown repo name(s): {sorted(unknown)}; known: {sorted(manifest['repos'])}")
    total = 0
    for name, path in targets.items():
        repo = Path(path).resolve()
        entry = manifest["repos"][name]
        files = [f for f in entry["files"] if f["path"].startswith(args.only)]
        branches = sorted({f["archive_branch"] for f in files})
        remote = args.remote or entry["remote"]
        for b in branches:
            print(f"[{name}] fetching {b} from {remote}")
            git(repo, "fetch", "--quiet", remote, f"+refs/heads/{b}:refs/smolvla-archive/{b}")
        for f in files:
            dest = repo / f["path"]
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == f["sha256"]:
                continue
            if dest.exists():
                sys.exit(f"{dest} exists with a different sha256; move it away first")
            data = git(repo, "cat-file", "blob", f"refs/smolvla-archive/{f['archive_branch']}:{f['path']}", binary=True)
            if hashlib.sha256(data).hexdigest() != f["sha256"]:
                sys.exit(f"sha256 mismatch for {f['path']} on {f['archive_branch']}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            total += 1
        print(f"[{name}] {len(files)} manifest files checked")
    print(f"restored {total} file(s)")


if __name__ == "__main__":
    main()
