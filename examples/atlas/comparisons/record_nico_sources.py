#!/usr/bin/env python3
"""Record exact #26 source bytes before migrating its model bringup into Merlin.

The ownership labels are a review queue, not an import decision. This command
reads Git objects only and never checks out or changes the Atlas source tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def owner(path: str) -> str:
    if path.startswith(("lib/", "include/", "test/lit/")) or path in {
        "tools/atlas-opt.cpp",
        "tools/atlas-emit.cpp",
        "tools/lower_atlas_program.py",
    }:
        return "atlas_compiler"
    if path.startswith("third_party/") or path == ".gitmodules":
        return "pinned_dependency"
    if path.startswith(("docs/",)) or path in {"README.md", "CMakeLists.txt"}:
        return "documentation_or_build_review"
    if path.startswith(("test/", "runtime/")):
        return "merlin_model_tests" if path.startswith("test/") else "merlin_runtime_review"
    if path.startswith("tools/"):
        return "merlin_bringup_review"
    return "review"


def manifest(repo: Path, base: str, head: str) -> dict:
    base_sha = git(repo, "rev-parse", base).decode().strip()
    head_sha = git(repo, "rev-parse", head).decode().strip()
    # Compare the two named trees exactly. A three-dot diff silently substitutes
    # their merge base when the current target branch has moved independently.
    diff = git(repo, "diff", "--name-status", "--no-renames", base_sha, head_sha).decode()
    entries = []
    for line in diff.splitlines():
        status, path = line.split("\t", 1)
        tree = git(repo, "ls-tree", head_sha, "--", path).decode().partition("\t")[0].split()
        raw = None if status == "D" or tree[1] == "commit" else git(repo, "show", f"{head_sha}:{path}")
        entries.append(
            {
                "path": path,
                "change": status,
                "candidate_owner": owner(path),
                "git_object": tree[2] if tree else None,
                "bytes": len(raw) if raw is not None else None,
                "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
            }
        )
    return {
        "schema": "merlin.atlas_bringup_source_inventory.v1",
        "source_repo": "ucb-bar/atlas-mlir",
        "comparison": "tree_to_tree",
        "comparison_base": base_sha,
        "source_commit": head_sha,
        "entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-mlir", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = manifest(args.atlas_mlir, args.base, args.head)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"recorded {len(result['entries'])} source paths at {result['source_commit']}")


if __name__ == "__main__":
    main()
