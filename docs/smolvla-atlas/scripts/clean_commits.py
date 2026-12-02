#!/usr/bin/env python3
"""Rebuild a merged integration branch as a few logical commits on the clean base branch.

usage: clean_commits.py REPO_DIR BASE_BRANCH MERGE_BRANCH GROUPS_JSON EXCLUDES_OUT [--no-verify]

GROUPS_JSON: [{"message": "...", "include": ["glob", ...], "exclude": ["glob", ...]}, ...]
Paths are assigned to the first group whose include globs match. Files listed by the
bulk rule are left out of every commit and written to EXCLUDES_OUT (path, size, sha256).
At the end the script checks: committed tree == merged tree minus excluded files.
"""

import fnmatch
import hashlib
import json
import subprocess
import sys

repo, base, merge, groups_path, excl_out = sys.argv[1:6]
no_verify = "--no-verify" in sys.argv
groups = json.load(open(groups_path))
rule = groups[0].get("bulk_rule") if groups and "bulk_rule" in groups[0] else None
groups = [g for g in groups if "message" in g]


def git(*a, inp=None):
    return subprocess.run(["git", "-C", repo, *a], input=inp, capture_output=True, text=True, check=True).stdout


def is_bulk(path: str, size: int) -> bool:
    if rule == "merlin":
        if path.startswith("examples/atlas/"):
            keep_ext = (".py", ".md", ".txt", ".csv", ".c", ".h", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".S")
            if path.endswith(keep_ext):
                return size > 1_000_000
            if path.endswith(".json"):
                return size > 65_536
            return True
        return size > 1_000_000
    return size > 1_000_000


assert git("branch", "--show-current").strip() == base, "check out the clean base branch first"
status = [l.split("\t") for l in git("diff", "--name-status", "--no-renames", base, merge).splitlines()]
changes, excluded = [], []
for kind, path in status:
    if "__pycache__" in path or path.endswith(".pyc"):
        continue  # compiled caches never belong in git
    if kind == "D":
        changes.append((kind, path))
        continue
    size = int(git("cat-file", "-s", f"{merge}:{path}"))
    if is_bulk(path, size):
        blob = subprocess.run(
            ["git", "-C", repo, "cat-file", "blob", f"{merge}:{path}"], capture_output=True, check=True
        ).stdout
        excluded.append({"path": path, "bytes": size, "sha256": hashlib.sha256(blob).hexdigest()})
    else:
        changes.append((kind, path))

assigned = {i: [] for i in range(len(groups))}
left = []
for kind, path in changes:
    for i, g in enumerate(groups):
        if any(fnmatch.fnmatch(path, p) for p in g["include"]) and not any(
            fnmatch.fnmatch(path, p) for p in g.get("exclude", [])
        ):
            assigned[i].append((kind, path))
            break
    else:
        left.append((kind, path))
if left:
    sys.exit("unassigned paths:\n" + "\n".join(f"{k} {p}" for k, p in left[:50]))

for i, g in enumerate(groups):
    items = assigned[i]
    if not items:
        continue
    adds = [p for k, p in items if k != "D"]
    dels = [p for k, p in items if k == "D"]
    for chunk in range(0, len(adds), 500):
        git("checkout", merge, "--", *adds[chunk : chunk + 500])
    for chunk in range(0, len(dels), 500):
        git("rm", "-q", "--", *dels[chunk : chunk + 500])
    args = ["commit", "-q", "-m", g["message"]] + (["--no-verify"] if no_verify else [])
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"commit failed for group {i}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    print(
        f"{git('rev-parse', '--short', 'HEAD').strip()}  {len(adds):4d} added/modified {len(dels):3d} deleted  {g['message'].splitlines()[0]}"
    )

json.dump(excluded, open(excl_out, "w"), indent=1)
# verification: HEAD tree == merged tree minus excluded paths
diff = git("diff", "--name-only", "--no-renames", "HEAD", merge).split()
extra = sorted(
    p for p in set(diff) - {e["path"] for e in excluded} if "__pycache__" not in p and not p.endswith(".pyc")
)
print(
    f"excluded {len(excluded)} files ({sum(e['bytes'] for e in excluded) / 1e6:.1f} MB); tree differs from merge only in excluded files: {not extra}"
)
if extra:
    sys.exit("unexpected differences:\n" + "\n".join(extra[:30]))
