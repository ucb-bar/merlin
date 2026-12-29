"""Snapshot: copy the workspace after the turn, so the grade reflects exactly what the turn left behind.

Large files are hard links to the Merlin cache's objects (:func:`merlin.common.cache.copy_tree`): a
round that leaves a 2 GB file unchanged adds nothing to the run's size.

Each snapshot gets a :func:`digest` of its content, recorded with the round: two rounds with the
same digest left the same files behind, so one grade serves both when grading runs in the
background. :func:`prune` removes what grading built in a snapshot once nothing needs it, and
:func:`restore` puts a snapshot back into the workspace (after rounds the run's decision discarded, or
a run's best round after failing rounds, ``budget.restore_after``; :func:`restore_round`).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

from merlin.agent.nodes.steps.base import RoundContext, StepResult
from merlin.common import cache
from merlin.oot.repository.versions import AUTHOR_SCRATCH

# What a snapshot never holds, and the top-level directories that hold build output (as in oot.git).
UNCOPIED = (".git", "__pycache__", ".pytest_cache", AUTHOR_SCRATCH)
IGNORE = shutil.ignore_patterns(*UNCOPIED)
OUTPUTS = ("build", "out")


@dataclass(frozen=True)
class Snapshot:
    name: str = "snapshot"

    def run(self, ctx: RoundContext) -> StepResult:
        if not ctx.config.snapshot:
            ctx.graded_path = ctx.config.workspace
            return None
        dst = ctx.round_dir / "snapshot"
        if dst.exists():
            shutil.rmtree(dst)
        cache.copy_tree(ctx.config.workspace, dst, ignore=IGNORE)
        ctx.graded_path = dst
        ctx.digest = digest(dst)
        return None


def digest(tree: Path) -> str:
    """A content digest of a snapshot: relative paths, the executable bit, and file contents.

    A large file is a hard link to a cache object (named by its content), so its inode stands for
    its bytes: unchanged large files cost nothing to digest. Equal digests mean equal trees; two equal
    trees can only differ in digest when the same large content was stored twice.
    """
    h = hashlib.sha256()
    for root, dirs, files in os.walk(tree):
        dirs.sort()
        for name in sorted(files):
            path = Path(root) / name
            rel = path.relative_to(tree).as_posix()
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                body = b"link:" + os.readlink(path).encode()
            elif info.st_size >= cache.LINK_MIN and info.st_nlink > 1:
                body = f"inode:{info.st_dev}:{info.st_ino}".encode()
            else:
                body = hashlib.sha256(path.read_bytes()).digest()
            h.update(rel.encode() + b"\0" + (b"x" if info.st_mode & 0o111 else b"-") + body + b"\0")
    return h.hexdigest()


def prune(round_dir: Path, run_dir: Path, index: int) -> int:
    """Remove a graded round's build output: ``build/`` and ``out/`` in its snapshot, and its ``oot-run`` outputs.

    The snapshot's sources stay (they are the record of what was graded). Returns the bytes freed.
    """
    paths = [round_dir / "snapshot" / name for name in OUTPUTS]
    paths += sorted((run_dir / "oot-run").glob(f"round-{index:03d}-*"))
    paths += [run_dir / kind / f"round-{index:03d}" for kind in ("gates", "measure")]
    freed = 0
    for path in paths:
        if path.is_symlink() or path.is_file():
            freed += path.lstat().st_size
            path.unlink()
        elif path.is_dir():
            freed += sum(p.lstat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
            shutil.rmtree(path, ignore_errors=True)
    return freed


def restore_round(run_dir: Path, index: int, commit: str | None, workspace: Path) -> bool:
    """Put round ``index``'s graded files back into the workspace: its snapshot, else its commit in oot.git.

    Returns False (and changes nothing) when the run kept neither.
    """
    snapshot = run_dir / "rounds" / f"{index:03d}" / "snapshot"
    if snapshot.is_dir():
        restore(snapshot, workspace)
        return True
    history = run_dir / "oot.git"
    if commit is None or not history.is_dir():
        return False
    from merlin.oot.repository import versions

    tree = run_dir / "rounds" / f"{index:03d}" / "restore"
    shutil.rmtree(tree, ignore_errors=True)
    try:
        versions.extract(history, commit, tree)
        restore(tree, workspace)
    finally:
        shutil.rmtree(tree, ignore_errors=True)
    return True


def restore(snapshot: Path, workspace: Path) -> None:
    """Make the workspace hold the snapshot's files again.

    What snapshots never copy (``.git``, caches) and the workspace's build output stay as they are;
    the snapshot's own build output (grading may have added to it) is not copied back. Restored
    files are writable copies, never links to cache objects.
    """
    keep = (*UNCOPIED, *OUTPUTS)
    for entry in workspace.iterdir():
        if entry.name in keep:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    for entry in snapshot.iterdir():
        if entry.name in keep:
            continue
        dest = workspace / entry.name
        if entry.is_dir() and not entry.is_symlink():
            shutil.copytree(entry, dest, symlinks=True, ignore=IGNORE)
            copied = [Path(root) / name for root, _, files in os.walk(dest) for name in files]
        else:
            shutil.copy2(entry, dest, follow_symlinks=False)
            copied = [dest]
        for path in copied:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and not info.st_mode & stat.S_IWUSR:
                path.chmod(info.st_mode | stat.S_IWUSR)
