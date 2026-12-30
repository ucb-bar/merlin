"""A compiler's version history: one git repository per run, outside the author's workspace.

Every graded round is committed exactly as it was graded (the snapshot, not the
live workspace), and every finished run is tagged ``version-<n>`` with its
experiment records in ``experiment/``. The history lives in ``<run_dir>/oot.git``,
which the author's sandbox cannot write, so the history is the grader's view and
cannot be rewritten by the agent.

Git runs with hooks, filters and fsmonitor disabled and without system or user
configuration, so nothing in a workspace can make Merlin execute code.

``export`` gives a normal repository with the full history; ``extract`` writes the
files of one version, which is how a new run is *seeded* from an earlier one.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from merlin.common import cache

AUTHOR = ("merlin-architect", "merlin-architect@localhost")
AUTHOR_SCRATCH = ".tmp"
_SAFE = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "commit.gpgsign=false",
         "-c", "tag.gpgsign=false", "-c", "core.autocrlf=false", "-c", "filter.lfs.required=false"]  # fmt: skip


class VersionError(RuntimeError):
    pass


def git(git_dir: Path, *args: str, work_tree: Path | None = None, check: bool = True,
        index: Path | None = None, preserve_whitespace: bool = False) -> str:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": AUTHOR[0],
        "GIT_AUTHOR_EMAIL": AUTHOR[1],
        "GIT_COMMITTER_NAME": AUTHOR[0],
        "GIT_COMMITTER_EMAIL": AUTHOR[1],
        "GIT_TERMINAL_PROMPT": "0",
    }
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    command = ["git", *_SAFE, f"--git-dir={git_dir}"]
    if work_tree is not None:
        command.append(f"--work-tree={work_tree}")
    proc = subprocess.run([*command, *args], capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        raise VersionError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout if preserve_whitespace else proc.stdout.strip()


def init(git_dir: Path, *, seed: Path | None = None) -> None:
    """Create the history, empty or continuing a seed's history (a run dir's oot.git or any repository)."""
    if git_dir.exists():
        return
    if seed is None:
        git_dir.parent.mkdir(parents=True, exist_ok=True)
        git(git_dir, "init", "--bare", "--initial-branch=main", str(git_dir))
        return
    source = seed / "oot.git" if (seed / "oot.git").is_dir() else seed
    subprocess.run(["git", *_SAFE, "clone", "--bare", "--quiet", str(source), str(git_dir)],
                   check=True, capture_output=True)  # fmt: skip


def commit(git_dir: Path, tree: Path, message: str) -> str:
    """Commit ``tree`` as the next state of ``main`` (even if nothing changed) and return the commit id."""
    # Everything that was graded, including files the author's .gitignore names, but not build output.
    git(git_dir, "rm", "--cached", "--quiet", "-r", "--ignore-unmatch", "--", AUTHOR_SCRATCH,
        work_tree=tree)
    git(git_dir, "add", "--all", "--force", "--", ".", ":!build", ":!out", f":!{AUTHOR_SCRATCH}",
        ":(exclude,glob)**/__pycache__/**", work_tree=tree)
    git(git_dir, "commit", "--allow-empty", "--quiet", "-m", message, work_tree=tree)
    return head(git_dir)


def head(git_dir: Path, ref: str = "HEAD") -> str:
    return git(git_dir, "rev-parse", ref)


def combine(git_dir: Path, base: str, incumbent: str, candidate: str) -> tuple[str | None, str]:
    """Combine snapshots using a private index and Git's built-in text merge."""
    with tempfile.TemporaryDirectory(prefix="merlin-integration-") as tmp:
        directory = Path(tmp)
        index = directory / "index"
        git(git_dir, "read-tree", "-i", "-m", base, incumbent, candidate, index=index)
        conflicts = {}
        for entry in git(git_dir, "ls-files", "--unmerged", "-z", index=index).split("\0"):
            if not entry:
                continue
            metadata, _, path = entry.partition("\t")
            mode, blob, stage = metadata.split()
            conflicts.setdefault(path, {})[stage] = (mode, blob)
        paths = [path for path, entries in sorted(conflicts.items())
                 if not _merge_file(git_dir, directory, index, path, entries)]
        if paths:
            return None, "overlapping edits in " + ", ".join(paths)
        tree = git(git_dir, "write-tree", index=index)
    if tree == head(git_dir, f"{incumbent}^{{tree}}"):
        return None, "no compiler changes"
    return git(git_dir, "commit-tree", tree, "-p", incumbent, "-p", candidate,
               "-m", f"Integrate compiler candidate {candidate[:12]}"), ""


def _merge_file(git_dir: Path, directory: Path, index: Path, path: str, entries: dict) -> bool:
    from merlin.oot.repository.hooks import KNOBS

    modes = {mode for mode, _ in entries.values()}
    if path == "NOTES.md" and {"2", "3"} <= entries.keys() and modes == {"100644"}:
        # Keep both authors' records even for add/add. Never apply union merging to executable files.
        try:
            records = [git(git_dir, "cat-file", "blob", entries[n][1], preserve_whitespace=True) for n in ("2", "3")]
        except UnicodeDecodeError:
            return False
        merged = directory / "notes"
        merged.write_text("\n\n---\n\n".join(dict.fromkeys(records)))
        blob = git(git_dir, "hash-object", "-w", "--no-filters", str(merged))
        git(git_dir, "update-index", "--add", "--cacheinfo", "100644", blob, path, index=index)
        return True
    if set(entries) != {"1", "2", "3"} or modes not in ({"100644"}, {"100755"}):
        return False
    files = []
    for stage in ("2", "1", "3"):
        blob = entries[stage][1]
        file = directory / stage
        with file.open("wb") as data:
            subprocess.run(["git", *_SAFE, f"--git-dir={git_dir}", "cat-file", "blob", blob],
                           stdout=data, check=True)
        files.append(file)
    result = directory / "merged"
    # Separate lines can still change the domain and value of the same parameter.
    # Other files get Git's built-in text merge, without any author-defined driver.
    structured = path == KNOBS
    if not structured:
        merged = subprocess.run(["git", "merge-file", "-p", *files], capture_output=True, cwd=directory, check=False)
        if not merged.returncode:
            result.write_bytes(merged.stdout)
        else:
            structured = True
    if structured:
        if modes != {"100644"}:
            return False
        if path == KNOBS:
            from merlin.oot.repository.knob_merge import merge
        elif path == "pyproject.toml":
            from merlin.oot.repository.package_merge import merge
        else:
            return False
        try:
            text = merge(*(file.read_text() for file in (files[1], files[0], files[2])))
        except UnicodeDecodeError:
            return False
        if text is None:
            return False
        result.write_text(text)
    blob = git(git_dir, "hash-object", "-w", "--no-filters", str(result))
    git(git_dir, "update-index", "--add", "--cacheinfo", next(iter(modes)), blob, path, index=index)
    return True


def tag(git_dir: Path, name: str, message: str, ref: str = "HEAD") -> None:
    """Tag ``ref`` as ``name``, moving the tag if it exists."""
    git(git_dir, "tag", "--annotate", "--force", name, ref, "-m", message)


def versions(git_dir: Path) -> list[str]:
    if not git_dir.is_dir():
        return []
    names = git(git_dir, "tag", "--list", "version-*").split()
    return sorted(names, key=lambda n: int(n.split("-")[1]))


def next_version(git_dir: Path) -> str:
    existing = versions(git_dir)
    return f"version-{int(existing[-1].split('-')[1]) + 1 if existing else 1}"


def extract(git_dir: Path, ref: str, dest: Path) -> str:
    """Write the files of ``ref`` into ``dest`` (no history); return the commit id."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", *_SAFE, f"--git-dir={git_dir}", "archive", ref],
                             capture_output=True, check=False)  # fmt: skip
    if archive.returncode != 0:
        raise VersionError(f"cannot read {ref} from {git_dir}: {archive.stderr.decode().strip()}")
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)
    return head(git_dir, f"{ref}^{{commit}}")


def export(git_dir: Path, dest: Path) -> None:
    """A normal clone with the whole history, for review or publishing."""
    if dest.exists():
        raise VersionError(f"{dest} already exists")
    subprocess.run(["git", *_SAFE, "clone", "--quiet", str(git_dir), str(dest)], check=True, capture_output=True)


SNAPSHOT_IGNORE = shutil.ignore_patterns(".git", "build", "out", "__pycache__", AUTHOR_SCRATCH)


def snapshot_into(workspace: Path, dest: Path) -> Path:
    """Copy a workspace without version-control data or build output."""
    if dest.exists():
        shutil.rmtree(dest)
    cache.copy_tree(workspace, dest, ignore=SNAPSHOT_IGNORE)
    return dest
