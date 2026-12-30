"""Experiment manifests: where a launch lands under ``out/experiments`` and what it recorded.

A study selects a design at launch and uses its filename for the experiment name.
The default location is ``<out>/experiments/<design>/<name>/``. Each launch is one run, ``runs/<run id>/`` (``paths.run_dir``: UTC time plus a
short label). Two small JSON files say what is there (docs/12-output-directories-and-cache/README.md):

``experiment.json``  design, name, the source config (repository-relative when it is in the checkout),
                     git rev when created, inputs (paths, sizes and sha256 where cheap), owner and
                     session, created/updated and the last run.
``run.json``         per run: git rev and dirty flag, command line, cwd, host, pid, inputs, start and
                     end time, status (``running``, ``done``, ``failed``, ``interrupted``, or what the
                     caller says, e.g. an agent stop reason) and the run's size once finished.

:func:`start` creates (or, for a resume, reopens) a run and writes both files; :func:`finish` stamps the
end, compresses the run's logs (``disk.finish_run``) and records its size. Nothing here is needed to
read a run: the files are for people, ``merlin out ls`` and :func:`latest` (resume and reports).
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from merlin.common import paths

MANIFEST = "experiment.json"
RUN = "run.json"
STUB = "ARCHIVED.json"
#: The experiment a config outside ``examples/experiments/<design>/<name>/`` belongs to.
MISC = "misc"
#: Inputs at most this large get a sha256 (files) or a tree digest (directories of at most DIGEST_FILES files).
DIGEST_MAX = 256 << 20
DIGEST_FILES = 200
FINISHED = ("done",)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: Mapping[str, Any]) -> None:
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    partial.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    partial.replace(path)


def source_of(config: Path | None) -> tuple[str, str] | None:
    """Resolve the selected design and study name for a catalog entry or a local run."""
    if config is None:
        return None
    path = Path(config).resolve()
    if path.is_file() and path.parent.name in ("full", "pilots") and path.parent.parent.name == "experiments":
        from merlin.agent.config import read_settings

        return read_settings(path)["design"], path.stem
    if path.parent.parent.parent.name == "experiments" and path.suffix == ".json":
        return path.parent.parent.name, path.parent.name
    return None


def identify(config: Path | None, fallback: str, *, design: str | None = None) -> tuple[str, str]:
    """The experiment a config belongs to: its folder, else ``(design or misc, fallback)``."""
    found = source_of(config)
    if found:
        return (design or found[0], found[1])
    return (design or MISC, fallback)


def locate(run: Path) -> tuple[str, str] | None:
    """``(design, name)`` when ``run`` is ``<out>/experiments/<design>/<name>/runs/<id>``, else None."""
    run = Path(run).absolute()
    try:
        rel = run.relative_to(paths.experiments_dir().absolute())
    except ValueError:
        return None
    parts = rel.parts
    return (parts[0], parts[1]) if len(parts) == 4 and parts[2] == "runs" else None


def git_state(root: Path | None = None) -> dict[str, Any]:
    """``{"rev", "dirty"}`` of the checkout (tracked changes only); empty outside a git checkout."""
    root = root or paths.repo_root()
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-uno"], capture_output=True,
                               text=True, timeout=30, check=True).stdout.strip() != ""  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"rev": rev, "dirty": dirty}


def _small_tree(directory: Path) -> bool:
    total = 0
    for count, item in enumerate(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()):
        total += item.stat().st_size
        if count >= DIGEST_FILES or total > DIGEST_MAX:
            return False
    return True


def describe_input(path: Path) -> dict[str, Any]:
    """One input: its path, size, and its sha256 (a file) or tree digest (a directory) when that is cheap.

    Digests come from ``merlin.common.cache`` (memoized by path, mtime and size), so an unchanged input
    costs a stat the second time.
    """
    from merlin.common import cache

    path = Path(path)
    row: dict[str, Any] = {"path": str(path)}
    with contextlib.suppress(OSError):
        if path.is_file():
            row["bytes"] = path.stat().st_size
            if row["bytes"] <= DIGEST_MAX:
                row["sha256"] = cache.sha256(path)
        elif path.is_dir():
            row["kind"] = "directory"
            if _small_tree(path):
                row["tree_sha256"] = cache.tree_digest(path)
        else:
            row["missing"] = True
    return row


def _source(config: Path | None) -> str | None:
    if config is None:
        return None
    config = Path(config).resolve()
    with contextlib.suppress(ValueError):
        return str(config.relative_to(paths.repo_root().resolve()))
    return str(config)


def _owner() -> dict[str, Any]:
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = str(os.getuid())
    # ``MERLIN_SESSION`` is a free label for whoever started the run; unset, the record holds none.
    return {"user": user, "host": socket.gethostname(), "session": os.environ.get("MERLIN_SESSION") or None}


def start(design: str, name: str, config_path: Path | None = None, inputs: Mapping[str, Path] | None = None, *,
          label: str | None = None, run: Path | None = None, command: list[str] | None = None) -> Path:  # fmt: skip
    """Begin a run of experiment ``design/name``; returns its directory.

    ``run`` reopens an existing run directory (a resume: its ``run.json`` keeps its start and gains a
    ``resumed`` entry); otherwise a new ``runs/<run id>`` is created with ``label``. Writes or updates
    ``experiment.json`` and writes ``run.json`` with status ``running``.
    """
    exp = paths.experiment_dir(design, name)
    run = Path(run) if run is not None else paths.run_dir(design, name, label)
    run.mkdir(parents=True, exist_ok=True)
    described = {str(k): describe_input(Path(v)) for k, v in (inputs or {}).items()}
    git = git_state()
    now = _now()
    manifest = _read(exp / MANIFEST)
    manifest = {"schema": "merlin.experiment", "design": design, "name": name, "created": now, "git": git,
                **manifest, "updated": now, "last_run": run.name, "owner": _owner()}  # fmt: skip
    if config_path is not None:
        manifest["source"] = _source(config_path)
    manifest["inputs"] = {**manifest.get("inputs", {}), **described}
    exp.mkdir(parents=True, exist_ok=True)
    _write(exp / MANIFEST, manifest)
    record = _read(run / RUN)
    if record:
        record.setdefault("resumed", []).append(now)
    else:
        record = {"schema": "merlin.experiment-run", "design": design, "name": name, "run": run.name,
                  "label": label, "started": now}  # fmt: skip
    record.update({"status": "running", "ended": None, "git": git, "command": command or list(sys.argv),
                   "cwd": os.getcwd(), "pid": os.getpid(), "inputs": described, **_owner()})  # fmt: skip
    if config_path is not None or "config" not in record:
        record["config"] = _source(config_path)
    _write(run / RUN, record)
    return run


def finish(run: Path, status: str = "done", *, detail: str | None = None, compress: bool = True) -> dict[str, Any]:
    """End a run: status, end time, its logs compressed (``disk.finish_run``) and its size. Returns ``run.json``."""
    from merlin.common import cache, disk

    run = Path(run)
    if compress:
        disk.finish_run(run)
    record = _read(run / RUN)
    record.update({"status": status, "ended": _now(), "bytes": cache.tree_bytes(run) if run.is_dir() else 0})
    if detail:
        record["detail"] = detail
    if run.is_dir():
        _write(run / RUN, record)
    located = locate(run)
    if located:
        exp = paths.experiment_dir(*located)
        manifest = _read(exp / MANIFEST)
        if manifest:
            _write(exp / MANIFEST, {**manifest, "updated": record["ended"]})
    return record


@contextlib.contextmanager
def recording(run: Path, config_path: Path | None = None, inputs: Mapping[str, Path] | None = None, *,
              label: str | None = None) -> Iterator[dict]:  # fmt: skip
    """Record a run that lies in an experiment (:func:`locate`) while the block runs; elsewhere, do nothing.

    ``label`` is the one the run was proposed with (:func:`latest` matches on it; default: the config's stem).

    The block may set ``outcome["status"]`` (and ``"detail"``); an exception records ``failed`` (or
    ``interrupted`` for Ctrl-C and SIGTERM-as-exception) and propagates. Logs are compressed only for a
    run that ends without an exception, as before.
    """
    outcome: dict[str, Any] = {"status": "done"}
    located = locate(run)
    if located is None:
        yield outcome
        return
    start(*located, config_path, inputs, run=run,
          label=label or (Path(config_path).stem if config_path is not None else None))  # fmt: skip
    try:
        yield outcome
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        with contextlib.suppress(Exception):
            finish(run, status, detail=f"{type(exc).__name__}: {exc}"[:500], compress=False)
        raise
    finish(run, outcome["status"], detail=outcome.get("detail"), compress=outcome.get("compress", True))


def runs(design: str, name: str) -> list[Path]:
    """The experiment's run directories, oldest first: by the start time in the run id, then by ctime
    (two runs started in the same second)."""
    directory = paths.experiment_dir(design, name) / "runs"
    found = [p for p in directory.iterdir() if p.is_dir() and not p.is_symlink()] if directory.is_dir() else []
    return sorted(found, key=lambda p: (p.name.partition("-")[0], p.stat().st_ctime_ns, p.name))


def run_label(run: Path) -> str | None:
    """The label a run was started with (``run.json``, else the id after its timestamp)."""
    recorded = _read(Path(run) / RUN)
    if "label" in recorded:
        return recorded["label"]
    _, _, rest = Path(run).name.partition("-")
    return rest or None


def latest(design: str, name: str, label: str | None = None, *, unfinished: bool = False) -> Path | None:
    """The newest run of ``design/name`` (with ``label``, if given); with ``unfinished``, only one not ``done``.

    Archived runs (an ``ARCHIVED.json`` stub) are skipped.
    """
    for run in reversed(runs(design, name)):
        if (run / STUB).exists() or (label is not None and run_label(run) != label):
            continue
        if unfinished and _read(run / RUN).get("status") in FINISHED:
            continue
        return run
    return None


__all__ = ["MANIFEST", "MISC", "RUN", "STUB", "describe_input", "finish", "git_state", "identify", "latest",
           "locate", "recording", "run_label", "runs", "source_of", "start"]  # fmt: skip
