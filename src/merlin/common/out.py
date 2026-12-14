"""The generated-output folder ``out/``: what is in it, how big it is, and how to keep it small (``merlin out``).

The layout is fixed (docs/out-layout.md; the names come from :mod:`merlin.common.paths`)::

    cached/       the shared store (merlin cache; never touched here)
    models/       captured model bundles, <workload>/<format>/{bundle,inspect,native}
    tools/        derived tool outputs reused across experiments, <tool>/<design>/
    experiments/  <design>/<name>/{experiment.json, runs/<run id>/run.json, ...} (merlin.common.experiment)
    build/  artifacts/  runs/ (legacy)
    archive/      <design>__<name>[__<run>].tar.zst (.tar.gz without zstd) and INDEX.tsv
    scratch/      ephemeral; gc removes entries older than a few days
    INDEX.md      written by :func:`write_index`

:func:`experiments` and :func:`du` describe it (a hard-linked file counts once, in the first area that
holds it, ``cached`` first). :func:`archive` packs an experiment or one of its runs, verifies the archive
(every member listed, every file's sha256 compared) before deleting the source, appends a row to
``archive/INDEX.tsv`` and leaves an ``ARCHIVED.json`` stub where the data was; :func:`restore` is the
inverse. :func:`gc` removes old ``scratch/`` entries and empty directories and reports idle experiments,
never deleting one.

Safety (:func:`problems`): nothing is packed or removed that a live process holds open (``/proc/*/fd``,
``/proc/*/cwd``) or a running ``run.json`` names, that holds an immutable file (``lsattr`` ``i``), or that
was modified in the last two hours unless ``force``. Paths are walked with ``lstat`` only: a symlink is
kept or packed as a link and never followed, and a target reached through a symlink is refused.
"""

from __future__ import annotations

import array
import contextlib
import fcntl
import hashlib
import json
import os
import socket
import stat
import tarfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from merlin.common import disk, paths
from merlin.common.experiment import MANIFEST, RUN, STUB

#: Top-level areas in the order ``du`` attributes shared (hard-linked) bytes.
AREAS = ("cached", "models", "tools", "experiments", "build", "artifacts", "runs", "archive", "scratch")
ABOUT = {
    "cached": "shared content-addressed cache (merlin cache)",
    "models": "captured model bundles: <workload>/<format>/{bundle,inspect,native}",
    "tools": "derived tool outputs: <tool>/<design>/ (circt facts, cca)",
    "experiments": "one folder per experiment: <design>/<name>/runs/<run id>",
    "build": "build outputs",
    "artifacts": "curated products for papers and releases",
    "runs": "legacy aet suite runs",
    "archive": "packed cold experiments and runs, INDEX.tsv",
    "scratch": "ephemeral; removable after a few days",
}
RECENT_S = 2 * 3600
SCRATCH_DAYS = 3.0
IDLE_DAYS = 30.0
INDEX_MD = "INDEX.md"
INDEX_TSV = "INDEX.tsv"
TSV_COLUMNS = ("time", "event", "archive", "source", "files", "bytes", "packed_bytes", "sha256")
# FS_IOC_GETFLAGS (_IOR('f', 1, long)) and FS_IMMUTABLE_FL, as lsattr reads them.
_GETFLAGS = 0x80086601
_IMMUTABLE = 0x10
_CHUNK = 1 << 20


class Refused(RuntimeError):
    """A target failed a safety check; nothing was changed."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def day(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts)) if ts else "-"


def age(ts: float | None) -> str:
    if not ts:
        return "-"
    s = max(0.0, time.time() - ts)
    return f"{s / 86400:.0f}d" if s >= 86400 else f"{s / 3600:.0f}h" if s >= 3600 else f"{s / 60:.0f}m"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ---- walking ----------------------------------------------------------------------------------


def _walk(path: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Every entry under ``path`` (itself first) with its ``lstat``; symlinks are entries, never descended."""
    try:
        yield path, path.lstat()
    except OSError:
        return
    if path.is_symlink() or not path.is_dir():
        return
    for dirpath, dirnames, names in os.walk(path):
        for name in sorted(dirnames) + sorted(names):
            item = Path(dirpath) / name
            with contextlib.suppress(OSError):
                yield item, item.lstat()
        dirnames.sort()


@dataclass
class Scan:
    bytes: int = 0
    files: int = 0
    newest: float = 0.0


def scan(path: Path, seen: set[tuple[int, int]] | None = None) -> Scan:
    """Disk bytes (each inode once, across calls sharing ``seen``), files and newest mtime under ``path``."""
    seen = set() if seen is None else seen
    found = Scan()
    for _, info in _walk(path):
        found.newest = max(found.newest, info.st_mtime)
        ident = (info.st_dev, info.st_ino)
        if ident in seen:
            continue
        seen.add(ident)
        found.bytes += info.st_blocks * 512
        found.files += stat.S_ISREG(info.st_mode)
    return found


# ---- safety -----------------------------------------------------------------------------------


def contained(path: Path) -> Path:
    """``path`` (absolute) if it lies in ``out/`` and no component below the out root is a symlink."""
    root = paths.out_dir().absolute()
    path = Path(os.path.abspath(path))
    try:
        rel = path.relative_to(root)
    except ValueError:
        raise Refused(f"{path} is not inside {root}") from None
    probe = root
    for part in rel.parts:
        probe = probe / part
        if probe.is_symlink():
            raise Refused(f"{probe} is a symlink: merlin out never follows links")
    return path


def open_files() -> list[tuple[int, str]]:
    """``(pid, path)`` for every file and working directory a visible live process holds (``/proc``)."""
    held = []
    for proc in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            held.append((int(proc.name), os.readlink(proc / "cwd")))
        with contextlib.suppress(OSError):
            for fd in os.scandir(proc / "fd"):
                with contextlib.suppress(OSError):
                    held.append((int(proc.name), os.readlink(fd.path)))
    return held


def holders(path: Path, held: Iterable[tuple[int, str]]) -> list[str]:
    """Which of ``held`` lie under ``path``: ``"pid N: file"``."""
    base = str(Path(path).resolve())
    return [f"pid {pid}: {target}" for pid, target in held
            if target == base or target.startswith(base + os.sep)]  # fmt: skip


def immutable(path: Path) -> list[Path]:
    """Files and directories under ``path`` with the immutable attribute (``chattr +i``)."""
    found = []
    for item, info in _walk(path):
        if os.path.islink(item):
            continue
        try:
            fd = os.open(item, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            flags = array.array("l", [0])
            fcntl.ioctl(fd, _GETFLAGS, flags, True)
            if flags[0] & _IMMUTABLE:
                found.append(item)
        except OSError:  # a filesystem without attributes
            pass
        finally:
            os.close(fd)
    return found


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def running_runs(path: Path) -> list[str]:
    """Runs under ``path`` whose ``run.json`` says ``running`` with a live pid on this host."""
    host, found = socket.gethostname(), []
    for record in [path / RUN, *path.glob(f"runs/*/{RUN}"), *path.glob(f"*/{RUN}")]:
        data = _read(record)
        if data.get("status") == "running" and data.get("host") == host and _alive(int(data.get("pid") or 0)):
            found.append(f"{record.parent.name} is running (pid {data['pid']})")
    return found


def problems(path: Path, *, force: bool = False, held: Iterable[tuple[int, str]] | None = None,
             newest: float | None = None) -> list[str]:  # fmt: skip
    """Why ``path`` must not be packed or removed (empty: it may). ``force`` waives only the 2-hour rule."""
    try:
        path = contained(path)
    except Refused as exc:
        return [str(exc)]
    found = []
    found += holders(path, open_files() if held is None else held)[:5]
    found += running_runs(path) if path.is_dir() else []
    found += [f"{p} is immutable (lsattr i)" for p in immutable(path)[:5]]
    newest = scan(path).newest if newest is None else newest
    if not force and time.time() - newest < RECENT_S:
        found.append(f"modified {age(newest)} ago (less than {RECENT_S // 3600} h; --force to override)")
    return found


# ---- describing -------------------------------------------------------------------------------


@dataclass
class ExperimentInfo:
    design: str
    name: str
    path: Path
    runs: int = 0
    archived_runs: int = 0
    bytes: int = 0
    last_used: float = 0.0
    status: str = "-"
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "path": str(self.path)}


def _status(exp: Path) -> str:
    if (exp / STUB).exists():
        return "archived"
    runs = sorted(p for p in (exp / "runs").iterdir() if p.is_dir()) if (exp / "runs").is_dir() else []
    for run in reversed(runs):
        if (run / STUB).exists():
            continue
        data = _read(run / RUN)
        status = data.get("status") or "unrecorded"
        if status == "running" and data.get("host") == socket.gethostname() and not _alive(int(data.get("pid") or 0)):
            return "died"
        return status
    return "archived" if runs else "-"


def experiments(*, sizes: bool = True) -> list[ExperimentInfo]:
    """Every experiment under ``out/experiments``, sorted by design and name."""
    root = paths.experiments_dir()
    found = []
    for design in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()) if root.is_dir() else []:
        for exp in sorted(p for p in design.iterdir() if p.is_dir() and not p.is_symlink()):
            runs = [p for p in (exp / "runs").iterdir() if p.is_dir()] if (exp / "runs").is_dir() else []
            source = _read(exp / MANIFEST).get("source") or _read(exp / STUB).get("archive")
            info = ExperimentInfo(design.name, exp.name, exp, runs=len(runs), status=_status(exp), source=source,
                                  archived_runs=sum((r / STUB).exists() for r in runs))  # fmt: skip
            if sizes:
                found_scan = scan(exp)
                info.bytes, info.last_used = found_scan.bytes, found_scan.newest
            else:
                info.last_used = max((p.lstat().st_mtime for p in [exp, *runs]), default=0.0)
            found.append(info)
    return found


def candidates(idle_days: float = IDLE_DAYS) -> list[ExperimentInfo]:
    """Experiments not used for ``idle_days`` and not archived, largest first: what to archive next."""
    cutoff = time.time() - idle_days * 86400
    idle = [e for e in experiments() if e.status != "archived" and e.last_used < cutoff]
    return sorted(idle, key=lambda e: -e.bytes)


def du() -> dict[str, dict[str, Any]]:
    """``{area: {"bytes", "files", "newest", "known"}}`` for every top-level entry of ``out/``.

    A hard-linked file counts once, in the first area that holds it (``cached`` first). Entries that
    are not part of the layout (``known`` false) are legacy folders still to be moved.
    """
    root = paths.out_dir()
    seen: set[tuple[int, int]] = set()
    present = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    order = [a for a in AREAS if a in present] + [n for n in present if n not in AREAS]
    sizes = {}
    for name in order:
        found = scan(root / name, seen)
        sizes[name] = {"bytes": found.bytes, "files": found.files, "newest": found.newest, "known": name in AREAS}
    return sizes


def _tool_rows() -> list[tuple[str, Path]]:
    root = paths.tools_dir()
    if not root.is_dir():
        return []
    return [(f"{tool.name}/{design.name}", design) for tool in sorted(root.iterdir()) if tool.is_dir()
            for design in sorted(tool.iterdir()) if design.is_dir()]  # fmt: skip


def _model_rows() -> list[tuple[str, Path]]:
    root = paths.models_dir()
    if not root.is_dir():
        return []
    return [(f"{w.name}/{f.name}", f) for w in sorted(root.iterdir()) if w.is_dir()
            for f in sorted(w.iterdir()) if f.is_dir()]  # fmt: skip


def archive_rows() -> list[dict[str, str]]:
    """``archive/INDEX.tsv`` as dicts, oldest first."""
    index = paths.archive_dir() / INDEX_TSV
    if not index.is_file():
        return []
    rows = []
    for line in index.read_text().splitlines()[1:]:
        cells = line.split("\t")
        if len(cells) == len(TSV_COLUMNS):
            rows.append(dict(zip(TSV_COLUMNS, cells)))
    return rows


def _table(header: tuple[str, ...], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_index() -> Path:
    """Write ``out/INDEX.md``: the areas with sizes, experiments, models, tools and archives."""
    root = paths.out_dir()
    root.mkdir(parents=True, exist_ok=True)
    areas = du()
    area_rows = [(f"`{n}/`", disk.human(a["bytes"]), a["files"], day(a["newest"]),
                  ABOUT.get(n, "not part of the layout (legacy; move it)")) for n, a in areas.items()]  # fmt: skip
    total = disk.human(sum(a["bytes"] for a in areas.values()))
    parts = [(f"# out/\n\nWritten by `merlin out index` at {_now()}. The layout is described in "
              "docs/out-layout.md. Sizes count a hard-linked file once, in the first area listed.\n"),
             "## Areas\n", _table(("area", "size", "files", "last modified", "what"), area_rows),
             f"\nTotal: {total}.\n"]  # fmt: skip
    exps = [(f"`{e.design}/{e.name}`", e.runs, disk.human(e.bytes), day(e.last_used), e.status, e.source or "-")
            for e in experiments()]  # fmt: skip
    parts += ["## Experiments\n",
              _table(("experiment", "runs", "size", "last used", "status", "source"), exps) if exps else "none", ""]
    for title, rows in (("Models", _model_rows()), ("Tools", _tool_rows())):
        scanned = [(f"`{label}`", ", ".join(sorted(p.name for p in path.iterdir())) or "-", disk.human(s.bytes),
                    day(s.newest)) for label, path in rows for s in [scan(path)]]  # fmt: skip
        parts += [f"## {title}\n", _table(("entry", "contents", "size", "last modified"), scanned) if scanned
                  else "none", ""]  # fmt: skip
    archived = [(f"`{r['archive']}`", r["source"], r["files"], disk.human(int(r["bytes"])),
                 disk.human(int(r["packed_bytes"])), r["time"]) for r in archive_rows()
                if r["event"] == "archived" and (paths.archive_dir() / r["archive"]).exists()]  # fmt: skip
    parts += ["## Archive\n", _table(("archive", "source", "files", "size", "packed", "archived"), archived)
              if archived else "none", ""]  # fmt: skip
    target = root / INDEX_MD
    target.write_text("\n".join(parts) + "\n")
    return target


# ---- archive and restore ----------------------------------------------------------------------


def resolve(spec: str | Path) -> tuple[str, str, str | None]:
    """``design/name``, ``design/name/<run>``, ``design/name/runs/<run>`` or a path to either -> parts."""
    text = str(spec)
    candidate = Path(text)
    if candidate.is_absolute() or text.startswith(".") or (candidate.exists() and "experiments" in candidate.parts):
        try:
            parts = contained(candidate).relative_to(paths.experiments_dir().absolute()).parts
        except ValueError:
            raise Refused(f"{spec} is not inside {paths.experiments_dir()}") from None
    else:
        parts = tuple(p for p in text.strip("/").split("/") if p)
    if len(parts) == 4 and parts[2] == "runs":
        parts = (parts[0], parts[1], parts[3])
    if len(parts) not in (2, 3) or any(p in (".", "..") for p in parts):
        raise Refused(f"{spec}: name an experiment as <design>/<name> or a run as <design>/<name>/<run id>")
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


def _target(design: str, name: str, run: str | None) -> Path:
    exp = paths.experiment_dir(design, name)
    return exp / "runs" / run if run else exp


def archive_name(design: str, name: str, run: str | None = None) -> str:
    """``<design>__<name>[__<run>].tar.zst`` (``.tar.gz`` when this Python has no zstd)."""
    stem = "__".join(p for p in (design, name, run) if p)
    return f"{stem}.tar{disk.suffix()}"


class _Hashing:
    """A read-only file wrapper that hashes what is read through it."""

    def __init__(self, f):
        self.f, self.digest = f, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(n)
        self.digest.update(data)
        return data


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _pack(source: Path, arcroot: str, target: Path) -> dict[str, str | None]:
    """Write ``source`` as ``arcroot/...`` into ``target``; returns member -> sha256 (None for non-files)."""
    expected: dict[str, str | None] = {}
    with disk.open_compressed(target, "wb") as raw, tarfile.open(fileobj=raw, mode="w|") as tar:
        for item, _ in _walk(source):
            rel = item.relative_to(source)
            arcname = arcroot if rel == Path(".") else f"{arcroot}/{rel.as_posix()}"
            info = tar.gettarinfo(str(item), arcname=arcname)
            if info.isreg():
                with item.open("rb") as f:
                    hashing = _Hashing(f)
                    tar.addfile(info, hashing)
                expected[arcname] = hashing.digest.hexdigest()
            else:
                tar.addfile(info)
                expected[arcname] = None
    return expected


def _members(archive: Path) -> dict[str, str | None]:
    """member -> sha256 of its bytes (None for directories, links and other non-files), read back."""
    found: dict[str, str | None] = {}
    with disk.open_compressed(archive, "rb") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for member in tar:
            if member.isreg():
                digest = hashlib.sha256()
                stream = tar.extractfile(member)
                while chunk := stream.read(_CHUNK):
                    digest.update(chunk)
                found[member.name] = digest.hexdigest()
            else:
                found[member.name] = None
    return found


def _append_index(row: dict[str, Any]) -> None:
    index = paths.archive_dir() / INDEX_TSV
    index.parent.mkdir(parents=True, exist_ok=True)
    new = not index.exists()
    with index.open("a") as f:
        if new:
            f.write("\t".join(TSV_COLUMNS) + "\n")
        f.write("\t".join(str(row.get(c, "")).replace("\t", " ") for c in TSV_COLUMNS) + "\n")


def _remove(path: Path) -> None:
    from merlin.common import cache

    cache.remove(path)


@dataclass
class Packed:
    target: str
    archive: str = ""
    bytes: int = 0
    packed_bytes: int = 0
    files: int = 0
    done: bool = False
    skipped: str | None = None
    problems: list[str] = field(default_factory=list)


def archive_one(design: str, name: str, run: str | None = None, *, dry_run: bool = False, force: bool = False,
                held: list[tuple[int, str]] | None = None) -> Packed:  # fmt: skip
    """Pack one experiment (``run`` None) or one run into ``archive/``, verify it, then replace it by a stub."""
    source = _target(design, name, run).absolute()
    rel = f"{design}/{name}" + (f"/{run}" if run else "")
    result = Packed(rel)
    try:
        contained(source)
    except Refused as exc:
        result.problems.append(str(exc))
        return result
    if not source.is_dir():
        result.problems.append(f"{source} is not an experiment or run directory")
        return result
    if (source / STUB).exists():
        result.skipped = "already archived"
        return result
    found = scan(source)
    result.bytes, result.files = found.bytes, found.files
    result.problems = problems(source, force=force, held=held, newest=found.newest)
    archive_dir = paths.archive_dir()
    result.archive = archive_name(design, name, run)
    final = archive_dir / result.archive
    if final.exists():
        result.problems.append(f"{final} already exists (restore it first, or remove it)")
    if result.problems or dry_run:
        return result
    archive_dir.mkdir(parents=True, exist_ok=True)
    partial = archive_dir / f".{final.stem}.part-{os.getpid()}{final.suffix}"
    arcroot = source.relative_to(paths.out_dir().absolute()).as_posix()
    try:
        expected = _pack(source, arcroot, partial)
        got = _members(partial)
        if got != expected:
            missing = sorted(set(expected) ^ set(got)) or sorted(k for k in expected if expected[k] != got.get(k))
            raise Refused(f"verification failed for {partial}: {missing[:3]}")
        sha = _digest(partial)
        partial.replace(final)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    result.packed_bytes = final.stat().st_size
    now = _now()
    _append_index({"time": now, "event": "archived", "archive": result.archive, "source": arcroot,
                   "files": len(expected), "bytes": result.bytes, "packed_bytes": result.packed_bytes,
                   "sha256": sha})  # fmt: skip
    _remove(source)
    source.mkdir(parents=True)
    stub = {"schema": "merlin.archived", "archive": str(final.relative_to(paths.out_dir().absolute())),
            "sha256": sha, "source": arcroot, "files": len(expected), "bytes": result.bytes,
            "packed_bytes": result.packed_bytes, "archived": now,
            "restore": f"merlin out restore {final.name}"}  # fmt: skip
    (source / STUB).write_text(json.dumps(stub, indent=1) + "\n")
    result.done = True
    return result


def archive(spec: str | Path, *, older_than_days: float | None = None, dry_run: bool = False,
            force: bool = False, held: list[tuple[int, str]] | None = None) -> list[Packed]:  # fmt: skip
    """Archive ``spec`` (see :func:`resolve`). With ``older_than_days`` an experiment is archived run by run,
    each run unused for that long; without, as one archive."""
    design, name, run = resolve(spec)
    held = open_files() if held is None else held
    if older_than_days is None:
        return [archive_one(design, name, run, dry_run=dry_run, force=force, held=held)]
    cutoff = time.time() - older_than_days * 86400
    runs = [run] if run else sorted(p.name for p in (_target(design, name, None) / "runs").glob("*") if p.is_dir())
    results = []
    for one in runs:
        target = _target(design, name, one)
        if (target / STUB).exists():
            continue
        if scan(target).newest >= cutoff:
            results.append(Packed(f"{design}/{name}/{one}", skipped=f"used within {older_than_days:g} days"))
            continue
        results.append(archive_one(design, name, one, dry_run=dry_run, force=force, held=held))
    return results


def _find_archive(name: str) -> Path:
    root = paths.archive_dir()
    text = str(name)
    if "/" in text and not text.endswith((".tar.zst", ".tar.gz")):
        design, exp, run = resolve(text)
        text = "__".join(p for p in (design, exp, run) if p)
    for candidate in (text, f"{text}.tar.zst", f"{text}.tar.gz"):
        if "/" not in candidate and (root / candidate).is_file():
            return root / candidate
    raise Refused(f"no archive {name!r} in {root} (see archive/{INDEX_TSV})")


def _safe_members(tar: tarfile.TarFile, arcroot: str) -> Iterator[tarfile.TarInfo]:
    for member in tar:
        parts = Path(member.name).parts
        if (member.name.startswith("/") or ".." in parts or not (member.name == arcroot
                or member.name.startswith(arcroot + "/"))):  # fmt: skip
            raise Refused(f"archive member {member.name!r} is outside {arcroot}")
        if member.islnk() and not member.linkname.startswith(arcroot + "/"):
            raise Refused(f"archive member {member.name!r} hard-links outside {arcroot}")
        if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
            raise Refused(f"archive member {member.name!r} is not a file, directory or link")
        yield member


def restore(name: str, *, keep: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Unpack an archive back where it came from, after checking its sha256 against ``INDEX.tsv``.

    The place it came from must hold only the ``ARCHIVED.json`` stub (or nothing). The archive is
    removed afterwards unless ``keep``.
    """
    archive_path = _find_archive(name)
    rows = [r for r in archive_rows() if r["archive"] == archive_path.name and r["event"] == "archived"]
    row = rows[-1] if rows else {}
    arcroot = row.get("source")
    if not arcroot:
        with disk.open_compressed(archive_path, "rb") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
            arcroot = next(iter(tar)).name
    target = contained(paths.out_dir().absolute() / arcroot)
    leftovers = sorted(p.name for p in target.iterdir() if p.name != STUB) if target.is_dir() else []
    if leftovers:
        raise Refused(f"{target} holds data again ({', '.join(leftovers[:3])}); move it away before restoring")
    sha = _digest(archive_path)
    if row.get("sha256") and row["sha256"] != sha:
        raise Refused(f"{archive_path} does not match its sha256 in {INDEX_TSV}")
    result = {"archive": str(archive_path), "target": str(target), "sha256": sha, "restored": False}
    if dry_run:
        return result
    staging = paths.archive_dir() / f".restore-{os.getpid()}"
    _remove(staging)
    staging.mkdir(parents=True)
    try:
        # Our own archive, checked against INDEX.tsv; the "tar" filter still refuses anything that would land
        # outside the staging directory, and keeps symlinks as they were packed (never followed).
        with disk.open_compressed(archive_path, "rb") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
            options = {"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}
            tar.extractall(staging, members=_safe_members(tar, arcroot), **options)
        (target / STUB).unlink(missing_ok=True)
        if target.is_dir():
            target.rmdir()
        target.parent.mkdir(parents=True, exist_ok=True)
        (staging / arcroot).rename(target)
    finally:
        _remove(staging)
    _append_index({"time": _now(), "event": "restored", "archive": archive_path.name, "source": arcroot,
                   "files": row.get("files", ""), "bytes": row.get("bytes", ""),
                   "packed_bytes": archive_path.stat().st_size, "sha256": sha})  # fmt: skip
    if not keep:
        archive_path.unlink()
    result["restored"] = True
    return result


# ---- gc ---------------------------------------------------------------------------------------


@dataclass
class Collected:
    removed: list[dict[str, Any]] = field(default_factory=list)
    refused: list[dict[str, Any]] = field(default_factory=list)
    empty_dirs: list[str] = field(default_factory=list)
    candidates: list[ExperimentInfo] = field(default_factory=list)
    bytes_freed: int = 0


def gc(*, days: float = SCRATCH_DAYS, idle_days: float = IDLE_DAYS, dry_run: bool = False,
       force: bool = False) -> Collected:  # fmt: skip
    """Remove ``scratch/`` entries unmodified for ``days`` and empty directories (never under ``cached/``);
    report experiments unused for ``idle_days`` as archive candidates. Removes no experiment."""
    plan = Collected()
    cutoff = time.time() - days * 86400
    scratch = paths.scratch_dir()
    held = open_files()
    for entry in sorted(scratch.iterdir()) if scratch.is_dir() and not scratch.is_symlink() else []:
        found = scan(entry)
        if found.newest >= cutoff:
            continue
        row = {"path": str(entry), "bytes": found.bytes, "idle_days": round((time.time() - found.newest) / 86400, 1)}
        why = problems(entry, force=force, held=held, newest=found.newest)
        if why:
            plan.refused.append(row | {"why": why})
            continue
        plan.removed.append(row)
        plan.bytes_freed += found.bytes
        if not dry_run:
            if entry.is_symlink():
                entry.unlink()
            else:
                _remove(entry)
    root = paths.out_dir().absolute()
    keep = {root, *(root / a for a in AREAS)}
    recent = time.time() - RECENT_S
    for area in (a for a in AREAS if a != "cached"):
        base = root / area
        if not base.is_dir() or base.is_symlink():
            continue
        # Each directory's mtime before this pass: removing an empty child must not make its parent "recent".
        mtimes = {Path(d): Path(d).lstat().st_mtime for d, _, _ in os.walk(base)}
        for dirpath, _, names in os.walk(base, topdown=False):
            here = Path(dirpath)
            if here in keep or names:
                continue
            try:
                if any(os.scandir(here)) or (not force and mtimes.get(here, time.time()) > recent):
                    continue
                if dry_run:
                    plan.empty_dirs.append(str(here))
                    continue
                here.rmdir()
                plan.empty_dirs.append(str(here))
            except OSError:
                continue
    plan.candidates = candidates(idle_days)
    return plan


__all__ = ["AREAS", "IDLE_DAYS", "RECENT_S", "SCRATCH_DAYS", "Collected", "ExperimentInfo", "Packed",
           "Refused", "age", "archive", "archive_name", "archive_one", "archive_rows", "candidates",
           "contained", "day", "du", "experiments", "gc", "holders", "immutable", "open_files", "problems",
           "resolve", "restore", "running_runs", "scan", "write_index"]  # fmt: skip
