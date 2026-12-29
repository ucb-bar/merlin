"""Disk use of runs: compress what a finished run only keeps as evidence, and refuse to start on a full disk.

``compress`` turns a file into ``<name>.zst`` (zstd, when Python has it: ``compression.zstd`` from
3.14 or the ``zstandard`` package) or else ``<name>.gz``; :func:`open_text` reads any of the three
forms, so a reader never needs to know which one it got. Compressing onto an existing compressed
file appends a new frame (gzip members and zstd frames concatenate), so a resumed run that writes
the same log again loses nothing.

:func:`finish_run` compresses a finished run's transcripts and logs (``*.jsonl``, ``*.log`` of at
least 64 KiB). Review tools can still read them through :func:`open_text`.

:func:`guard` runs before an experiment starts: below ``$MERLIN_MIN_FREE`` free bytes on the
filesystem that will hold its output (default 200G) it raises :class:`DiskFull`, and when the shared
cache holds more than ``$MERLIN_CACHE_BUDGET`` (default 500G) it removes least recently used cache
entries until it fits (``merlin cache gc --max-size``; pinned and leased entries stay). When free space
is low (below twice ``$MERLIN_MIN_FREE``, or below it) it also logs the experiments under ``out/`` that
have not been used for ``$MERLIN_IDLE_DAYS`` (default 30) days, largest first, as archive candidates
(``merlin out archive``). It only reports them; nothing is archived automatically.
"""

from __future__ import annotations

import gzip
import logging
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from merlin.common.paths import env as config_env

log = logging.getLogger(__name__)

MIN_FREE_ENV = "MERLIN_MIN_FREE"
BUDGET_ENV = "MERLIN_CACHE_BUDGET"
DEFAULT_MIN_FREE = "200G"
DEFAULT_BUDGET = "500G"
IDLE_DAYS_ENV = "MERLIN_IDLE_DAYS"
#: Free space below this many times ``$MERLIN_MIN_FREE`` is "low": the guard reports archive candidates.
LOW_FACTOR = 2
#: What a finished run compresses: evidence files nothing reads back, at least this large.
EVIDENCE_SUFFIXES = (".jsonl", ".log")
EVIDENCE_MIN = 64 << 10
_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
_CHUNK = 1 << 20


class DiskFull(RuntimeError):
    """The output filesystem has less free space than ``$MERLIN_MIN_FREE``."""


def size(text: str) -> int:
    """Bytes in ``200G``, ``512M``, ``1.5T`` or a plain number."""
    value = str(text).strip().lower()
    number = value.rstrip("kmgtib").rstrip()
    unit = value[len(number):].strip()
    scale = unit.removesuffix("b").removesuffix("i")
    whole, dot, fraction = number.partition(".")
    if scale not in _UNITS or not whole.isdecimal() or (dot and not fraction.isdecimal()):
        raise ValueError(f"{text!r} is not a size (e.g. 200G, 512M)")
    denominator = 10 ** len(fraction)
    return int(whole + fraction) * _UNITS[scale] // denominator


def human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if abs(n) < 1024 or unit == "T":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}T"


# ---- compression ------------------------------------------------------------------------------


def _zstd():
    """A module with zstd ``open``, or None."""
    try:
        from compression import zstd  # Python 3.14

        return zstd
    except ImportError:
        pass
    try:
        import zstandard

        return zstandard
    except ImportError:
        return None


def suffix() -> str:
    """The suffix :func:`compress` writes on this interpreter: ``.zst`` when zstd is available, else ``.gz``."""
    return ".zst" if _zstd() is not None else ".gz"


def _encoding(path: Path) -> str:
    # Older writers left the codec suffix off the staging path and wrote gzip under .zst.
    if path.suffix == ".zst" and path.is_file():
        with path.open("rb") as stream:
            if stream.read(2) == b"\x1f\x8b":
                return ".gz"
    return path.suffix


def _open_compressed(path: Path, mode: str, **options) -> IO:
    encoding = _encoding(path) if mode.startswith("r") else path.suffix
    if encoding == ".zst":
        zstd = _zstd()
        if zstd is None:
            raise RuntimeError(f"{path} is zstd-compressed and this Python has no zstd (install zstandard)")
        return zstd.open(path, mode, **options)
    return gzip.open(path, mode, **options)


def open_compressed(path: Path, mode: str) -> IO:
    """Open ``path`` through zstd (``.zst``) or gzip (anything else), e.g. as a tar stream (``merlin out archive``)."""
    return _open_compressed(Path(path), mode)


def compress(path: Path) -> tuple[Path, int, int]:
    """Replace ``path`` by its compressed form; returns (new path, bytes before, bytes after).

    Appends to an existing compressed file of the same name. The original is removed only once the
    compressed bytes are complete on disk.
    """
    target = path.with_name(path.name + suffix())
    before = path.stat().st_size
    partial = target.with_name(f".{target.stem}.part-{os.getpid()}{_encoding(target)}")
    with path.open("rb") as src, _open_compressed(partial, "wb") as dst:
        shutil.copyfileobj(src, dst, _CHUNK)
    if target.exists():
        with target.open("ab") as out, partial.open("rb") as frame:
            shutil.copyfileobj(frame, out, _CHUNK)
        partial.unlink()
    else:
        partial.replace(target)
    path.unlink()
    return target, before, target.stat().st_size


def resolve(path: Path) -> Path:
    """``path`` if it exists, else its compressed form (``.zst`` or ``.gz``) if that exists, else ``path``."""
    if path.exists():
        return path
    for extra in (".zst", ".gz"):
        candidate = path.with_name(path.name + extra)
        if candidate.exists():
            return candidate
    return path


def open_text(path: Path, *, errors: str | None = None) -> IO[str]:
    """Open a text file for reading whether it was compressed or not (see :func:`resolve`)."""
    found = resolve(Path(path))
    if found.suffix in (".zst", ".gz"):
        return _open_compressed(found, "rt", encoding="utf-8", errors=errors)
    return found.open(encoding="utf-8", errors=errors)


def read_text(path: Path) -> str:
    with open_text(path) as f:
        return f.read()


@dataclass
class Compressed:
    files: int = 0
    before: int = 0
    after: int = 0

    @property
    def saved(self) -> int:
        return self.before - self.after


def _evidence(directory: Path, suffixes: Iterable[str], minimum: int) -> list[Path]:
    found = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file() or path.suffix not in tuple(suffixes):
            continue
        info = path.stat()
        if info.st_nlink > 1 or info.st_size < minimum:  # a linked file is a shared cache object
            continue
        found.append(path)
    return found


def finish_run(directory: Path, *, suffixes: Iterable[str] = EVIDENCE_SUFFIXES,
               minimum: int = EVIDENCE_MIN) -> Compressed:  # fmt: skip
    """Compress a finished run's transcripts and logs (``*.jsonl`` and ``*.log`` of ``minimum`` bytes or more)."""
    result = Compressed()
    if not Path(directory).is_dir():
        return result
    for path in _evidence(Path(directory), suffixes, minimum):
        try:
            _, before, after = compress(path)
        except OSError as exc:  # a file still held open elsewhere, or a read-only tree: leave it
            log.warning("could not compress %s: %s", path, exc)
            continue
        result.files += 1
        result.before += before
        result.after += after
    if result.files:
        log.info("compressed %d logs in %s: %s -> %s", result.files, directory, human(result.before),
                 human(result.after))  # fmt: skip
    return result


# ---- the launch guard -------------------------------------------------------------------------


def free_bytes(path: Path) -> int:
    """Free bytes for an unprivileged writer on the filesystem holding ``path`` (or its nearest parent)."""
    probe = Path(path).expanduser().resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    info = os.statvfs(probe)
    return info.f_bavail * info.f_frsize


def min_free() -> int:
    return size(config_env(MIN_FREE_ENV) or DEFAULT_MIN_FREE)


def budget() -> int:
    return size(config_env(BUDGET_ENV) or DEFAULT_BUDGET)


#: The floor for one grading run, which writes kilobytes to megabytes: ``$MERLIN_MIN_FREE`` capped here,
#: so a grader on a small temporary disk still runs.
GRADE_FLOOR = "10G"


def check_free(path: Path, *, what: str = "this run", cap: int | None = None) -> int:
    """Raise DiskFull when ``path``'s filesystem has less than ``$MERLIN_MIN_FREE`` (at most ``cap``) free.

    Returns the free bytes.
    """
    free, needed = free_bytes(path), min_free()
    if cap is not None:
        needed = min(needed, cap)
    if free < needed:
        raise DiskFull(
            f"refusing to start {what}: {human(free)} free on the filesystem holding {path}, below "
            f"${MIN_FREE_ENV}={human(needed)}. Free space first (merlin cache du / merlin cache gc "
            f"--max-size ...), or lower ${MIN_FREE_ENV} (environment or .env; 0 disables the check)"
        )
    return free


def keep_cache_in_budget() -> int:
    """Remove least recently used cache entries while the cache exceeds ``$MERLIN_CACHE_BUDGET``; bytes freed."""
    from merlin.common import cache

    limit = budget()
    if limit <= 0 or not cache.root().is_dir():
        return 0
    used = sum(cache.du().values())
    if used <= limit:
        return 0
    plan = cache.gc(max_bytes=limit)
    log.info("cache %s over its %s budget: removed %d entries, freed %s", human(used), human(limit),
             len(plan.removed), human(plan.bytes_freed))  # fmt: skip
    return plan.bytes_freed


def report_archive_candidates(*, limit: int = 10) -> list:
    """Log the idle experiments under ``out/`` (``merlin out``), largest first; returns them. Never archives."""
    from merlin.common import out as out_area

    try:
        idle = out_area.candidates(float(config_env(IDLE_DAYS_ENV) or out_area.IDLE_DAYS))
    except (OSError, ValueError) as exc:
        log.warning("could not list archive candidates: %s", exc)
        return []
    for row in idle[:limit]:
        log.warning("archive candidate: %s/%s, %s, last used %s (merlin out archive %s/%s)", row.design, row.name,
                    human(row.bytes), out_area.day(row.last_used), row.design, row.name)  # fmt: skip
    if idle:
        log.warning("%d experiments idle; `merlin out ls` lists them, `merlin out archive` packs one", len(idle))
    return idle


def guard(path: Path, *, what: str = "this run", suggest_archives: bool = True) -> int:
    """Before an experiment starts: keep the cache in budget, then refuse a full disk. Returns the free bytes.

    Agents disable optional archive scans. A hard refusal still reports candidates.
    """
    try:
        keep_cache_in_budget()
    except OSError as exc:  # a cache that cannot be cleaned is not a reason to refuse the run
        log.warning("cache budget check failed: %s", exc)
    try:
        free = check_free(path, what=what)
    except DiskFull:
        report_archive_candidates()
        raise
    if suggest_archives and free < LOW_FACTOR * min_free():
        report_archive_candidates()
    return free


__all__ = ["BUDGET_ENV", "GRADE_FLOOR", "IDLE_DAYS_ENV", "LOW_FACTOR", "MIN_FREE_ENV", "Compressed",
           "DiskFull", "budget", "check_free", "compress", "finish_run", "free_bytes", "guard", "human",
           "keep_cache_in_budget", "min_free", "open_compressed", "open_text", "read_text",
           "report_archive_candidates", "resolve", "size", "suffix"]  # fmt: skip
