"""Merlin's one store for large, reusable files: ``merlin cache``.

Every experiment used to bring its own copy of what it needed, and to recompute it: a virtual
environment with its own torch, a weights blob per stage and per run, a snapshot of the whole
workspace per round, a chipyard per target, the same programs compiled and simulated again every
round. This module is the single place those results live, once, keyed by the inputs that produce
them, so the next experiment looks them up instead of regenerating them.

``$MERLIN_CACHE`` (environment, else the repository's ``.env``; default ``<out root>/cached``, the
out root being ``$MERLIN_OUT_ROOT``) is the root. It must be on the same filesystem as the runs
(``$MERLIN_OUT_ROOT``, ``$TMPDIR``): files reach a run as hard links, which cost no space, and a
hard link cannot cross filesystems (``merlin cache where`` says when it would fall back to copying).
Areas:

``objects/``    content-addressed file blobs (``objects/<aa>/<sha256>``, read-only). Every large
                file in every other area, snapshot and deduplicated directory is a hard link to one.
``weights/``    weight files and blobs, ``bundles/`` model2MLIR bundles, ``tests/`` generated test
                corpora, ``builds/`` simulator and toolchain builds, ``checkouts/`` one checkout per
                repository and commit when no local one exists, ``runs/`` the outcome of one program
                on one engine build for one compiler tree. These hold *entries*: a directory
                named by a key (:func:`key`: a label and the digest of the inputs that produced it),
                published atomically and read-only once published (:func:`publish`, :func:`memo`).
``models/``     the model hubs' own caches (``HF_HOME``, ``TORCH_HOME``), ``uv/`` and ``pip/`` the
                package caches (with the cache on the venvs' filesystem, uv hard-links every wheel
                instead of copying it: a second torch venv costs megabytes, not gigabytes), and
                ``ccache/`` for Verilator's C++. Their tools manage them; :func:`env` points every
                process Merlin starts at them.
``sha256.json`` the digest memo (path, mtime, size -> sha256), ``pins.json`` paths ``gc`` keeps,
                ``leases/`` what running experiments hold.

:func:`gc` removes the least recently used entries (``--max-size``, ``--older-than``) except those
pinned (``merlin cache pin``, or named by a design's ``sims/`` declarations) or held by a live lease
(:func:`lease`), then every object nothing links to any more.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import itertools
import json
import os
import shutil
import stat
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.common.paths import env as config_env
from merlin.common.paths import out_dir
from merlin.common.text import portable_name

ROOT_ENV = "MERLIN_CACHE"
SHA256_ENV = "MERLIN_SHA256_CACHE"
ENTRY_AREAS = ("weights", "bundles", "tests", "builds", "checkouts", "runs")
TOOL_AREAS = ("models", "uv", "pip", "ccache")
AREAS = ("objects", *ENTRY_AREAS, *TOOL_AREAS)
ENTRY = "entry.json"
USED = ".used"
#: Files at least this large go through the object store (linked); smaller ones are copied, so a
#: snapshot's small sources stay ordinary writable files.
LINK_MIN = 1 << 20
_CHUNK = 1 << 20


def root(lookup: Callable[[str], str | None] = config_env) -> Path:
    """``$MERLIN_CACHE``, else ``<out root>/cached`` (``$MERLIN_OUT_ROOT``, environment or ``.env``).

    ``lookup`` resolves a setting (default: this process's environment, then this checkout's ``.env``);
    ``merlin setup`` passes another checkout's.
    """
    configured = lookup(ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    out = lookup("MERLIN_OUT_ROOT")
    return (Path(out).expanduser() if out else out_dir()) / "cached"


def area(name: str) -> Path:
    if name not in AREAS:
        raise ValueError(f"cache area {name!r} is not one of {', '.join(AREAS)}")
    path = root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def env(lookup: Callable[[str], str | None] = config_env) -> dict[str, str]:
    """Variables for a process Merlin starts, so its downloads and package installs land in the cache.

    A variable already set (environment or ``.env``, through ``lookup``) is kept: the cache never
    overrides a choice.
    """
    base = root(lookup)
    wanted = {
        ROOT_ENV: str(base),
        SHA256_ENV: str(base / "sha256.json"),
        "HF_HOME": str(base / "models" / "huggingface"),
        "TORCH_HOME": str(base / "models" / "torch"),
        "UV_CACHE_DIR": str(base / "uv"),
        "UV_LINK_MODE": "hardlink",
        "PIP_CACHE_DIR": str(base / "pip"),
        "CCACHE_DIR": str(base / "ccache"),
    }
    return {k: lookup(k) or v for k, v in wanted.items()}


def search_roots() -> list[Path]:
    """Where shared checkouts and builds live: places to look before cloning or building anything."""
    return [root() / "checkouts", root() / "builds"]


def tree_digest(directory: Path, *, ignore: Callable | None = None) -> str:
    """One digest of a directory's files (relative paths, contents, executable bits, symlink targets).

    ``ignore`` is a ``shutil.ignore_patterns`` callable. File digests come from the memo, so an
    unchanged tree costs a walk, not a read.
    """
    rows = []
    with batched():
        _walk_rows(directory, ignore, rows)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _walk_rows(directory: Path, ignore: Callable | None, rows: list) -> None:
    for dirpath, dirnames, names in os.walk(directory):
        skipped = set(ignore(dirpath, [*dirnames, *names])) if ignore else set()
        dirnames[:] = sorted(d for d in dirnames if d not in skipped)
        for name in sorted(n for n in names if n not in skipped):
            path = Path(dirpath) / name
            relative = str(path.relative_to(directory))
            if path.is_symlink():
                rows.append([relative, "->", os.readlink(path)])
            elif path.is_file():
                rows.append([relative, sha256(path), bool(path.stat().st_mode & 0o111)])


def key(label: str, inputs: Any) -> str:
    """``<label>-<20 hex>``: the entry name for what ``inputs`` (any JSON value) produce."""
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
    clean = portable_name(label).strip("-") or "entry"
    return f"{clean}-{hashlib.sha256(text.encode()).hexdigest()[:20]}"


# ---- digests ----------------------------------------------------------------------------------

_MEMO: dict[tuple[str, int, int], str] = {}
_DISK: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}  # memo file -> ((mtime, size) when read, rows)
_PENDING: dict[str, list] = {}
_FLUSH_EVERY = 256
_BATCH = [0]  # > 0 inside batched(): digests are written every _FLUSH_EVERY files instead of each


@contextlib.contextmanager
def batched() -> Iterator[None]:
    _BATCH[0] += 1
    try:
        yield
    finally:
        _BATCH[0] -= 1
        if not _BATCH[0]:
            _flush()


def _memo_file() -> Path:
    return Path(os.environ[SHA256_ENV]) if os.environ.get(SHA256_ENV) else root() / "sha256.json"


def _memo_read() -> dict[str, Any]:
    """The memo file's rows, read again only when the file changed."""
    target = _memo_file()
    try:
        info = target.stat()
        mtime = (info.st_mtime_ns, info.st_size)
    except OSError:
        return _DISK.setdefault(str(target), ((0, 0), {}))[1]
    held = _DISK.get(str(target))
    if held is None or held[0] != mtime:
        try:
            rows = json.loads(target.read_text())
        except (OSError, ValueError):
            rows = {}
        held = (mtime, {**rows, **_PENDING})
        _DISK[str(target)] = held
    return held[1]


def _flush() -> None:
    """Merge the pending digests into the memo file (one write for many files)."""
    if not _PENDING:
        return
    target = _memo_file()
    try:
        rows = json.loads(target.read_text())
    except (OSError, ValueError):
        rows = {}
    rows.update(_PENDING)
    _PENDING.clear()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}")
        partial.write_text(json.dumps(rows, indent=0, sort_keys=True))
        partial.replace(target)
        info = target.stat()
        _DISK[str(target)] = ((info.st_mtime_ns, info.st_size), rows)
    except OSError:
        pass  # a memo that cannot be written only costs time


atexit.register(_flush)


def sha256(path: Path) -> str:
    """The file's sha256, memoized by path, mtime and size (in this process and in ``sha256.json``)."""
    resolved = path.resolve()
    info = resolved.stat()
    memo_key = (str(resolved), info.st_mtime_ns, info.st_size)
    if memo_key in _MEMO:
        return _MEMO[memo_key]
    entry = _memo_read().get(memo_key[0])
    if isinstance(entry, list) and entry[:2] == [memo_key[1], memo_key[2]]:
        _MEMO[memo_key] = entry[2]
        return entry[2]
    digest = hashlib.sha256()
    with resolved.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    _MEMO[memo_key] = digest.hexdigest()
    row = [memo_key[1], memo_key[2], _MEMO[memo_key]]
    _PENDING[memo_key[0]] = row
    _memo_read()[memo_key[0]] = row
    if not _BATCH[0] or len(_PENDING) >= _FLUSH_EVERY or info.st_size >= 64 * _CHUNK:
        _flush()  # outside a batch, and for a large file, the digest is worth keeping at once
    return _MEMO[memo_key]


# ---- objects ----------------------------------------------------------------------------------


def object_path(digest: str) -> Path:
    return root() / "objects" / digest[:2] / digest


def _seal(path: Path) -> None:
    path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)


def store(path: Path, *, adopt: bool = False) -> Path:
    """The object holding ``path``'s bytes, added when new.

    ``adopt`` links the file itself into the store (no copy; the file becomes read-only and shares
    its inode with the object). Use it only for a file nothing will rewrite in place; otherwise the
    bytes are copied, hashing as they stream so a file changing meanwhile cannot be misfiled.
    """
    if adopt:
        target = object_path(sha256(path))
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(path, target)
            except FileExistsError:
                pass
            except OSError:  # another filesystem: the store gets a copy
                return store(path)
            _seal(target)
        return target
    memo = _memo_read().get(str(path.resolve()))
    info = path.stat()
    if isinstance(memo, list) and memo[:2] == [info.st_mtime_ns, info.st_size] and object_path(memo[2]).exists():
        return object_path(memo[2])
    staging = area("objects") / f".in-{os.getpid()}-{next(_counter)}"
    digest = hashlib.sha256()
    try:
        with path.open("rb") as src, staging.open("wb") as dst:
            while chunk := src.read(_CHUNK):
                digest.update(chunk)
                dst.write(chunk)
        target = object_path(digest.hexdigest())
        _publish_object(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target


_counter = itertools.count()


def _publish_object(staging: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    _seal(staging)
    try:
        os.link(staging, target)
    except FileExistsError:
        pass  # A concurrent publisher already supplied these bytes.


def link(source: Path, dest: Path) -> bool:
    """Hard-link ``source`` at ``dest`` (replacing it atomically); copy when a link is impossible. True if linked."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f".{dest.name}.link-{os.getpid()}-{next(_counter)}")
    try:
        try:
            os.link(source, partial)
            linked = True
        except OSError:  # another filesystem (EXDEV) or too many links (EMLINK)
            shutil.copy2(source, partial)
            linked = False
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return linked


def place(source: str | Path, dest: str | Path, *, threshold: int = LINK_MIN) -> Path:
    """Copy one file, through the object store when it is large (a ``shutil.copytree`` copy function)."""
    source, dest = Path(source), Path(dest)
    if source.is_symlink() or source.stat().st_size < threshold:
        shutil.copy2(source, dest, follow_symlinks=False)
    else:
        link(store(source), dest)
    return dest


def write_artifact(dest: Path, data: bytes, *, threshold: int = LINK_MIN) -> Path:
    """Publish completed generated bytes atomically, sharing large immutable payloads."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(data) < threshold:
        staging = dest.with_name(f".{dest.name}.write-{os.getpid()}-{next(_counter)}")
        try:
            staging.write_bytes(data)
            staging.replace(dest)
        finally:
            staging.unlink(missing_ok=True)
        return dest
    target = object_path(hashlib.sha256(data).hexdigest())
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.write-{os.getpid()}-{next(_counter)}")
        try:
            staging.write_bytes(data)
            _publish_object(staging, target)
        finally:
            staging.unlink(missing_ok=True)
    link(target, dest)
    return dest


def copy_tree(source: Path, dest: Path, *, ignore: Callable | None = None, threshold: int = LINK_MIN) -> Path:
    """``shutil.copytree`` (symlinks kept) where every large file is a hard link to one shared object.

    Two rounds whose workspaces share a 2 GB file store it once. Linked files are read-only: a
    process that rewrites one in place gets a permission error instead of changing every copy.
    """
    shutil.copytree(source, dest, ignore=ignore, symlinks=True,
                    copy_function=lambda s, d: place(s, d, threshold=threshold))  # fmt: skip
    return dest


@dataclass
class Dedupe:
    files: int = 0
    linked: int = 0
    bytes_saved: int = 0
    already: int = 0


def dedupe(directory: Path, *, threshold: int = LINK_MIN, dry_run: bool = False) -> Dedupe:
    """Replace every large file under ``directory`` with a hard link to its object (identical bytes stored once).

    The files become read-only. A dry run counts the bytes a real run would free.
    """
    result, seen = Dedupe(), set()
    with batched():
        _dedupe(directory, threshold, dry_run, result, seen)
    return result


def _dedupe(directory: Path, threshold: int, dry_run: bool, result: Dedupe, seen: set[str]) -> None:
    for path in _files(directory):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size < threshold:
            continue
        result.files += 1
        try:
            digest = sha256(path)
        except OSError:  # unreadable (permissions): left as it is
            continue
        target = object_path(digest)
        if target.exists() and os.path.samefile(target, path):
            result.already += 1
            continue
        duplicate = digest in seen or target.exists()
        seen.add(digest)
        if duplicate:
            result.bytes_saved += info.st_size
        result.linked += 1
        if dry_run:
            continue
        if not target.exists():
            target = store(path, adopt=True)
        if not os.path.samefile(target, path):
            link(target, path)


def _files(directory: Path) -> Iterator[Path]:
    for dirpath, _, names in os.walk(directory):
        for name in names:
            yield Path(dirpath) / name


# ---- entries ----------------------------------------------------------------------------------


@dataclass
class Entry:
    area: str
    key: str
    path: Path
    used: float
    inputs: Any = None
    registered: bool = False  # a symlink to a tree outside the store (register)

    @property
    def size(self) -> int:
        return 0 if self.registered else tree_bytes(self.path, unique=False)


def lookup(area_name: str, entry_key: str) -> Path | None:
    """A published entry's directory (marking it used), or None."""
    path = root() / area_name / entry_key
    if not (path / ENTRY).is_file():
        return None
    _touch(path / USED)
    return path


def publish(area_name: str, entry_key: str, source: Path, *, inputs: Any = None, move: bool = False,
            threshold: int = LINK_MIN) -> Path:  # fmt: skip
    """Make ``source`` the entry ``entry_key`` of ``area_name``; returns the entry (an existing one wins).

    ``move`` renames ``source`` in (same filesystem) instead of copying it. Large files become
    objects; every file becomes read-only. The entry appears in one rename, so a reader never sees
    half of it.
    """
    final = area(area_name) / entry_key
    if lookup(area_name, entry_key):
        return final
    staging = final.with_name(f".staging-{entry_key}-{os.getpid()}-{next(_counter)}")
    if move:
        source.rename(staging)
    else:
        shutil.copytree(source, staging, symlinks=True)
    dedupe(staging, threshold=threshold)
    for path in _files(staging):
        if not path.is_symlink():
            _seal(path)
    (staging / ENTRY).write_text(json.dumps({"area": area_name, "key": entry_key, "inputs": inputs,
                                             "published": time.time()}, indent=1, default=str))  # fmt: skip
    _touch(staging / USED)
    try:
        staging.rename(final)
    except OSError:  # published meanwhile by another process
        remove(staging)
    return final


def memo(area_name: str, label: str, inputs: Any, build: Callable[[Path], None]) -> Path:
    """The entry for ``inputs``: looked up, else built by ``build(directory)`` and published."""
    entry_key = key(label, inputs)
    found = lookup(area_name, entry_key)
    if found is not None:
        return found
    work = area(area_name) / f".build-{entry_key}-{os.getpid()}-{next(_counter)}"
    work.mkdir()
    try:
        build(work)
        return publish(area_name, entry_key, work, inputs=inputs, move=True)
    finally:
        if work.exists():
            remove(work)


def materialize(entry: Path, dest: Path) -> Path:
    """The entry's files at ``dest`` as hard links (copies only across filesystems)."""
    dest.mkdir(parents=True, exist_ok=True)
    for path in _files(entry):
        relative = path.relative_to(entry)
        if relative.name in (ENTRY, USED):
            continue
        target = dest / relative
        if path.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(os.readlink(path))
        else:
            link(path, target)
    return dest


REGISTERED = ".registered"


def register(area_name: str, entry_key: str, path: Path, *, inputs: Any = None) -> Path:
    """Index an existing build or checkout in place: ``<area>/<key>`` becomes a symlink to ``path``.

    For trees that cannot move (a build whose binaries carry absolute run paths, a working checkout
    other tools use). gc only ever removes the symlink, never ``path``.
    """
    link_path = area(area_name) / entry_key
    record = area(area_name) / REGISTERED / f"{entry_key}.json"
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps({"area": area_name, "key": entry_key, "path": str(path.resolve()), "inputs": inputs,
                                  "registered": time.time()}, indent=1, default=str))  # fmt: skip
    if link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(path.resolve(), target_is_directory=True)
    return link_path


def entries() -> list[Entry]:
    found = []
    for name in ENTRY_AREAS:
        base = root() / name
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            if path.name.startswith("."):
                continue
            if path.is_symlink():  # registered in place
                record = base / REGISTERED / f"{path.name}.json"
                try:
                    inputs = json.loads(record.read_text()).get("inputs")
                    used = record.stat().st_mtime
                except (OSError, ValueError):
                    inputs, used = None, path.lstat().st_mtime
                found.append(Entry(name, path.name, path, used, inputs, registered=True))
                continue
            if not (path / ENTRY).is_file():
                continue
            used = (path / USED).stat().st_mtime if (path / USED).exists() else path.stat().st_mtime
            try:
                inputs = json.loads((path / ENTRY).read_text()).get("inputs")
            except (OSError, ValueError):
                inputs = None
            found.append(Entry(name, path.name, path, used, inputs))
    return found


def remove(path: Path) -> None:
    """Delete a tree whose files may be read-only (directories stay writable, so this is a plain rmtree)."""

    def retry(function, failed, _):
        Path(failed).parent.chmod(0o755)
        function(failed)

    if path.is_symlink():  # a registered entry: the tree it points to is not the store's to delete
        path.unlink()
        (path.parent / REGISTERED / f"{path.name}.json").unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path, onerror=retry)  # onerror: Python 3.10 has no onexc


def _touch(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.touch()


# ---- pins and leases --------------------------------------------------------------------------


def _pins_file() -> Path:
    return root() / "pins.json"


def pins() -> list[str]:
    try:
        return list(json.loads(_pins_file().read_text()))
    except (OSError, ValueError):
        return []


def pin(path: Path, *, on: bool = True) -> list[str]:
    current = [p for p in pins() if p != str(path.resolve())]
    if on:
        current.append(str(path.resolve()))
    _pins_file().parent.mkdir(parents=True, exist_ok=True)
    _pins_file().write_text(json.dumps(sorted(current), indent=1))
    return current


def sims_paths() -> list[Path]:
    """Every file and checkout a shipped design's ``sims/`` declarations name on this host (gc keeps them)."""
    from merlin.oot import designs
    from merlin.oot.engines import declarations
    from merlin.oot.engines.base import ToolsMissing

    found = []
    for design in designs.shipped():
        directory = design / declarations.SIMS
        if not directory.is_dir():
            continue
        try:
            levels = declarations.levels(directory)
        except (OSError, ValueError):
            continue
        for level in levels:
            for option in level.options:
                for role in option.binaries:
                    with contextlib.suppress(ToolsMissing, OSError, KeyError):
                        if (path := option.locate(role)) is not None:
                            found.append(path.resolve())
                for source in option.sources:
                    if (local := declarations.checkout(source, option.design)) is not None:
                        found.append(local.resolve())
    return found


@contextlib.contextmanager
def lease(paths: Iterable[Path], holder: str) -> Iterator[Path]:
    """Hold ``paths`` against gc while the block runs (a lease file naming this process)."""
    leases = root() / "leases"
    leases.mkdir(parents=True, exist_ok=True)
    record = leases / f"{os.getpid()}-{next(_counter)}.json"
    record.write_text(json.dumps({"pid": os.getpid(), "holder": holder, "started": time.time(),
                                  "paths": [str(Path(p).resolve()) for p in paths]}))  # fmt: skip
    try:
        yield record
    finally:
        record.unlink(missing_ok=True)


def leased() -> list[Path]:
    held = []
    for record in sorted((root() / "leases").glob("*.json")) if (root() / "leases").is_dir() else []:
        try:
            data = json.loads(record.read_text())
            os.kill(int(data["pid"]), 0)
        except (OSError, ValueError, KeyError, ProcessLookupError):
            record.unlink(missing_ok=True)  # the holder is gone
            continue
        held += [Path(p) for p in data.get("paths", ())]
    return held


def _holds(entry: Path, kept: list[Path]) -> bool:
    return any(k == entry or entry in k.parents or k in entry.parents for k in kept)


# ---- accounting and gc ------------------------------------------------------------------------


def tree_bytes(path: Path, *, unique: bool = True, seen: set[tuple[int, int]] | None = None) -> int:
    """Disk bytes under ``path``; with ``unique`` (or a shared ``seen``) each inode counts once."""
    seen = set() if seen is None else seen
    total = 0
    for item in _files(path) if path.is_dir() else [path]:
        try:
            info = item.lstat()
        except OSError:
            continue
        ident = (info.st_dev, info.st_ino)
        if (unique or info.st_nlink > 1) and ident in seen:
            continue
        seen.add(ident)
        total += info.st_blocks * 512
    return total


def du() -> dict[str, int]:
    """Disk bytes per area; a hard-linked file counts once, in ``objects``."""
    seen: set[tuple[int, int]] = set()
    sizes = {}
    for name in AREAS:
        path = root() / name
        sizes[name] = tree_bytes(path, seen=seen) if path.exists() else 0
    return sizes


@dataclass
class Plan:
    removed: list[dict[str, Any]] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    objects_removed: int = 0
    bytes_freed: int = 0


def gc(*, max_bytes: int | None = None, older_than_s: float | None = None, dry_run: bool = False) -> Plan:
    """Remove least recently used entries until the entry areas fit ``max_bytes`` and none is older than
    ``older_than_s``; pinned and leased entries stay. Then remove objects nothing links to."""
    plan = Plan()
    kept_paths = [Path(p) for p in pins()] + sims_paths() + leased()
    found = sorted(entries(), key=lambda e: e.used)
    total = sum(e.size for e in found)
    now = time.time()
    for entry in found:
        row = {"area": entry.area, "key": entry.key, "bytes": entry.size, "idle_s": round(now - entry.used)}
        if _holds(entry.path.resolve(), kept_paths):
            plan.kept.append(row | {"why": "pinned or leased"})
            continue
        too_old = older_than_s is not None and now - entry.used > older_than_s
        too_big = max_bytes is not None and total > max_bytes
        if not (too_old or too_big):
            continue
        plan.removed.append(row)
        total -= entry.size
        if not dry_run:
            remove(entry.path)
    objects = root() / "objects"
    for path in _files(objects) if objects.is_dir() else []:
        info = path.lstat()
        if path.name.startswith(".in-") and now - info.st_mtime < 3600:
            continue  # an object being written
        if info.st_nlink == 1 or path.name.startswith(".in-"):
            plan.objects_removed += 1
            plan.bytes_freed += info.st_blocks * 512
            if not dry_run:
                path.unlink()
    plan.bytes_freed += sum(r["bytes"] for r in plan.removed)
    return plan


__all__ = ["AREAS", "ENTRY_AREAS", "LINK_MIN", "ROOT_ENV", "TOOL_AREAS", "Dedupe", "Entry", "Plan", "area",
           "copy_tree", "dedupe", "du", "entries", "env", "gc", "key", "lease", "leased", "link", "lookup",
           "materialize", "memo", "pin", "pins", "place", "publish", "register", "remove", "root", "search_roots",
           "sha256",
           "sims_paths", "store", "tree_bytes"]  # fmt: skip
