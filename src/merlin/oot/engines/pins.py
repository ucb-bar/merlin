"""Engine pins: the one build of each engine a grader may measure with.

A cycle count means something only for one engine build: the simulator binary, the RTL it
was built from and the settings that change results (configuration, memory model). Each
engine is pinned by ``pins/<engine>.json``::

    {"engine": "gsim", "fidelity": "rtl",
     "sources": [{"name": "gsim", "repo": "git@github.com:...", "commit": "<sha>", "env": "MERLIN_EXT_GSIM"}],
     "build": {"config": "GemminiRocketConfig", "memory_model": "mm_magic", ...},
     "binaries": {"gemmini": {"env": "MERLIN_GSIM_EMU_GEMMINI", "path": "", "sha256": "<sha256>"}},
     "remote": null}

``binaries`` maps a target (or ``"*"``, every target) to the file this host runs, and
``"<target>:<name>"`` to further files that run with it (a plugin library, a timing model): ``env``
names a config variable (:func:`merlin.common.paths.env`: environment, else ``.env``) and
``path`` is relative to it (``""`` when the variable names the file; an absolute ``path``
when ``env`` is empty). The engine's own :meth:`~merlin.oot.engines.Engine.binaries` says
which file it will actually run, and wins. A source with ``env`` (and an optional ``path``
inside it) names a local checkout: its ``HEAD`` must be ``commit`` and its tree clean
(untracked ``__pycache__`` aside); a source with no local checkout is not checked.
``remote`` holds the identifiers of an engine with no local binary (FireSim), which the
engine compares with what its platform reports (:meth:`~merlin.oot.engines.Engine.check_remote`).

:func:`check` runs before an engine does any work: a build that differs from its pin raises
:class:`PinMismatch` (a ToolsMissing, so ``--verdict`` exits 2: a grader error) unless the
run is unpinned. An engine without a pin file runs unpinned. Every verdict carries the
result as ``metrics.engine_build``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.common.paths import env as config_env
from merlin.oot.engines import Engine, ToolsMissing

PINS = Path(__file__).with_name("pins")
CACHE_ENV = "MERLIN_SHA256_CACHE"


class PinMismatch(ToolsMissing):
    """The engine installed on this host is not the build its pin names."""


@dataclass(frozen=True)
class Pin:
    engine: str
    fidelity: str
    sources: tuple[dict[str, Any], ...] = ()
    build: dict[str, Any] = field(default_factory=dict)
    binaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    remote: dict[str, Any] | None = None

    @classmethod
    def read(cls, path: Path) -> Pin:
        raw = json.loads(path.read_text())
        return cls(raw["engine"], raw["fidelity"], tuple(raw.get("sources") or ()), dict(raw.get("build") or {}),
                   dict(raw.get("binaries") or {}), raw.get("remote"))  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        return {"engine": self.engine, "fidelity": self.fidelity, "sources": list(self.sources), "build": self.build,
                "binaries": self.binaries, "remote": self.remote}  # fmt: skip


def pin_path(engine: str, root: Path | None = None) -> Path:
    return (root or PINS) / f"{engine}.json"


def load(engine: str, root: Path | None = None) -> Pin | None:
    """The pin of ``engine``, or None when it has no pin file."""
    path = pin_path(engine, root)
    return Pin.read(path) if path.is_file() else None


# ---- what is on this host ---------------------------------------------------------------------


_MEMO: dict[tuple[str, int, int], str] = {}


def _cache_file() -> Path:
    if os.environ.get(CACHE_ENV):
        return Path(os.environ[CACHE_ENV])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "merlin" / "sha256.json"


def sha256(path: Path) -> str:
    """The file's sha256, cached by path, mtime and size (in this process and in ``~/.cache/merlin``)."""
    resolved = path.resolve()
    info = resolved.stat()
    key = (str(resolved), info.st_mtime_ns, info.st_size)
    if key in _MEMO:
        return _MEMO[key]
    cache_file = _cache_file()
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    entry = cache.get(key[0])
    if isinstance(entry, list) and entry[:2] == [key[1], key[2]]:
        _MEMO[key] = entry[2]
        return entry[2]
    digest = hashlib.sha256()
    with resolved.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    _MEMO[key] = digest.hexdigest()
    cache[key[0]] = [key[1], key[2], _MEMO[key]]
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_file.with_name(f"{cache_file.name}.{os.getpid()}")
        partial.write_text(json.dumps(cache, indent=0, sort_keys=True))
        partial.replace(cache_file)
    except OSError:
        pass  # a cache that cannot be written only costs time
    return _MEMO[key]


def _from_config(entry: dict[str, Any]) -> tuple[Path | None, str]:
    """Where a pin entry (``env`` and ``path``) points on this host, or None and why not."""
    variable, relative = entry.get("env") or "", entry.get("path") or ""
    if not variable:
        return (Path(relative), "") if relative else (None, "names no env or path")
    base = config_env(variable)
    if not base:
        return None, f"${variable} is not set (environment or .env)"
    return (Path(base) / relative if relative else Path(base)), ""


def checkout(source: dict[str, Any]) -> Path | None:
    """The local checkout a pin source names (``env`` and ``path``), or None."""
    base = config_env(source["env"]) if source.get("env") else None
    return Path(base) / (source.get("path") or "") if base else None


def _git(path: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def git_state(path: Path) -> tuple[str, list[str]] | None:
    """(HEAD, uncommitted changes) of a git checkout, or None when ``path`` is not one.

    Untracked ``__pycache__`` directories are not changes; anything else is, submodules included.
    """
    if not path.is_dir() or _git(path, "rev-parse", "--show-prefix") != "\n":
        return None  # not a checkout's top level (a subdirectory of some other repository is not it)
    head = (_git(path, "rev-parse", "HEAD") or "").strip()
    status = _git(path, "status", "--porcelain")
    if not head or status is None:
        return None
    changes = [line for line in status.splitlines() if line.strip()]
    changes = [c for c in changes if not (c.startswith("?? ") and "__pycache__" in Path(c[3:].strip('"')).parts)]
    return head, changes


# ---- the check --------------------------------------------------------------------------------


@dataclass
class Status:
    """How the engine on this host compares with its pin, for one target."""

    engine: str
    target: str
    state: str  # "match", "mismatch", "unpinned" (no pin file) or "absent" (not on this host)
    reasons: list[str] = field(default_factory=list)
    pin: Pin | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    sha256: dict[str, str] = field(default_factory=dict)

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)

    def record(self) -> dict[str, Any]:
        """``metrics.engine_build`` of a verdict."""
        record: dict[str, Any] = {"pinned": self.state == "match", "state": self.state}
        if self.reasons:
            record["reasons"] = self.reasons
        if self.pin is not None:
            record |= {"pin": f"pins/{self.engine}.json", "build": self.pin.build}
            if self.pin.remote is not None:
                record["remote"] = self.pin.remote
        return record | {"sources": self.sources, "sha256": self.sha256}


def status(engine: Engine, tools, target: str, root: Path | None = None) -> Status:
    """Compare the engine installed on this host with its pin; never raises for a mismatch."""
    pin = load(engine.name, root)
    result = Status(engine.name, target, "unpinned", pin=pin)
    if pin is None:
        result.reasons.append(f"no pin file {pin_path(engine.name, root).name}")
        return result
    try:
        actual = dict(engine.binaries(tools, target))
    except ToolsMissing as exc:
        result.state, result.reasons = "absent", [str(exc)]
        return result
    reasons = result.reasons
    if pin.fidelity != engine.fidelity:
        reasons.append(f"pin fidelity {pin.fidelity}, engine fidelity {engine.fidelity}")
    for source in pin.sources:
        seen = {k: source[k] for k in ("name", "repo", "commit") if k in source}
        local = checkout(source)
        state = git_state(local) if local is not None else None
        if state is not None:
            head, changes = state
            seen["checkout"] = str(local)
            if head != source.get("commit"):
                reasons.append(f"source {source['name']}: {local} is at {head[:12]}, pinned {source.get('commit')}")
            if changes:
                more = f" (+{len(changes) - 3} more)" if len(changes) > 3 else ""
                reasons.append(f"source {source['name']}: {local} has uncommitted changes: "
                               f"{', '.join(c.strip() for c in changes[:3])}{more}")  # fmt: skip
        result.sources.append(seen)
    wanted = {k: v for k, v in pin.binaries.items() if k.split(":", 1)[0] in ("*", target)}
    for key in sorted(set(actual) - set(wanted)):
        reasons.append(f"binary {key}: {actual[key]} is not pinned (pins/{engine.name}.json has no {key!r} entry)")
    for key, entry in sorted(wanted.items()):
        path, why = (actual[key], "") if key in actual else _from_config(entry)
        if path is None or not path.is_file():
            reasons.append(f"binary {key}: {why or f'{path} is missing'}")
            continue
        digest = sha256(path)
        result.sha256[key] = digest
        if digest != entry.get("sha256"):
            reasons.append(f"binary {key}: {path} has sha256 {digest[:16]}..., pinned {entry.get('sha256')}")
    if pin.remote is not None:
        reasons += engine.check_remote(pin.remote, target)
    result.state = "mismatch" if reasons else "match"
    return result


def check(engine: Engine, tools, target: str, *, unpinned: bool = False, root: Path | None = None) -> dict[str, Any]:
    """``metrics.engine_build`` for a run of ``engine`` on ``target``; raises PinMismatch unless ``unpinned``."""
    found = status(engine, tools, target, root)
    if found.state == "absent":
        raise ToolsMissing(found.reason)
    if found.state == "mismatch" and not unpinned:
        raise PinMismatch(f"{engine.name} on this host is not its pinned build: {found.reason} "
                          f"(run with --unpinned to measure anyway; maintainers: merlin oot engines "
                          f"--repin {engine.name})")  # fmt: skip
    record = found.record()
    if unpinned:
        record["unpinned"] = True
    return record


def targets_pinned(root: Path | None = None) -> list[str]:
    """Every target some pin file names a binary for (``gemmini`` when none does)."""
    from merlin.oot import engines

    found = {k.split(":", 1)[0] for name in engines.names() if (pin := load(name, root)) for k in pin.binaries}
    found.discard("*")
    return sorted(found) or ["gemmini"]


def survey(tools, targets: list[str] | None = None, root: Path | None = None) -> list[dict[str, Any]]:
    """One row per engine and target: fidelity, whether this host can run it, and its pin status."""
    from merlin.oot import engines

    rows = []
    for name in engines.names():
        engine = engines.get(name)
        for target in targets or targets_pinned(root):
            try:
                engine.command(tools, Path("forward.elf"), target)
                available, detail = True, ""
            except ToolsMissing as exc:
                available, detail = False, str(exc)
            found = status(engine, tools, target, root)
            rows.append({"engine": name, "fidelity": engine.fidelity, "batch": engine.batch, "target": target,
                         "available": available, "detail": detail, "pin": found.state, "reasons": found.reasons,
                         "sha256": found.sha256})  # fmt: skip
    return rows


def repin(engine: Engine, tools, targets: list[str] | None = None, root: Path | None = None) -> dict[str, Any]:
    """The pin of ``engine`` rewritten from this host: binary digests, source commits and observed build settings.

    Starts from the existing pin (or an empty one); refuses a source checkout with uncommitted changes.
    """
    pin = load(engine.name, root)
    raw = copy.deepcopy(pin.to_dict()) if pin else Pin(engine.name, engine.fidelity).to_dict()
    raw["fidelity"] = engine.fidelity
    targets = targets or [k for k in raw["binaries"] if k != "*"] or ["*"]
    for source in raw["sources"]:
        local = checkout(source)
        state = git_state(local) if local is not None else None
        if state is None:
            continue
        head, changes = state
        if changes:
            raise ValueError(f"source {source['name']}: {local} has uncommitted changes; commit them before pinning")
        source["commit"] = head
    for target in targets:
        for key, path in engine.binaries(tools, target).items():
            entry = raw["binaries"].setdefault(key, {"env": "", "path": str(path.resolve())})
            entry["sha256"] = sha256(path)
        raw["build"] |= engine.observed_build(tools, target)
    return raw


__all__ = ["PINS", "Pin", "PinMismatch", "Status", "check", "git_state", "load", "repin", "sha256", "status", "survey",
           "targets_pinned"]  # fmt: skip
