"""A design's simulators: ``<design>/sims/<fidelity>.json``, the options per level and their pins.

Each fidelity level a design has a simulator for is one file, ``functional.json``,
``cycle-approx.json``, ``cycle-accurate.json`` or ``fpga-sim.json``, listing every option
for that level in preference order (``merlin.oot.sims``)::

    {"schema": "merlin.oot.sims", "target": "npu", "fidelity": "cycle-accurate", "about": "...",
     "options": [
       {"name": "verilator", "driver": "verilator", "about": "...",
        "sources": [{"name": "chipyard", "repo": "...", "commit": "<sha>", "env": "MERLIN_EXT_CHIPYARD"}],
        "build": {"config": "...", "memory_model": "mm_magic"},
        "binaries": {"simulator": {"env": "MERLIN_NPU_VERILATOR", "path": "",
                                   "or": [{"env": "MERLIN_EXT_CHIPYARD", "path": "sims/verilator/..."}],
                                   "sha256": "<sha256>"}},
        "run": {"args": ["+loadmem={elf}", "{elf}"]},
        "remote": null},
       ...]}

An option is one simulator: ``name`` is what ``--engine`` names, ``driver`` the generic code
in :mod:`merlin.oot.engines.drivers` that runs it for grading. A null driver excludes an option
from grading. A separate ``run.profile`` can name a benchmark runner or an LLVM MCA model for
advisory analysis with ``merlin oot profile``.
``binaries`` maps each role the driver asks for to where the file is on a host: ``env`` names
a config variable (:func:`merlin.oot.designs.env`: the environment, else the design's ``.env``,
else the root ``.env``) and ``path`` is relative to it (``""`` when the variable names the file;
an absolute ``path`` when ``env`` is empty); ``or`` lists further places in order, and the first that exists is used.
``optional`` roles may be absent. ``run`` holds the driver's target-specific options, and two
the grader reads for every driver: ``concurrency``, at most this many runs of the option at once
on the host (across every Merlin process; absent: no cap beyond the CPU pool), and ``cpus``, the
CPU slots each run holds in the host's pool (default 1; more for a multi-threaded simulator), see
:mod:`merlin.common.cpu_pool`. A timing model's option may also say what its profile's units do:
``run.units`` maps each class of :data:`WORK` to the prefixes of the unit names in ``busy_cycles``
(units named by none are left unclassified). ``run.placement_cycles`` is how far the cycle count of
identical code moves with its address alone (instruction-cache lines), so an A/B comparison reads a
smaller difference as no difference. ``remote`` holds the identifiers of an engine with no local binary
(FireSim), which the engine compares with what its platform reports. ``unavailable`` (a reason) declares an option whose
build does not exist yet (an FPGA image not built): it is listed with that reason and never
chosen, like an option with no driver. A value in ``run``, ``remote`` or ``build`` that only the host knows
(an account's results bucket, an FPGA image id) is written ``{"env": "MERLIN_EXT_..."}`` and read from that
config variable when the engine runs (:func:`configured`); unset, the run stops with an error naming the variable.

The pin is the declaration itself. A source with ``env`` (and an optional ``path`` inside it)
names a local checkout: its ``HEAD`` must be ``commit`` and its tree clean (untracked
``__pycache__`` aside); every binary's sha256 must match. :func:`choose` picks the engine a run
uses: for a level, the first option available on this host whose build matches its pin (or
any available one when unpinned), falling back in order and never across levels; for a named
engine, that option or a grader error. The choice and the pin state go into every verdict
(``metrics.engine_choice``, ``metrics.engine_build``).

``.env`` files stay per host: they say where checkouts and builds live (``MERLIN_EXT_*``); the
declarations say which ones are right. A design's own variables go in ``<design>/.env`` (from its
tracked ``.env.example``), shared host tools in the root ``.env``; ``merlin oot sims --setup``
finds existing local checkouts and builds and writes them there
(:mod:`merlin.oot.engines.setup`).
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.common import cache
from merlin.oot import designs
from merlin.oot.engines.base import (
    FIDELITIES,
    Engine,
    ToolsMissing,
    build,
    driver_names,
    run_limits,
)

SCHEMA = "merlin.oot.sims"
#: What a hardware unit's busy cycles are spent on: commands from the host core, data movement, arithmetic.
WORK = ("issue", "movement", "compute")
SIMS = "sims"
CACHE_ENV = cache.SHA256_ENV
OPTION_KEYS = ("name", "driver", "about", "sources", "build", "binaries", "run", "remote", "unavailable")


def _check_profile(profile, where):
    """A profile describes a direct LLVM invocation or one external JSONL runner."""
    interface = profile.get("interface") if isinstance(profile, dict) else None
    optional: tuple[str, ...]
    if interface == "jsonl":
        required, optional = ("runner", "model"), ()
    elif interface == "llvm-mca":
        required, optional = ("triple", "cpu"), ("features", "instruments")
    else:
        raise ValueError(f"{where}: expected a jsonl or llvm-mca profiling interface")
    if unknown := profile.keys() - {"interface", *required, *optional}:
        raise ValueError(f"{where}: unknown profile fields {sorted(unknown)}")
    strings = set(required)
    if "features" in profile:
        strings.add("features")
    for key in sorted(strings):
        value = profile.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: expected a nonempty profile {key}")
    if interface == "jsonl":
        runner = Path(profile["runner"])
        if not runner.parts or runner.is_absolute() or ".." in runner.parts:
            raise ValueError(f"{where}: expected a relative benchmark runner")
    instruments = profile.get("instruments", {})
    if not isinstance(instruments, dict) or any(
        not key or not isinstance(values, list) or not values
        or any(not isinstance(value, str) or not value.strip() for value in values)
        for key, values in instruments.items()
    ):
        raise ValueError(f"{where}: expected instrument names and allowed values")


class PinMismatch(ToolsMissing):
    """The engine installed on this host is not the build its declaration pins."""


@dataclass(frozen=True)
class Option:
    """One simulator a design declares for one fidelity level."""

    name: str
    driver: str | None
    fidelity: str
    target: str
    file: Path
    rank: int = 0
    about: str = ""
    sources: tuple[dict[str, Any], ...] = ()
    build: dict[str, Any] = field(default_factory=dict)
    binaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    run: dict[str, Any] = field(default_factory=dict)
    remote: dict[str, Any] | None = None
    unavailable: str = ""  # why this option cannot be chosen yet (its build does not exist)

    @classmethod
    def parse(cls, raw: dict[str, Any], *, fidelity: str, target: str, file: Path, rank: int) -> Option:
        unknown = set(raw) - set(OPTION_KEYS)
        if unknown or not raw.get("name"):
            raise ValueError(f"{file}: option {rank} has {'no name' if not raw.get('name') else sorted(unknown)}")
        run = dict(raw.get("run") or {})
        run_limits(run, f"{file}#{raw['name']}")  # malformed limits fail the declaration
        if "profile" in run:
            _check_profile(run["profile"], f"{file}#{raw['name']}")
        failures = run.get("failure_markers", [])
        if not isinstance(failures, list) or any(not isinstance(x, str) or not x.strip() for x in failures):
            raise ValueError(f"{file}#{raw['name']}: expected nonempty run.failure_markers strings")
        if wrong := set(run.get("units") or ()) - set(WORK):
            raise ValueError(f"{file}#{raw['name']}: run.units names {sorted(wrong)}; the classes are {list(WORK)}")
        if type(noise := run.get("placement_cycles", 0)) is not int or noise < 0:
            raise ValueError(f"{file}#{raw['name']}: run.placement_cycles is a number of cycles, not {noise!r}")
        for pattern in (run.get("busy") or {}).values():
            if re.compile(pattern).groups != 1:
                raise ValueError(f"{file}#{raw['name']}: run.busy pattern {pattern!r} needs one group, the count")
        return cls(raw["name"], raw.get("driver"), fidelity, target, file, rank, raw.get("about", ""),
                   tuple(raw.get("sources") or ()), dict(raw.get("build") or {}), dict(raw.get("binaries") or {}),
                   dict(raw.get("run") or {}), raw.get("remote"), raw.get("unavailable") or "")  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        raw = {"name": self.name, "driver": self.driver, "about": self.about, "sources": list(self.sources),
               "build": self.build, "binaries": self.binaries, "run": self.run, "remote": self.remote}  # fmt: skip
        return raw | ({"unavailable": self.unavailable} if self.unavailable else {})

    @property
    def design(self) -> Path:
        """The design directory: the parent of the ``sims/`` directory that declares this option."""
        return self.file.parent.parent

    def variables(self) -> list[str]:
        """Every config variable this option's sources and binaries name, in order of first use."""
        places = [*self.sources, *(p for e in self.binaries.values() for p in [e, *(e.get("or") or ())])]
        return list(dict.fromkeys(p["env"] for p in places if p.get("env")))

    @property
    def where(self) -> str:
        return f"{self.file.parent.name}/{self.file.name}#{self.name}"

    def setting(self, key: str, default: Any = None) -> Any:
        """``run[key]`` on this host: the declared value, or that of the config variable it names."""
        return configured(self.run.get(key, default), self.design, f"{self.where} run.{key}")

    def pins(self) -> dict[str, Any]:
        """``remote`` on this host, each value read like :meth:`setting`; empty for an option with none."""
        return {k: configured(v, self.design, f"{self.where} remote.{k}") for k, v in (self.remote or {}).items()}

    def locate(self, role: str) -> Path | None:
        """The file ``role`` names on this host; None for an absent optional role, else raises ToolsMissing."""
        entry = self.binaries[role]
        places = [entry, *(entry.get("or") or ())]
        why = []
        for place in places:
            path, reason = _from_config(place, self.design)
            if path is not None and path.is_file():
                return path
            why.append(reason or f"{path} is missing")
        if entry.get("optional"):
            return None
        raise ToolsMissing(f"{self.name}: no {role}: {'; '.join(why)}")


@dataclass(frozen=True)
class Level:
    """``sims/<fidelity>.json``: the options for one fidelity level, in preference order."""

    fidelity: str
    target: str
    path: Path
    about: str = ""
    options: tuple[Option, ...] = ()

    @classmethod
    def read(cls, path: Path) -> Level:
        raw = json.loads(path.read_text())
        if raw.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema {raw.get('schema')!r} is not {SCHEMA}")
        fidelity, target = raw.get("fidelity"), raw.get("target", "")
        if fidelity not in FIDELITIES or path.stem != fidelity:
            raise ValueError(f"{path}: fidelity {fidelity!r} must be one of {FIDELITIES} and name the file")
        options = tuple(Option.parse(o, fidelity=fidelity, target=target, file=path, rank=i)
                        for i, o in enumerate(raw.get("options") or ()))  # fmt: skip
        return cls(fidelity, target, path, raw.get("about", ""), options)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "target": self.target, "fidelity": self.fidelity, "about": self.about,
                "options": [o.to_dict() for o in self.options]}  # fmt: skip


# ---- finding a design's declarations ----------------------------------------------------------


def sims_dir(target: str, *, sims: Path | None = None, design: Path | None = None) -> Path:
    """The ``sims/`` directory for ``target``: ``sims``, else the design's (see :mod:`merlin.oot.designs`)."""
    if sims is not None:
        if not Path(sims).is_dir():
            raise ToolsMissing(f"no simulator declarations: {sims} is not a directory")
        return Path(sims)
    found, looked = designs.find(target, SIMS, design)
    if found is None:
        raise ToolsMissing(f"no simulator declarations for {target}: looked in {', '.join(map(str, looked))}")
    return found


def levels(directory: Path) -> list[Level]:
    """Every level declared in ``directory``, cheapest first."""
    found = [Level.read(directory / f"{f}.json") for f in FIDELITIES if (directory / f"{f}.json").is_file()]
    names = [o.name for level in found for o in level.options]
    if len(names) != len(set(names)):
        raise ValueError(f"{directory}: an option name appears twice: {sorted(names)}")
    return found


def level(directory: Path, fidelity: str) -> Level:
    if fidelity not in FIDELITIES:
        raise ValueError(f"fidelity {fidelity!r} is not one of {FIDELITIES}")
    path = directory / f"{fidelity}.json"
    if not path.is_file():
        have = ", ".join(lv.fidelity for lv in levels(directory)) or "none"
        raise ToolsMissing(f"no {fidelity} simulator declared: {path} does not exist (declared: {have})")
    return Level.read(path)


def option(directory: Path, name: str) -> Option:
    """The option named ``name`` in any of ``directory``'s levels; raises ToolsMissing."""
    found = {o.name: o for lv in levels(directory) for o in lv.options}
    if name not in found:
        raise ToolsMissing(f"no simulator {name!r} declared in {directory} (declared: {', '.join(found) or 'none'})")
    return found[name]


def engine(name: str, target: str, *, sims: Path | None = None, design: Path | None = None, **kwargs) -> Engine:
    """The engine for the option named ``name`` in ``target``'s declarations."""
    return build(option(sims_dir(target, sims=sims, design=design), name), **kwargs)


# ---- what is on this host ---------------------------------------------------------------------


def sha256(path: Path) -> str:
    """The file's sha256, memoized in the Merlin cache (:func:`merlin.common.cache.sha256`)."""
    return cache.sha256(path)


def _from_config(entry: dict[str, Any], design: Path | None) -> tuple[Path | None, str]:
    """Where a location (``env`` and ``path``) points on this host for ``design``, or None and why not."""
    variable, relative = entry.get("env") or "", entry.get("path") or ""
    if not variable:
        return (Path(relative), "") if relative else (None, "names no env or path")
    base = designs.env(variable, design)
    if not base:
        where = f"{design.name}/.env" if design is not None else "design .env"
        return None, f"${variable} is not set (environment, {where} or root .env)"
    return (Path(base) / relative if relative else Path(base)), ""


def configured(value: Any, design: Path | None, what: str) -> Any:
    """A declared value, or the host's value of the config variable it names (``{"env": NAME}``).

    Identifiers of one account (a results bucket, an FPGA image id) stay out of the tracked declaration: the host
    sets them like every other binding (:func:`merlin.oot.designs.env`). Unset is a ``ToolsMissing`` naming ``what``.
    """
    if not (isinstance(value, dict) and set(value) == {"env"}):
        return value
    found = designs.env(value["env"], design)
    if not found:
        where = f"{design.name}/.env" if design is not None else "design .env"
        raise ToolsMissing(f"{what}: ${value['env']} is not set (environment, {where} or root .env)")
    return found


def checkout(source: dict[str, Any], design: Path | None) -> Path | None:
    """The local checkout a source names (``env`` and ``path``) for ``design``, or None."""
    base = designs.env(source["env"], design) if source.get("env") else None
    return Path(base) / (source.get("path") or "") if base else None


def _git(path: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=120,
                              stdin=subprocess.DEVNULL, check=False)  # fmt: skip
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


# ---- the pin check ----------------------------------------------------------------------------


@dataclass
class Status:
    """How the engine on this host compares with its declaration."""

    engine: str
    state: str  # "match", "mismatch" or "absent" (not on this host)
    option: Option
    reasons: list[str] = field(default_factory=list)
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
        record |= {"declaration": self.option.where, "build": self.option.build}
        if self.option.remote is not None:
            record["remote"] = self.option.remote
        return record | {"sources": self.sources, "sha256": self.sha256}


def status(engine: Engine, tools) -> Status:
    """Compare the engine installed on this host with its declaration; never raises for a mismatch."""
    pin = engine.option
    result = Status(engine.name, "mismatch", pin)
    try:
        actual = dict(engine.binaries(tools))
    except ToolsMissing as exc:
        result.state, result.reasons = "absent", [str(exc)]
        return result
    reasons = result.reasons
    for source in pin.sources:
        seen = {k: source[k] for k in ("name", "repo", "commit") if k in source}
        local = checkout(source, pin.design)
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
    for role in sorted(set(actual) - set(pin.binaries)):
        reasons.append(f"binary {role}: {actual[role]} is not pinned ({pin.where} declares no {role!r})")
    for role, entry in sorted(pin.binaries.items()):
        path, why = (actual[role], "") if role in actual else _from_config(entry, pin.design)
        if path is None or not path.is_file():
            reasons.append(f"binary {role}: {why or f'{path} is missing'}")
            continue
        digest = sha256(path)
        result.sha256[role] = digest
        if digest != entry.get("sha256"):
            reasons.append(f"binary {role}: {path} has sha256 {digest[:16]}..., pinned {entry.get('sha256')}")
    if pin.remote is not None:
        reasons += engine.check_remote(pin.remote)
    result.state = "mismatch" if reasons else "match"
    return result


def check(engine: Engine, tools, *, unpinned: bool = False) -> dict[str, Any]:
    """``metrics.engine_build`` for a run of ``engine``; raises PinMismatch unless ``unpinned``."""
    found = status(engine, tools)
    if found.state == "absent":
        raise ToolsMissing(found.reason)
    if found.state == "mismatch" and not unpinned:
        raise PinMismatch(f"{engine.name} on this host is not its pinned build: {found.reason} "
                          f"(run with --unpinned to measure anyway; maintainers: merlin oot sims "
                          f"--repin {engine.name})")  # fmt: skip
    record = found.record()
    if unpinned:
        record["unpinned"] = True
    return record


# ---- choosing the engine a run uses -----------------------------------------------------------


@dataclass
class Choice:
    """The engine a run uses, its pin record and how it was chosen (``metrics.engine_choice``)."""

    engine: Engine
    engine_build: dict[str, Any]
    choice: dict[str, Any]


def usable(engine: Engine, tools, *, unpinned: bool = False) -> dict[str, Any]:
    """``check`` after validating local dependencies: raises ToolsMissing (or PinMismatch) when unusable."""
    engine.check_available(tools)
    return check(engine, tools, unpinned=unpinned)


def _same_target(declared: str, target: str, where: Path) -> None:
    if declared and declared != target:
        raise ToolsMissing(f"{where} declares simulators for {declared}, not {target}")


def choose(target: str, *, fidelity: str | None = None, engine: str | None = None, tools=None,
           unpinned: bool = False, sims: Path | None = None, design: Path | None = None) -> Choice:  # fmt: skip
    """The engine for a run: a named ``engine`` (no fallback), else the first usable option of ``fidelity``.

    Only availability and the pin decide, both checked before any work; a failure once an engine
    runs (a busy FPGA) is the run's outcome, never a reason to try the next option. Raises
    ToolsMissing (a grader error) naming why each option was skipped when none is usable.
    """
    if (fidelity is None) == (engine is None):
        raise ValueError("choose a simulator by fidelity or by engine name, not both or neither")
    directory = sims_dir(target, sims=sims, design=design)
    if engine is not None:
        picked = option(directory, engine)
        _same_target(picked.target, target, picked.file)
        runner = build(picked)
        record = usable(runner, tools, unpinned=unpinned)
        return Choice(runner, record, {"by": "engine", "preferred": engine, "rank": picked.rank, "skipped": []})
    assert fidelity is not None  # Exactly one selector was supplied.
    declared = level(directory, fidelity)
    _same_target(declared.target, target, declared.path)
    skipped = []
    for candidate in declared.options:
        try:
            runner = build(candidate)
            record = usable(runner, tools, unpinned=unpinned)
        except ToolsMissing as exc:
            skipped.append({"name": candidate.name, "reason": str(exc)})
            continue
        preferred = declared.options[0].name
        return Choice(runner, record, {"by": "fidelity", "preferred": preferred, "rank": candidate.rank,
                                       "skipped": skipped})  # fmt: skip
    why = "; ".join(f"{s['name']}: {s['reason']}" for s in skipped) or "the level declares no options"
    raise ToolsMissing(f"no usable {fidelity} simulator for {target} ({declared.path}): {why}")


# ---- listing and repinning --------------------------------------------------------------------


def bindings(candidate: Option) -> dict[str, str]:
    """Where each config variable the option names comes from on this host (an origin, or ``unset``)."""
    return {v: designs.lookup(v, candidate.design)[1] or "unset" for v in candidate.variables()}


def survey(tools, directories: list[Path]) -> list[dict[str, Any]]:
    """One row per declared option, per design and level in preference order, with the one a run would choose."""
    rows = []
    for directory in directories:
        for declared in levels(directory):
            chosen = False
            for candidate in declared.options:
                row = {"design": directory.parent.name, "target": declared.target, "fidelity": declared.fidelity,
                       "rank": candidate.rank, "engine": candidate.name, "driver": candidate.driver,
                       "available": False, "detail": "", "pin": "declared", "reasons": [], "sha256": {},
                       "chosen": False, "bindings": bindings(candidate),
                       "limits": dict(zip(("concurrency", "cpus"), run_limits(candidate.run), strict=True))}  # fmt: skip
                rows.append(row)
                if profile := candidate.run.get("profile"):
                    row["profile"] = profile["interface"]
                if candidate.driver is None:  # listed with its pin state, never chosen
                    runner, row["detail"] = Engine(candidate), "no driver yet: declared, Merlin cannot run it"
                    if profile:
                        row["detail"] = "profiling only, no grading driver"
                    elif candidate.unavailable:
                        row["detail"] = candidate.unavailable
                    if not candidate.binaries and not candidate.variables() and not candidate.remote:
                        continue
                elif candidate.unavailable:
                    runner, row["detail"] = Engine(candidate), f"not available yet: {candidate.unavailable}"
                else:
                    try:
                        runner = build(candidate)
                        runner.check_available(tools)
                        row["available"] = True
                    except ToolsMissing as exc:
                        row["detail"] = str(exc)
                        if candidate.driver not in driver_names():
                            continue
                found = status(runner, tools)
                row |= {"pin": found.state, "reasons": found.reasons, "sha256": found.sha256}
                if row["available"] and found.state == "match" and not chosen:
                    row["chosen"] = chosen = True
    return rows


def repin(engine: Engine, tools) -> dict[str, Any]:
    """The engine's level file rewritten from this host: binary digests, source commits and observed build settings.

    Refuses a source checkout with uncommitted changes. Every other option is unchanged.
    """
    declared = Level.read(engine.option.file)
    raw = copy.deepcopy(declared.to_dict())
    entry = raw["options"][engine.option.rank]
    for source in entry["sources"]:
        local = checkout(source, engine.option.design)
        state = git_state(local) if local is not None else None
        if state is None:
            continue
        head, changes = state
        if changes:
            raise ValueError(f"source {source['name']}: {local} has uncommitted changes; commit them before pinning")
        source["commit"] = head
    for role, path in engine.binaries(tools).items():
        entry["binaries"].setdefault(role, {"env": "", "path": str(path.resolve())})["sha256"] = sha256(path)
    entry["build"] |= engine.observed_build(tools)
    return raw


__all__ = ["SCHEMA", "Choice", "Level", "Option", "PinMismatch", "Status", "bindings", "check", "choose", "configured",
           "engine", "git_state", "level", "levels", "option", "repin", "sha256", "sims_dir", "status", "survey",
           "usable"]  # fmt: skip
