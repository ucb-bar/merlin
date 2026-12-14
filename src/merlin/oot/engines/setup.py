"""Bind a design's simulators to what this host already has: ``merlin oot sims --setup``.

Every source a design's options declare (``repo``, ``commit``, ``env``) and every binary
(``env``, ``path``, ``sha256``) needs its config variable to point at the right local checkout
or build. For each variable :func:`plan` reports one of:

``ok``        it is set (environment, the design's ``.env`` or the root ``.env``) and points at
              the pinned commit (a clean checkout) or a file with the pinned sha256
``found``     it is not, but a search root holds a checkout of that repository at that commit
              (any remote of it, ssh and https spellings alike) or that build: :func:`apply`
              writes the path into ``<design>/.env``
``missing``   nothing local matches: the clone command (sources), or the build the option's
              ``build`` notes describe (binaries); a checkout of the repository at another
              commit is named, never moved
``conflict``  two declarations need the variable at different commits

Search roots are ``$MERLIN_EXT_SEARCH`` (``:``-separated directories; each is searched three
levels deep, submodules included), then the Merlin cache's ``checkouts/`` and ``builds/``
(:func:`merlin.common.cache.search_roots`). ``--clone DIR`` clones what is missing into ``DIR``, never
inside a directory ``$MERLIN_EXT_READONLY`` lists (shared bare clones and checkouts). Sources
with no ``env`` are recorded identities only and are not bound.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from merlin.common import cache
from merlin.oot import designs
from merlin.oot.engines.declarations import Option, git_state, levels, sha256

SEARCH_ENV = "MERLIN_EXT_SEARCH"
READONLY_ENV = "MERLIN_EXT_READONLY"
DEPTH = 3
BUILD_CHARS = 160
SKIP = {".git", "__pycache__", "node_modules", ".venv", ".conda-env", "target", ".bloop", ".metals"}


@dataclass
class Finding:
    """What one config variable of one design needs, what this host has and what setup would write."""

    design: Path
    variable: str
    kind: str  # "source" or "binary"
    state: str  # "ok", "found", "missing" or "conflict"
    wants: str  # repo@commit, or role and sha256
    options: list[str] = field(default_factory=list)
    value: str | None = None  # what the variable is now
    origin: str | None = None  # where that came from (merlin.oot.designs.ORIGINS)
    write: str | None = None  # the value setup writes to <design>/.env
    detail: str = ""
    clone: list[str] = field(default_factory=list)  # the command that would fetch it


# ---- what is on this host ---------------------------------------------------------------------


def normalize(url: str) -> str:
    """One spelling for a repository URL: ``host/owner/name`` (ssh, https and ``.git`` alike) or a local path."""
    url = url.strip().rstrip("/")
    url = url[:-4] if url.endswith(".git") else url
    if "://" in url:
        remote = urlsplit(url)
        if remote.scheme in {"ssh", "http", "https", "git"} and remote.hostname and len(remote.path) > 1:
            return f"{remote.hostname}/{remote.path.lstrip('/')}"
    else:
        host, colon, name = url.partition(":")
        user, at, server = host.rpartition("@")
        windows = len(host) == 1 and host.isascii() and host.isalpha() and name.startswith(("/", "\\"))
        if (colon and name and not windows and server and (not at or user)
                and all(ch.isalnum() or ch in "_.-" for ch in user + server)):
            return f"{server.lower()}/{name}"
    path = url[len("file://"):] if url.startswith("file://") else url
    return str(Path(path).expanduser().resolve())


def _git(path: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60,
                              stdin=subprocess.DEVNULL)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def roots(design: Path | None, variable: str = SEARCH_ENV) -> list[Path]:
    """The directories ``variable`` lists; searching always ends with the Merlin cache's checkouts and builds."""
    value = designs.env(variable, design) or ""
    listed = [Path(p).expanduser() for p in value.split(os.pathsep) if p.strip()]
    if variable != SEARCH_ENV:
        return listed
    return listed + [r for r in cache.search_roots() if r not in listed]


def directories(search: list[Path], depth: int = DEPTH) -> Iterator[Path]:
    """Every directory up to ``depth`` levels under each search root (the roots included), once each."""
    seen: set[Path] = set()
    frontier = [(r, 0) for r in search if r.is_dir()]
    while frontier:
        path, level = frontier.pop(0)
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        yield path
        if level < depth:
            try:
                children = sorted(c for c in path.iterdir() if c.is_dir() and c.name not in SKIP)
            except OSError:
                continue
            frontier += [(c, level + 1) for c in children]


def _exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:  # unreadable: not ours to bind
        return False


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


@dataclass(frozen=True)
class Checkout:
    path: Path
    head: str
    remotes: frozenset[str]
    clean: bool


class Host:
    """The checkouts and directories under the search roots, indexed once per setup run."""

    def __init__(self, search: list[Path]):
        self.search = search
        self.dirs = list(directories(search))
        self._checkouts: list[Checkout] | None = None

    def checkouts(self) -> list[Checkout]:
        if self._checkouts is None:
            found = []
            for path in self.dirs:
                if not _exists(path / ".git"):
                    continue
                state = git_state(path)
                if state is None:
                    continue
                remotes = {normalize(line.split()[1]) for line in (_git(path, "remote", "-v") or "").splitlines()
                           if len(line.split()) >= 2}  # fmt: skip
                found.append(Checkout(path, state[0], frozenset(remotes), not state[1]))
            self._checkouts = found
        return self._checkouts

    def repository(self, repo: str) -> list[Checkout]:
        """Every checkout of ``repo`` (by any of its remotes, or by being that path)."""
        wanted = normalize(repo)
        return [c for c in self.checkouts() if wanted in c.remotes or str(c.path.resolve()) == wanted]


# ---- the plan ---------------------------------------------------------------------------------


def _options(sims: Path) -> list[Option]:
    return [o for level in levels(sims) for o in level.options] if sims.is_dir() else []


def _source_findings(design: Path, options: list[Option], host: Host) -> list[Finding]:
    """One finding per variable and path inside it (a submodule of a checkout is its own source)."""
    wanted: dict[tuple[str, str], list[tuple[Option, dict[str, Any]]]] = {}
    for option in options:
        for source in option.sources:
            if source.get("env") and source.get("commit") and source.get("repo"):
                wanted.setdefault((source["env"], source.get("path") or ""), []).append((option, source))
    shared = {variable for variable, relative in wanted if relative}  # variables a submodule source also names
    findings = []
    for (variable, relative), uses in wanted.items():
        commits = {(s["repo"], s["commit"]) for _, s in uses}
        names = sorted({o.name for o, _ in uses})
        value, origin = designs.lookup(variable, design)
        label = f"{variable}/{relative}" if relative else variable
        if len({c for _, c in commits}) > 1:
            wants = ", ".join(sorted(f"{r}@{c[:12]}" for r, c in commits))
            findings.append(Finding(design, label, "source", "conflict", wants, names, value, origin,
                                    detail="declarations disagree on the commit"))  # fmt: skip
            continue
        repo, commit = commits.pop()
        finding = Finding(design, label, "source", "missing", f"{repo}@{commit[:12]}", names, value, origin)
        findings.append(finding)
        if value:
            local = Path(value) / relative
            state = git_state(local)
            if state is not None and state[0] == commit and not state[1]:
                finding.state = "ok"
                continue
            if state is None:
                finding.detail = f"{local} is not a git checkout"
            else:
                dirty = " with uncommitted changes" if state[1] else ""
                finding.detail = f"{local} is at {state[0][:12]}{dirty}"
        matches = [c for c in host.repository(repo) if c.head == commit]
        matches = sorted(matches, key=lambda c: (not c.clean, len(c.path.parts)))
        bindable = [c for c in matches if not relative or c.path.as_posix().endswith("/" + relative.strip("/"))]
        notes = [finding.detail] if finding.detail else []
        if bindable and bindable[0].clean:
            base = bindable[0].path
            for _ in Path(relative).parts if relative else ():
                base = base.parent
            finding.state = "found"
            if relative or variable in shared:
                # the variable names a checkout whose other sources this one does not vouch for
                notes.append(f"{bindable[0].path} matches; set {variable}={base} by hand if the rest of it does")
            else:
                finding.write = str(base)
            finding.detail = "; ".join(notes)
            continue
        others = [c for c in host.repository(repo) if c.head != commit]
        if bindable:
            notes.append(f"{bindable[0].path} is at that commit but has uncommitted changes")
        if others:
            notes.append(f"{others[0].path} has the repository at {others[0].head[:12]} (not moved: "
                         f"git -C {others[0].path} checkout {commit})")  # fmt: skip
        if relative:
            notes.append(f"it is the {relative} directory of the checkout {variable} names")
        else:
            name = f"{Path(normalize(repo)).name}-{commit[:8]}"
            finding.clone = ["git", "clone", "--filter=blob:none", repo, f"<DIR>/{name}", "&&", "git", "-C",
                             f"<DIR>/{name}", "checkout", commit]  # fmt: skip
        finding.detail = "; ".join(notes)
    return findings


def _binary_findings(design: Path, options: list[Option], host: Host, source_vars: set[str]) -> list[Finding]:
    findings = []
    for option in options:
        for role, entry in option.binaries.items():
            pinned = entry.get("sha256")
            places = [p for p in [entry, *(entry.get("or") or ())] if p.get("env")]
            if not pinned or not places:
                continue
            variable = places[0]["env"]
            value, origin = designs.lookup(variable, design)
            finding = Finding(design, variable, "binary", "missing", f"{option.name}.{role} sha256 {pinned[:16]}...",
                              [option.name], value, origin)  # fmt: skip
            findings.append(finding)
            current = []
            for place in places:
                base = designs.env(place["env"], design)
                if base:
                    current.append(Path(base) / (place.get("path") or ""))
            hit = next((p for p in current if p.is_file() and sha256(p) == pinned), None)
            if hit is not None:
                finding.state, finding.detail = "ok", str(hit)
                continue
            for place in places:
                relative = place.get("path") or ""
                if place["env"] in source_vars or not relative:
                    continue  # a source binds that variable, or the variable names the file itself
                for directory in host.dirs:
                    candidate = directory / relative
                    if _is_file(candidate) and sha256(candidate) == pinned:
                        finding.variable, finding.state, finding.write = place["env"], "found", str(directory)
                        finding.value, finding.origin = designs.lookup(place["env"], design)
                        break
                if finding.state == "found":
                    break
            if finding.state == "missing":
                notes = [f"{p} has another sha256" for p in current if p.is_file()]
                build = "; ".join(f"{k}: {v}" for k, v in option.build.items() if isinstance(v, str))
                build = build if len(build) <= BUILD_CHARS else build[:BUILD_CHARS] + "..."
                where = f"; see {option.where} build" if build else ""
                finding.detail = "; ".join([*notes, f"build it ({build}){where}" if build else "build it"])
    return findings


def plan(design: Path) -> list[Finding]:
    """What every variable ``design``'s simulators need, against this host (nothing is written)."""
    options = _options(design / "sims")
    host = Host(roots(design))
    sources = _source_findings(design, options, host)
    source_vars = {f.variable.split("/", 1)[0] for f in sources}
    return sources + _binary_findings(design, options, host, source_vars)


# ---- writing ----------------------------------------------------------------------------------


def write_env(path: Path, values: dict[str, str]) -> list[str]:
    """Set ``values`` in a ``.env`` file (replacing a line that sets the key, else appending); the changes made."""
    lines = path.read_text().splitlines() if path.is_file() else []
    changes, left = [], dict(values)
    for i, line in enumerate(lines):
        key, sep, old = line.partition("=")
        key = key.strip()
        if sep and not key.startswith("#") and key in left:
            new = left.pop(key)
            if old.strip() != new:
                lines[i] = f"{key}={new}"
                changes.append(f"~ {key}: {old.strip()} -> {new}")
    for key, new in left.items():
        lines.append(f"{key}={new}")
        changes.append(f"+ {key}={new}")
    if changes:
        path.write_text("\n".join(lines) + "\n")
    return changes


def _inside(path: Path, parents: list[Path]) -> Path | None:
    resolved = path.expanduser().resolve()
    return next((p for p in parents if resolved == p.resolve() or p.resolve() in resolved.parents), None)


def _git_run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def clone(finding: Finding, into: Path) -> str:
    """Clone a missing source into ``into`` at its pinned commit; returns the checkout path. Raises ValueError.

    The clone is lean: a partial clone (``--filter=blob:none``: file contents arrive only for what is
    checked out) whose submodules are fetched at depth 1. A submodule commit the server will not serve
    shallowly is fetched in full. The checkout must end at the pinned commit.
    """
    blocked = _inside(into, roots(finding.design, READONLY_ENV))
    if blocked is not None:
        raise ValueError(f"refusing to clone into {into}: inside {blocked} (${READONLY_ENV})")
    repo = next(a for a in finding.clone[2:] if not a.startswith("--"))
    commit = finding.clone[-1]
    target = into / Path(next(a for a in finding.clone if a.startswith("<DIR>/"))).name
    if target.exists():
        raise ValueError(f"{target} already exists")
    into.mkdir(parents=True, exist_ok=True)
    for command in (["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", repo, str(target)],
                    ["git", "-C", str(target), "checkout", "--quiet", commit]):  # fmt: skip
        proc = _git_run(command)
        if proc.returncode != 0:
            raise ValueError(f"{' '.join(command)}: {proc.stderr.strip()}")
    if (target / ".gitmodules").is_file():
        update = ["git", "-C", str(target), "submodule", "update", "--init", "--recursive", "--jobs", "8"]
        if _git_run([*update, "--depth", "1"]).returncode != 0:
            proc = _git_run(update)
            if proc.returncode != 0:
                raise ValueError(f"{' '.join(update)}: {proc.stderr.strip()}")
    head = _git_run(["git", "-C", str(target), "rev-parse", "HEAD"]).stdout.strip()
    if not head or not head.startswith(commit):
        raise ValueError(f"{target} is at {head[:12] or '?'} after checkout, not the pinned {commit}")
    return str(target)


def apply(findings: list[Finding], *, clone_into: Path | None = None) -> dict[Path, list[str]]:
    """Write every ``found`` binding (and, with ``clone_into``, every cloned source) into its design's ``.env``."""
    by_design: dict[Path, dict[str, str]] = {}
    for finding in findings:
        if finding.state == "missing" and finding.kind == "source" and clone_into is not None and finding.clone:
            finding.write, finding.state = clone(finding, clone_into), "found"
        if finding.state == "found" and finding.write:
            by_design.setdefault(finding.design, {})[finding.variable] = finding.write
    return {design: write_env(design / designs.DOTENV, values) for design, values in by_design.items()}


__all__ = ["READONLY_ENV", "SEARCH_ENV", "Finding", "apply", "clone", "normalize", "plan", "write_env"]
