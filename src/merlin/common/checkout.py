"""``merlin setup``: make a checkout ready to work in from what this host already has; ``--teardown`` undoes it.

Setup is idempotent and never creates git worktrees or clones; it prepares the checkout it runs in.
``--dry-run`` prints the plan and changes nothing.

1. **Host bindings.** The root ``.env`` and each design's ``examples/designs/<design>/.env`` are
   copied from a configured checkout of Merlin: ``$MERLIN_ENV_FROM`` (or ``--from``), else the
   nearest one around this checkout (``<ancestor>/merlin`` or ``<ancestor>/main/merlin``: the task
   checkout a sub-agent's worktree sits in, or the ``main/`` checkout beside a task; the walk up
   stops at the first directory in ``$MERLIN_ENV_CEILING``), else one under ``$MERLIN_EXT_SEARCH``.
   A copy starts with a comment naming its source. A path inside the source checkout moves to this
   one when this one has it (tracked files, its own ``.venv``); a generated file only the source
   has (extracted facts, a venv under its ``out/``) stays at the source.
   ``MERLIN_OUT_ROOT`` always moves here, so runs stay local, unless ``--share-runs``. With no
   source, the ``.env.example`` templates are copied and their empty variables listed. An existing
   ``.env`` is kept unless ``--force``.
2. **Shared cache.** A marked block at the end of the root ``.env`` sets ``MERLIN_CACHE`` to the
   source checkout's cache, with the package and model caches under it
   (:func:`merlin.common.cache.env`). The checkout reuses the source's models, weights, builds and
   simulator checkouts and has no cache of its own. A variable set outside the block wins.
3. **Python.** ``<checkout>/.venv`` (ignored by git): an editable install has to be per checkout,
   or every worktree would import whichever one installed last. With ``MERLIN_VENV`` (environment
   or ``.env``) naming a shared venv, ``.venv`` is an overlay: a stdlib venv of the same Python
   whose ``merlin-setup.pth`` puts this checkout's ``src`` first and the shared venv's
   site-packages after it, and nothing is installed. Otherwise ``uv venv`` and ``uv pip install -e
   '.[test]'`` run with ``UV_CACHE_DIR`` in the shared cache and ``UV_LINK_MODE=hardlink``, so
   every wheel is a hard link (megabytes, not gigabytes). ``uv pip`` writes no ``uv.lock``; this
   repository does not keep one. A ``.venv`` that already imports this checkout's ``merlin`` is
   left alone.
4. **Simulators.** ``merlin oot sims --check`` per shipped design; the summary names the engine
   each fidelity level would use here. A missing simulator or a pin mismatch is a warning.

The exit status is nonzero only for real errors: a source that is not a configured checkout, a
write that fails, a Python environment that cannot be made, a sims listing that crashes.

Teardown, in a worktree about to be removed. It never runs git; removing the worktree and its
branch stays with whoever created them. It deletes the checkout's ``out/`` (only when
``MERLIN_OUT_ROOT`` is inside the checkout), ``.venv``, ``tmp/``, ``.compat_lib``, the test and
lint caches and ``src/*.egg-info``. It refuses while ``out/`` holds files that are not in the
shared cache (hard links to its files), or while a live process here holds a cache lease, unless
``--force``. It then drops this checkout's leases, pins and registered entries from the cache, and
refuses outright in the checkout that holds the shared cache.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from merlin.common import cache
from merlin.common.paths import read_dotenv

FROM_ENV = "MERLIN_ENV_FROM"
VENV_ENV = "MERLIN_VENV"
SEARCH_ENV = "MERLIN_EXT_SEARCH"
CEILING_ENV = "MERLIN_ENV_CEILING"
DOTENV = ".env"
TEMPLATE = ".env.example"
DESIGNS = Path("examples/designs")
VENV = ".venv"
PTH = "merlin-setup.pth"
BEGIN = "# >>> merlin setup: shared cache (rewritten by `merlin setup`; a variable set above this block wins)"
END = "# <<< merlin setup"
#: Settings that describe the checkout itself: they always move to the new checkout.
OWN = ("MERLIN_OUT_ROOT", "MERLIN_WORK_DIR", "MERLIN_REPO_ROOT")
#: Generated directories teardown deletes besides the out root (``src/*.egg-info`` too).
GENERATED = (VENV, "tmp", ".compat_lib", ".pytest_cache", ".ruff_cache")
PROBE = "import merlin, numpy, xdsl; print(merlin.__file__)"

#: ``runner(command, env, cwd)``: runs a command and returns its completed process (output captured).
Runner = Callable[[list[str], Mapping[str, str], Path], subprocess.CompletedProcess]


def run(command: list[str], env: Mapping[str, str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, env=dict(env), cwd=cwd, capture_output=True, text=True, check=False)


def is_checkout(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "src" / "merlin" / "cli.py").is_file()


def find_root(start: Path) -> Path | None:
    """The Merlin checkout containing ``start``."""
    start = start.resolve()
    return next((p for p in (start, *start.parents) if is_checkout(p)), None)


# ---- where the settings come from ------------------------------------------------------------


def around(root: Path, environ: Mapping[str, str]) -> list[Path]:
    """The ancestors of ``root`` the nearest-checkout search looks in, nearest first: all of them, or up to and
    including the first one named in ``$MERLIN_ENV_CEILING`` (``:``-separated, like ``GIT_CEILING_DIRECTORIES``)."""
    ceilings = {Path(c).expanduser().resolve() for c in filter(None, environ.get(CEILING_ENV, "").split(os.pathsep))}
    found = []
    for ancestor in root.parents:
        found.append(ancestor)
        if ancestor.resolve() in ceilings:
            break
    return found


def candidates(root: Path, environ: Mapping[str, str], given: Path | None = None) -> list[Path]:
    """Checkouts to copy ``.env`` files from, in order: ``given``/``$MERLIN_ENV_FROM`` alone, else the
    checkouts around ``root`` (nearest first, no higher than ``$MERLIN_ENV_CEILING``), then those under
    ``$MERLIN_EXT_SEARCH``."""
    explicit = given or (Path(environ[FROM_ENV]) if environ.get(FROM_ENV) else None)
    if explicit is not None:
        explicit = explicit.expanduser()
        return [explicit.parent if explicit.name == DOTENV else explicit]
    names = dict.fromkeys((root.name, "merlin"))
    found = [a / sub / n for a in around(root, environ) for sub in ("", "main") for n in names]
    for entry in filter(None, environ.get(SEARCH_ENV, "").split(os.pathsep)):
        found += [Path(entry) / n for n in names] + [Path(entry)]
    return found


def find_source(root: Path, environ: Mapping[str, str], given: Path | None = None) -> Path | None:
    """The first candidate that is another Merlin checkout with a root ``.env``."""
    for path in candidates(root, environ, given):
        if path.resolve() != root.resolve() and is_checkout(path) and (path / DOTENV).is_file():
            return path
    return None


def _inside(path: Path, base: Path) -> bool:
    return path == base or base in path.parents


def rebase(key: str, value: str, source: Path, root: Path, *, share_runs: bool = False) -> tuple[str, int, int]:
    """``value`` with paths inside ``source`` moved to ``root`` where ``root`` has them; (value, moved, kept).

    ``value`` may be a ``:``-separated list. :data:`OWN` settings always move (``MERLIN_OUT_ROOT``
    stays with ``share_runs``). Any other path moves when ``root`` has it or ``source`` does not
    either (the next step creates it); otherwise it stays at the source, which built it.
    """
    bases = list(dict.fromkeys((source, source.resolve())))
    parts, moved, kept = [], 0, 0
    for part in value.split(os.pathsep):
        path = Path(part)
        base = next((b for b in bases if path.is_absolute() and _inside(path, b)), None)
        if base is None:
            parts.append(part)
            continue
        here = root / path.relative_to(base)
        own = key in OWN and not (share_runs and key == "MERLIN_OUT_ROOT")
        if own or (key not in OWN and (here.exists() or not path.exists())):
            parts.append(str(here))
            moved += 1
        else:
            parts.append(part)
            kept += 1
    return os.pathsep.join(parts), moved, kept


def _split(line: str) -> tuple[str, str] | None:
    text = line.strip()
    if not text or text.startswith("#") or "=" not in text:
        return None
    key, _, value = text.partition("=")
    return key.strip(), value.strip().strip('"').strip("'")


def without_block(text: str) -> str:
    """``text`` without the shared-cache block."""
    out, inside = [], False
    for line in text.splitlines():
        if line.strip() == BEGIN:
            inside = True
        elif inside and line.strip() == END:
            inside = False
        elif not inside:
            out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n" if out else ""


def parse(text: str) -> dict[str, str]:
    """The ``KEY=VALUE`` lines of ``.env`` text, parsed as :func:`merlin.common.paths.read_dotenv` does."""
    return dict(found for line in text.splitlines() if (found := _split(line)))


def copied(source_file: Path, source: Path, root: Path, *, share_runs: bool = False) -> tuple[str, int, int]:
    """The text of ``source_file`` for ``root`` (:func:`rebase` on every value, a header naming it, no cache
    block); with the number of paths moved here and kept at the source."""
    lines, moved, kept = [], 0, 0
    for line in without_block(source_file.read_text(encoding="utf-8")).splitlines():
        found = _split(line)
        if found:
            key, value = found
            new, m, k = rebase(key, value, source, root, share_runs=share_runs)
            moved, kept = moved + m, kept + k
            if new != value:
                line = f"{key}={new}"
        lines.append(line)
    stamp = datetime.date.today().isoformat()
    header = (f"# Copied by `merlin setup` from {source_file} on {stamp}.\n# Paths inside {source} point into this "
              "checkout where it has them; generated files only that one has stay there.\n")  # fmt: skip
    return header + "\n".join(lines) + "\n", moved, kept


def templated(template: Path) -> str:
    return f"# Created by `merlin setup` from {template.name}: fill in the empty variables.\n" + template.read_text(
        encoding="utf-8")


def unset(text: str) -> list[str]:
    """Variables the text names with an empty value."""
    return [k for k, v in parse(text).items() if not v]


def source_cache(source: Path) -> Path:
    """The cache ``source`` uses: its ``MERLIN_CACHE``, else ``<its out root>/cached``."""
    values = read_dotenv(source / DOTENV)
    if values.get(cache.ROOT_ENV) or values.get("MERLIN_OUT_ROOT"):
        return cache.root(values.get)
    return source / "out" / "cached"


def cache_block(text: str, cache_root: Path, environ: Mapping[str, str]) -> str:
    """``text`` with its shared-cache block (re)written: :func:`merlin.common.cache.env` for ``cache_root``,
    less what ``text`` already sets outside the block."""
    body = without_block(text)
    outside = parse(body)
    fallback = {cache.ROOT_ENV: str(cache_root)}

    def lookup(key: str) -> str | None:
        return environ.get(key) or outside.get(key) or fallback.get(key)

    wanted = {k: v for k, v in cache.env(lookup).items() if k not in outside}
    if not wanted:
        return body
    block = "\n".join([BEGIN, *(f"{k}={v}" for k, v in wanted.items()), END])
    return f"{body}\n{block}\n" if body else f"{block}\n"


# ---- the plan --------------------------------------------------------------------------------


@dataclass
class Plan:
    root: Path
    source: Path | None = None
    cache: Path | None = None
    #: (verb, what, detail, apply or None); a step without ``apply`` changes nothing.
    steps: list[tuple[str, str, str, Callable[[], None] | None]] = field(default_factory=list)
    #: File -> the text it will hold (the sims check of a dry run reads these).
    texts: dict[Path, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    todo: dict[Path, list[str]] = field(default_factory=dict)

    def step(self, verb: str, what: Path | str, detail: str = "", apply: Callable[[], None] | None = None) -> None:
        shown = what.relative_to(self.root) if isinstance(what, Path) and _inside(what, self.root) else what
        self.steps.append((verb, str(shown), detail, apply))


def _write(path: Path, text: str, mode: int | None) -> Callable[[], None]:
    def apply() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.setup-{os.getpid()}")
        partial.write_text(text, encoding="utf-8")
        if mode is not None:
            partial.chmod(mode)
        partial.replace(path)

    return apply


def _bindings(plan: Plan, dest: Path, source_file: Path | None, template: Path | None, *, force: bool,
              share_runs: bool) -> str | None:  # fmt: skip
    """Plan one ``.env``: keep, copy from the source, or create from the template; the text it will hold."""
    if dest.is_file() and not force:
        plan.step("keep", dest, "exists (--force replaces it)")
        return dest.read_text(encoding="utf-8")
    if source_file is not None and source_file.is_file():
        assert plan.source is not None
        text, moved, kept = copied(source_file, plan.source, plan.root, share_runs=share_runs)
        mode = source_file.stat().st_mode & 0o777
        counts = [f"{moved} path(s) moved here"] * bool(moved) + [f"{kept} kept at the source"] * bool(kept)
        detail = f"copied from {source_file}" + (f" ({', '.join(counts)})" if counts else "")
    elif template is not None and template.is_file():
        text, mode, detail = templated(template), None, f"created from {template.name}"
    else:
        return None
    plan.step("write", dest, detail, _write(dest, text, mode))
    return text


def _device(path: Path) -> int | None:
    for p in (path, *path.parents):
        if p.exists():
            return p.stat().st_dev
    return None


def plan_bindings(plan: Plan, environ: Mapping[str, str], *, force: bool, share_runs: bool) -> None:
    root, source = plan.root, plan.source
    dest = root / DOTENV
    text = _bindings(plan, dest, source / DOTENV if source else None, root / TEMPLATE, force=force,
                     share_runs=share_runs) or ""  # fmt: skip
    for design in designs(root):
        file = design / DOTENV
        found = _bindings(plan, file, source / DESIGNS / design.name / DOTENV if source else None,
                          design / TEMPLATE, force=force, share_runs=share_runs)  # fmt: skip
        if found is not None:
            plan.texts[file] = found
            if missing := unset(found):
                plan.todo[file] = missing
    outside = parse(without_block(text))
    if environ.get(cache.ROOT_ENV) or outside.get(cache.ROOT_ENV):
        plan.cache = Path(environ.get(cache.ROOT_ENV) or outside[cache.ROOT_ENV]).expanduser()
    elif source is not None:
        plan.cache = source_cache(source)
    else:
        plan.cache = Path(outside.get("MERLIN_OUT_ROOT") or root / "out") / "cached"
    new = cache_block(text, plan.cache, environ)
    if new != text:
        written = list(parse(new[new.index(BEGIN):])) if BEGIN in new else []
        mode = dest.stat().st_mode & 0o777 if dest.is_file() else 0o600
        plan.step("write", dest, "shared-cache block: " + ", ".join(written), _write(dest, new, mode))
    plan.texts[dest] = new
    if missing := unset(new):
        plan.todo[dest] = missing
    runs = Path(parse(without_block(new)).get("MERLIN_OUT_ROOT") or root / "out")
    if _device(plan.cache) is not None and _device(runs) not in (None, _device(plan.cache)):
        plan.warnings.append(f"the cache {plan.cache} and the runs {runs} are on different filesystems: runs "
                             "copy cached files instead of hard-linking them")  # fmt: skip


def designs(root: Path) -> list[Path]:
    """The shipped designs: directories under ``examples/designs`` with a ``spec/`` or a ``.env.example``."""
    base = root / DESIGNS
    return sorted(p for p in base.iterdir() if (p / "spec").is_dir() or (p / TEMPLATE).is_file()) \
        if base.is_dir() else []  # fmt: skip


def _setting(plan: Plan, environ: Mapping[str, str], key: str) -> str | None:
    """A root setting as the checkout will resolve it: the environment, then the planned root ``.env``."""
    return environ.get(key) or parse(plan.texts.get(plan.root / DOTENV, "")).get(key) or None


def plan_python(plan: Plan, environ: Mapping[str, str], runner: Runner, which: Callable[[str], str | None], *,
                force: bool) -> None:  # fmt: skip
    root = plan.root
    venv = root / VENV
    python = venv / "bin" / "python"
    exists = venv.exists()
    if python.exists():
        probe = runner([str(python), "-c", PROBE], environ, root)
        here = Path(probe.stdout.strip() or "/").resolve() if probe.returncode == 0 else None
        if here is not None and _inside(here, (root / "src").resolve()):
            plan.step("ready", venv, f"imports merlin from this checkout ({python})")
            return
        if not force:
            plan.errors.append(f"{venv} exists but does not import this checkout's merlin with numpy and xdsl: "
                               "rerun with --force to recreate it")  # fmt: skip
            return
    elif exists and not force:
        plan.errors.append(f"{venv} exists without bin/python: rerun with --force to recreate it")
        return
    shared = _setting(plan, environ, VENV_ENV)
    if shared:
        _overlay(plan, Path(shared).expanduser(), environ, runner, recreate=exists)
        return
    uv = environ.get("MERLIN_UV") or which("uv")
    if not uv:
        plan.errors.append(f"no Python environment: set {VENV_ENV} to a venv with Merlin's dependencies, or "
                           "install uv")  # fmt: skip
        return
    shared_cache = cache.env(lambda k: _setting(plan, environ, k) or {cache.ROOT_ENV: str(plan.cache)}.get(k))
    env = {**environ, "UV_CACHE_DIR": shared_cache["UV_CACHE_DIR"], "UV_LINK_MODE": shared_cache["UV_LINK_MODE"]}
    commands = [[uv, "venv", *(["--clear"] if exists else []), str(venv)],
                [uv, "pip", "install", "--python", str(python), "-e", f"{root}[test]"]]  # fmt: skip
    if _device(Path(env["UV_CACHE_DIR"])) not in (None, _device(root)):
        plan.warnings.append(f"UV_CACHE_DIR={env['UV_CACHE_DIR']} is on another filesystem than {root}: uv "
                             "copies every wheel")  # fmt: skip

    def apply() -> None:
        for command in commands:
            _check(runner(command, env, root), command)

    shown = "; ".join(" ".join(c) for c in commands)
    plan.step("python", venv, f"UV_CACHE_DIR={env['UV_CACHE_DIR']} UV_LINK_MODE={env['UV_LINK_MODE']}: {shown}",
              apply)  # fmt: skip


SITE = "import json, sysconfig; print(json.dumps(sorted({sysconfig.get_path('purelib'), sysconfig.get_path('platlib')})))"


def _overlay(plan: Plan, shared: Path, environ: Mapping[str, str], runner: Runner, *, recreate: bool) -> None:
    """``.venv`` as a stdlib venv of the shared venv's Python that reads this checkout's ``src`` first, then the
    shared venv's site-packages; nothing is installed."""
    root, venv = plan.root, plan.root / VENV
    base = shared / "bin" / "python"
    if not base.exists():
        plan.errors.append(f"{VENV_ENV}={shared} has no bin/python")
        return
    command = [str(base), "-m", "venv", "--without-pip", *(["--clear"] if recreate else []), str(venv)]

    def apply() -> None:
        found = _check(runner([str(base), "-c", SITE], environ, root), [str(base), "-c", "<site-packages>"])
        _check(runner(command, environ, root), command)
        python = venv / "bin" / "python"
        mine = _check(runner([str(python), "-c", SITE], environ, root), [str(python), "-c", "<site-packages>"])
        site = Path(json.loads(mine)[0])
        site.mkdir(parents=True, exist_ok=True)
        lines = [str(root / "src"), *json.loads(found)]
        (site / PTH).write_text("\n".join(dict.fromkeys(lines)) + "\n")
        script = venv / "bin" / "merlin"
        script.write_text(f"#!{python}\nimport sys\n\nfrom merlin.cli import main\n\nsys.exit(main())\n")
        script.chmod(0o755)

    plan.step("python", venv, f"overlay on {VENV_ENV}={shared} (nothing installed): {' '.join(command)}; "
              f"{PTH} -> {root / 'src'} + the shared site-packages", apply)  # fmt: skip


def _check(result: subprocess.CompletedProcess, command: list[str]) -> str:
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout or "").strip().splitlines()[-15:])
        raise RuntimeError(f"`{' '.join(command)}` exited {result.returncode}:\n{tail}")
    return result.stdout or ""


def plan(root: Path, *, environ: Mapping[str, str] | None = None, runner: Runner = run,
         which: Callable[[str], str | None] = shutil.which, given: Path | None = None, force: bool = False,
         share_runs: bool = False) -> Plan:  # fmt: skip
    """What setup does in ``root``; nothing changes until :func:`apply`."""
    environ = dict(os.environ if environ is None else environ)
    result = Plan(root=root.resolve())
    result.source = find_source(result.root, environ, given)
    if result.source is None and (given or environ.get(FROM_ENV)):
        result.errors.append(f"{given or environ[FROM_ENV]} is not another Merlin checkout with a root .env")
        return result
    plan_bindings(result, environ, force=force, share_runs=share_runs)
    plan_python(result, environ, runner, which, force=force)
    return result


def apply(result: Plan) -> list[str]:
    """Run every step that changes something; the errors (a failed step stops the rest)."""
    for verb, what, _, step in result.steps:
        if step is None:
            continue
        try:
            step()
        except (OSError, RuntimeError) as exc:
            return [f"{verb} {what}: {exc}"]
    return []


# ---- simulators ------------------------------------------------------------------------------


@dataclass
class Sims:
    design: str
    #: fidelity -> the engine a run would choose here, or None.
    chosen: dict[str, str | None] = field(default_factory=dict)
    declared: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def check_sims(result: Plan, environ: Mapping[str, str], runner: Runner, *, projected: bool) -> list[Sims]:
    """``merlin oot sims --check --json`` for each shipped design, run from this checkout's sources with its
    ``.venv`` Python (before there is one, this interpreter).

    ``projected`` (a dry run) gives the listing the ``.env`` values the plan would write, so it shows
    what would be usable after setup.
    """
    root = result.root
    venv = root / VENV / "bin" / "python"
    python = str(venv) if venv.exists() else sys.executable
    found = []
    for design in designs(root):
        env = dict(environ)
        if projected:
            for file in (root / DOTENV, design / DOTENV):
                for key, value in parse(result.texts.get(file, "")).items():
                    if value and not env.get(key):
                        env[key] = value
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root / "src"), environ.get("PYTHONPATH"))))
        command = [python, "-m", "merlin.cli", "oot", "sims", "--json", "--check", "--design", str(design)]
        listing = Sims(design.name)
        done = runner(command, env, root)
        try:
            rows = json.loads(done.stdout)["options"] if done.returncode in (0, 1) else None
        except (ValueError, KeyError, TypeError):
            rows = None
        if rows is None:
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
            listing.error = f"`merlin oot sims --check --design {design}` exited {done.returncode}: {tail[0]}"
            found.append(listing)
            continue
        for fidelity in dict.fromkeys(r["fidelity"] for r in rows):  # the listing's order: lowest level first
            here = [r for r in rows if r["fidelity"] == fidelity]
            listing.declared[fidelity] = len(here)
            listing.chosen[fidelity] = next((r["engine"] for r in here if r["chosen"]), None)
        for r in rows:
            if r["available"] and r["pin"] == "mismatch":
                listing.warnings.append(f"{design.name} {r['engine']}: differs from its pin: "
                                        + "; ".join(r["reasons"][:2]))  # fmt: skip
        found.append(listing)
    return found


# ---- teardown --------------------------------------------------------------------------------


@dataclass
class Teardown:
    root: Path
    cache: Path
    #: (path, bytes deleting it frees, bytes shared with other links)
    targets: list[tuple[Path, int, int]] = field(default_factory=list)
    #: files under the out root that are not in the shared cache: (path, bytes)
    unique: list[tuple[Path, int]] = field(default_factory=list)
    live: list[str] = field(default_factory=list)
    leases: list[Path] = field(default_factory=list)
    pins: list[str] = field(default_factory=list)
    registered: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _sizes(path: Path) -> tuple[int, int]:
    """(bytes deleting ``path`` frees, bytes of files that have other links and so stay)."""
    freed = shared = 0
    files = [path] if not path.is_dir() or path.is_symlink() else cache._files(path)
    for item in files:
        try:
            info = item.lstat()
        except OSError:
            continue
        if info.st_nlink > 1 and not item.is_symlink():
            shared += info.st_blocks * 512
        else:
            freed += info.st_blocks * 512
    return freed, shared


def _inodes(base: Path) -> set[tuple[int, int]]:
    """Every regular file of the cache's objects and entries (registered trees are symlinks, not followed; the
    tool areas, uv's above all, are not Merlin's and are skipped)."""
    found = set()
    for name in ("objects", *cache.ENTRY_AREAS):
        for item in cache._files(base / name) if (base / name).is_dir() else ():
            try:
                info = item.lstat()
            except OSError:
                continue
            if not item.is_symlink():
                found.add((info.st_dev, info.st_ino))
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def plan_teardown(root: Path, *, environ: Mapping[str, str] | None = None) -> Teardown:
    environ = dict(os.environ if environ is None else environ)
    root = root.resolve()
    values = read_dotenv(root / DOTENV)

    def lookup(key: str) -> str | None:
        return environ.get(key) or values.get(key)

    out = Path(lookup("MERLIN_OUT_ROOT") or root / "out").expanduser().resolve()
    base = cache.root(lookup) if lookup(cache.ROOT_ENV) or lookup("MERLIN_OUT_ROOT") else root / "out" / "cached"
    result = Teardown(root=root, cache=base.expanduser().resolve())
    if _inside(result.cache, root):
        result.errors.append(f"this checkout holds the shared cache ({result.cache}): teardown is for checkouts "
                             "that share another's")  # fmt: skip
        return result
    paths = [*(root / name for name in GENERATED), *sorted(root.glob("src/*.egg-info"))]
    if _inside(out, root):
        paths.insert(0, out)
    elif out.exists():
        result.notes.append(f"MERLIN_OUT_ROOT={out} is outside this checkout (shared runs): kept")
    for path in paths:
        if path.exists() or path.is_symlink():
            result.targets.append((path, *_sizes(path)))
    if _inside(out, root) and out.is_dir():
        cached = None
        for item in cache._files(out):
            info = item.lstat()
            if item.is_symlink():
                continue
            if info.st_nlink > 1:
                cached = _inodes(result.cache) if cached is None else cached
                if (info.st_dev, info.st_ino) in cached:
                    continue
            result.unique.append((item, info.st_blocks * 512))
    leases = result.cache / "leases"
    for record in sorted(leases.glob("*.json")) if leases.is_dir() else []:
        try:
            data = json.loads(record.read_text())
            held = [Path(p) for p in data.get("paths", ())]
        except (OSError, ValueError, AttributeError):
            continue
        if any(_inside(p, root) for p in held):
            result.leases.append(record)
            if _alive(int(data.get("pid", 0) or 0)):
                result.live.append(f"pid {data.get('pid')} ({data.get('holder', '?')}) holds {record.name}")
    try:
        result.pins = [p for p in json.loads((result.cache / "pins.json").read_text()) if _inside(Path(p), root)]
    except (OSError, ValueError):
        pass
    for name in cache.ENTRY_AREAS:
        area = result.cache / name
        for link in sorted(area.iterdir()) if area.is_dir() else []:
            if link.is_symlink() and _inside(Path(os.readlink(link)), root):
                result.registered.append(link)
    return result


def apply_teardown(result: Teardown) -> list[str]:
    errors = []
    for path, _, _ in result.targets:
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                cache.remove(path)
        except OSError as exc:
            errors.append(f"delete {path}: {exc}")
    for record in result.leases:
        record.unlink(missing_ok=True)
    if result.pins:
        pins = result.cache / "pins.json"
        kept = [p for p in json.loads(pins.read_text()) if p not in result.pins]
        pins.write_text(json.dumps(sorted(kept), indent=1))
    for link in result.registered:
        cache.remove(link)  # the symlink and its record; never the tree it points to
    return errors


# ---- the command -----------------------------------------------------------------------------


def _human(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if abs(n) < 1024 or unit == "T":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n}"


def setup(root: Path, *, dry_run: bool = False, force: bool = False, share_runs: bool = False,
          given: Path | None = None, environ: Mapping[str, str] | None = None, runner: Runner = run,
          which: Callable[[str], str | None] = shutil.which, out=None) -> int:  # fmt: skip
    """Plan, apply (unless ``dry_run``), check the simulators and print the outcome; the exit status."""
    out = out or sys.stdout
    environ = dict(os.environ if environ is None else environ)
    result = plan(root, environ=environ, runner=runner, which=which, given=given, force=force,
                  share_runs=share_runs)  # fmt: skip
    say = lambda text="": print(text, file=out)
    say(f"merlin setup{' --dry-run' if dry_run else ''}: {result.root}")
    say(f"  source: {result.source or 'none found (templates)'}")
    if result.cache is not None:
        shared = f" (shared with {result.source})" if result.source and not _inside(result.cache, result.root) else ""
        say(f"  cache:  {result.cache}{shared}")
    for verb, what, detail, _ in result.steps:
        say(f"  {verb:<7} {what}" + (f": {detail}" if detail else ""))
    errors = list(result.errors)
    if not dry_run and not errors:
        errors += apply(result)
    if not errors:
        say("simulators (merlin oot sims --check" + (", with the values above)" if dry_run else ")") + ":")
        for listing in check_sims(result, environ, runner, projected=dry_run):
            if listing.error:  # in a dry run there may be no Python with Merlin's dependencies yet
                (result.warnings if dry_run else errors).append(listing.error)
                continue
            levels = [f"{f} {listing.chosen[f] or '-'}" for f in listing.declared]
            say(f"  {listing.design:<11} " + ("; ".join(levels) if levels else "no simulator declared"))
            result.warnings += listing.warnings
            if listing.declared and not any(listing.chosen.values()):
                result.warnings.append(f"{listing.design}: no simulator is usable here")
    for file, names in result.todo.items():
        result.warnings.append(f"{file.relative_to(result.root)} leaves unset: {', '.join(names)} (fill in, or run "
                               "`merlin oot sims --setup`)")  # fmt: skip
    for text in result.warnings:
        say(f"warning: {text}")
    for text in errors:
        say(f"error: {text}")
    if dry_run:
        say("(dry run: nothing written)")
    return 1 if errors else 0


def teardown(root: Path, *, dry_run: bool = False, force: bool = False, environ: Mapping[str, str] | None = None,
             out=None) -> int:  # fmt: skip
    out = out or sys.stdout
    say = lambda text="": print(text, file=out)
    result = plan_teardown(root, environ=environ)
    say(f"merlin setup --teardown{' --dry-run' if dry_run else ''}: {result.root}")
    say(f"  cache: {result.cache}")
    for text in result.errors:
        say(f"error: {text}")
    if result.errors:
        return 1
    verb = "would free" if dry_run else "frees"
    for path, freed, shared in result.targets:
        extra = f" ({_human(shared)} more is hard-linked elsewhere and stays)" if shared else ""
        say(f"  delete  {path.relative_to(result.root)}: {verb} {_human(freed)}{extra}")
    say(f"  total: {verb} {_human(sum(t[1] for t in result.targets))}")
    for record in result.leases:
        say(f"  release lease {record}")
    for pin in result.pins:
        say(f"  unpin   {pin}")
    for link in result.registered:
        say(f"  unregister {link}")
    for note in result.notes:
        say(f"  note: {note}")
    blocked = []
    if result.unique:
        size = sum(n for _, n in result.unique)
        blocked.append(f"{len(result.unique)} file(s), {_human(size)}, under the out root are not in the shared "
                       "cache; keep what matters (`merlin cache put`, or copy it out), or pass --force")  # fmt: skip
        for path, n in sorted(result.unique, key=lambda row: -row[1])[:10]:
            say(f"  not cached: {path.relative_to(result.root)} ({_human(n)})")
    if result.live:
        blocked.append("a live process in this checkout holds cache leases: " + "; ".join(result.live))
    if blocked and not force:
        for text in blocked:
            say(f"{'would refuse' if dry_run else 'error'}: {text}")
        if dry_run:
            say("(dry run: nothing deleted)")
        return 1
    if dry_run:
        say("(dry run: nothing deleted)")
        return 0
    errors = apply_teardown(result)
    for text in errors:
        say(f"error: {text}")
    return 1 if errors else 0


def _command(args) -> int:
    root = (args.root.resolve() if args.root else None) or find_root(Path.cwd())
    if root is None or not is_checkout(root):
        print(f"error: {args.root or Path.cwd()} is not inside a Merlin checkout (pass --root)", file=sys.stderr)
        return 2
    if args.teardown:
        return teardown(root, dry_run=args.dry_run, force=args.force)
    return setup(root, dry_run=args.dry_run, force=args.force, share_runs=args.share_runs, given=args.source)


def configure(parser) -> None:
    parser.description = ("Make this checkout ready to work in from what the host already has: .env files, the "
                          "shared cache, a Python environment, a simulator check. Idempotent.")  # fmt: skip
    parser.add_argument("--root", type=Path, help="the checkout (default: the one containing the current directory)")
    parser.add_argument("--from", dest="source", type=Path, metavar="CHECKOUT",
                        help=f"copy .env files from this checkout (default: ${FROM_ENV}, else the nearest configured "
                             f"checkout around this one, up to ${CEILING_ENV}, else one under "
                             f"${SEARCH_ENV})")  # fmt: skip
    parser.add_argument("--dry-run", action="store_true", help="print the plan; change nothing")
    parser.add_argument("--force", action="store_true",
                        help="replace existing .env files and a broken .venv; with --teardown, delete files that are "
                             "not in the shared cache")  # fmt: skip
    parser.add_argument("--share-runs", action="store_true",
                        help="keep the source's MERLIN_OUT_ROOT (default: runs stay in this checkout's out/)")
    parser.add_argument("--teardown", action="store_true",
                        help="before removing this worktree: delete its out/, .venv and build directories and release "
                             "its cache leases (never runs git)")  # fmt: skip
    parser.set_defaults(func=_command)


def main(argv: list[str] | None = None) -> int:
    """``python -m merlin.common.checkout``: the same command, with the standard library alone (before there is
    a Python with Merlin's dependencies; ``merlin`` itself imports every command group)."""
    import argparse

    parser = argparse.ArgumentParser(prog="merlin setup")
    configure(parser)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BEGIN", "CEILING_ENV", "END", "FROM_ENV", "VENV_ENV", "Plan", "Teardown", "apply", "apply_teardown",
           "around", "cache_block", "candidates", "check_sims", "copied", "find_root", "find_source", "plan",
           "plan_teardown", "rebase", "setup", "teardown"]
