"""``merlin setup``: .env copies and templates, the shared-cache block, the Python step, the sims summary,
dry runs and teardown (merlin.common.checkout). No network and no real uv: commands go to a fake runner."""

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from merlin.common import cache, checkout


def _checkout(path: Path, designs=("alpha", "beta")) -> Path:
    (path / "src" / "merlin").mkdir(parents=True)
    (path / "src" / "merlin" / "cli.py").write_text("")
    (path / "pyproject.toml").write_text("[project]\nname = 'merlin'\n")
    (path / ".env.example").write_text("# root template\nMERLIN_EXT_CHIPYARD=\nMERLIN_VENV=\n")
    (path / "tracked.yaml").write_text("x: 1\n")
    for name in designs:
        design = path / "examples" / "designs" / name
        (design / "spec").mkdir(parents=True)
        (design / ".env.example").write_text(f"# {name}\nMERLIN_EXT_{name.upper()}=\nMERLIN_FLAG=1\n")
    return path


@pytest.fixture
def task(tmp_path):
    """A configured task checkout and a fresh worktree inside it, as sub-agents get them."""
    source = _checkout(tmp_path / "task" / "merlin")
    (source / "out" / "tools").mkdir(parents=True)
    (source / "out" / "tools" / "facts.json").write_text("{}")
    (source / ".env").write_text(
        "# the host\n"
        f"MERLIN_OUT_ROOT={source}/out\n"
        f"MERLIN_EXT_CHIPYARD={tmp_path}/hw/chipyard\n"
        f"MERLIN_TARGET_CONTRACT={source}/tracked.yaml\n"
        f"MERLIN_FACTS={source}/out/tools/facts.json\n"
        f"MERLIN_EXPERIMENT_PYTHON={source}/.venv/bin/python\n"
        f"MERLIN_EXT_SEARCH={tmp_path}/hw:{source}/out/tools\n"
    )
    (source / ".env").chmod(0o600)
    (source / "examples/designs/alpha/.env").write_text(f"MERLIN_EXT_ALPHA={tmp_path}/hw/alpha\n")
    dest = _checkout(tmp_path / "task" / ".sub" / "agent-1" / "merlin")
    return source, dest


class Runner:
    """Records commands; answers the probe, venv, site-packages and sims listing like the real tools."""

    def __init__(self, rows=None, probe=None, sims_rc=0):
        self.commands, self.envs = [], []
        self.rows = rows if rows is not None else [
            {"design": "alpha", "fidelity": "functional", "engine": "spike", "available": True, "chosen": True,
             "pin": "match", "reasons": []},
            {"design": "alpha", "fidelity": "cycle-accurate", "engine": "verilator", "available": False,
             "chosen": False, "pin": "absent", "reasons": []},
        ]
        self.probe, self.sims_rc = probe, sims_rc

    def __call__(self, command, env, cwd):
        self.commands.append(command)
        self.envs.append(dict(env))
        done = lambda out="", rc=0: subprocess.CompletedProcess(command, rc, out, "")
        if command[-2:] == ["-c", checkout.PROBE]:
            return done(self.probe or "", 0 if self.probe else 1)
        if command[-2:] == ["-c", checkout.SITE]:
            prefix = Path(command[0]).parent.parent
            return done(json.dumps([str(prefix / "lib" / "site-packages")]))
        if "venv" in command:
            venv = Path(command[-1])
            (venv / "bin").mkdir(parents=True, exist_ok=True)
            (venv / "bin" / "python").write_text("")
            return done()
        if "oot" in command:
            return done(json.dumps({"options": self.rows, "undeclared": []}), self.sims_rc)
        return done()

    def ran(self, word):
        return [c for c in self.commands if word in c]


@pytest.fixture(autouse=True)
def _ceiling(tmp_path, monkeypatch):
    """The search for a source stops at the test's own directory, wherever pytest puts it (a task checkout
    around the temporary directory would otherwise be found)."""
    monkeypatch.setenv(checkout.CEILING_ENV, str(tmp_path))


def _env(**extra):
    return {"PATH": os.environ.get("PATH", ""), checkout.CEILING_ENV: os.environ[checkout.CEILING_ENV], **extra}


def _setup(dest, runner, **options):
    out = io.StringIO()
    status = checkout.setup(dest, environ=options.pop("environ", _env()), runner=runner,
                            which=options.pop("which", lambda name: "/bin/uv"), out=out, **options)
    return status, out.getvalue()


def test_the_source_is_the_nearest_configured_checkout_around_a_worktree(task, tmp_path):
    source, dest = task
    assert checkout.find_source(dest, _env()) == source
    other = _checkout(tmp_path / "elsewhere")
    (other / ".env").write_text("A=1\n")
    assert checkout.find_source(dest, _env(MERLIN_ENV_FROM=str(other / ".env"))) == other
    top = _checkout(tmp_path / "tasks" / "t" / "merlin")
    assert checkout.find_source(top, _env()) is None
    assert checkout.find_source(top, _env(MERLIN_EXT_SEARCH=str(tmp_path / "elsewhere"))) == other
    main = _checkout(tmp_path / "main" / "merlin")
    (main / ".env").write_text("A=1\n")
    assert checkout.find_source(top, _env()) == main  # the main/ checkout beside the tasks
    assert checkout.find_source(top, _env(MERLIN_ENV_CEILING=str(tmp_path / "tasks"))) is None  # main/ is above


def test_rebase_moves_the_checkouts_own_paths_and_keeps_what_only_the_source_built(task):
    source, dest = task
    assert checkout.rebase("MERLIN_OUT_ROOT", f"{source}/out", source, dest) == (f"{dest}/out", 1, 0)
    assert checkout.rebase("MERLIN_OUT_ROOT", f"{source}/out", source, dest, share_runs=True)[0] == f"{source}/out"
    assert checkout.rebase("X", f"{source}/tracked.yaml", source, dest)[0] == f"{dest}/tracked.yaml"
    assert checkout.rebase("X", f"{source}/out/tools/facts.json", source, dest) == (
        f"{source}/out/tools/facts.json", 0, 1)
    assert checkout.rebase("X", f"{source}/.venv/bin/python", source, dest)[0] == f"{dest}/.venv/bin/python"
    assert checkout.rebase("X", f"/hw:{source}/tracked.yaml", source, dest)[0] == f"/hw:{dest}/tracked.yaml"
    assert checkout.rebase("X", "relative/path", source, dest)[0] == "relative/path"


def test_setup_copies_the_env_files_and_shares_the_source_cache(task):
    source, dest = task
    runner = Runner()
    status, text = _setup(dest, runner)
    assert status == 0, text
    root = (dest / ".env").read_text()
    assert root.startswith(f"# Copied by `merlin setup` from {source / '.env'}")
    values = checkout.parse(root)
    assert values["MERLIN_OUT_ROOT"] == f"{dest}/out"  # runs stay local
    assert values["MERLIN_TARGET_CONTRACT"] == f"{dest}/tracked.yaml"
    assert values["MERLIN_FACTS"] == f"{source}/out/tools/facts.json"
    assert values[cache.ROOT_ENV] == f"{source}/out/cached"  # no cache of its own
    assert values["UV_CACHE_DIR"] == f"{source}/out/cached/uv" and values["UV_LINK_MODE"] == "hardlink"
    assert (dest / ".env").stat().st_mode & 0o777 == 0o600
    alpha = (dest / "examples/designs/alpha/.env").read_text()
    assert "Copied by `merlin setup`" in alpha and checkout.parse(alpha)["MERLIN_EXT_ALPHA"].endswith("hw/alpha")
    beta = (dest / "examples/designs/beta/.env").read_text()  # the source has none: the template
    assert "from .env.example" in beta and "examples/designs/beta/.env leaves unset: MERLIN_EXT_BETA" in text
    assert "alpha       functional spike; cycle-accurate -" in text
    # Idempotent: a second run writes nothing and the block appears once.
    again = checkout.plan(dest, environ=_env(), runner=Runner(probe=str(dest / "src/merlin/__init__.py")))
    assert [s for s in again.steps if s[0] == "write"] == []
    assert (dest / ".env").read_text().count(checkout.BEGIN) == 1


def test_existing_env_files_are_kept_without_force_and_settings_outside_the_block_win(task):
    source, dest = task
    (dest / ".env").write_text("MERLIN_CACHE=/mine\nHF_HOME=/models\n")
    status, text = _setup(dest, Runner())
    assert status == 0
    root = (dest / ".env").read_text()
    assert root.startswith("MERLIN_CACHE=/mine\nHF_HOME=/models\n")
    block = checkout.parse(root[root.index(checkout.BEGIN):])
    assert "MERLIN_CACHE" not in block and "HF_HOME" not in block and block["UV_CACHE_DIR"] == "/mine/uv"
    assert "keep    .env: exists" in text
    _setup(dest, Runner(), force=True)
    assert checkout.parse((dest / ".env").read_text())["MERLIN_CACHE"] == f"{source}/out/cached"


def test_without_a_source_the_templates_are_copied_and_the_gaps_listed(tmp_path):
    dest = _checkout(tmp_path / "lone" / "merlin")
    status, text = _setup(dest, Runner())
    assert status == 0
    assert "source: none found" in text
    assert checkout.parse((dest / ".env").read_text())[cache.ROOT_ENV] == f"{dest.resolve()}/out/cached"
    assert ".env leaves unset: MERLIN_EXT_CHIPYARD, MERLIN_VENV" in text
    assert "MERLIN_FLAG=1" in (dest / "examples/designs/alpha/.env").read_text()


def test_dry_run_changes_nothing_and_projects_the_planned_values_into_the_sims_check(task):
    source, dest = task
    runner = Runner()
    status, text = _setup(dest, runner, dry_run=True)
    assert status == 0 and "(dry run: nothing written)" in text
    assert not (dest / ".env").exists() and not (dest / "examples/designs/alpha/.env").exists()
    assert not (dest / ".venv").exists() and not runner.ran("pip")
    assert "write   .env: shared-cache block: MERLIN_CACHE" in text and "uv pip install" in text
    sims = [e for c, e in zip(runner.commands, runner.envs) if "oot" in c]
    assert len(sims) == 2 and sims[0]["MERLIN_EXT_ALPHA"].endswith("hw/alpha")
    assert sims[0]["MERLIN_CACHE"] == f"{source}/out/cached"


def test_python_uses_uv_with_the_shared_cache_and_writes_no_lock(task):
    source, dest = task
    runner = Runner()
    status, _ = _setup(dest, runner)
    assert status == 0
    venv, install = runner.ran("venv")[0], runner.ran("pip")[0]
    assert venv == ["/bin/uv", "venv", str(dest / ".venv")]
    assert install[-2:] == ["-e", f"{dest}[test]"]
    env = runner.envs[runner.commands.index(install)]
    assert env["UV_CACHE_DIR"] == f"{source}/out/cached/uv" and env["UV_LINK_MODE"] == "hardlink"
    assert not runner.ran("sync") and not (dest / "uv.lock").exists()
    # A host uv cache in the environment wins.
    runner = Runner()
    _setup(dest, runner, force=True, environ=_env(UV_CACHE_DIR="/work/cache/uv"))
    assert runner.envs[runner.commands.index(runner.ran("pip")[0])]["UV_CACHE_DIR"] == "/work/cache/uv"


def test_a_ready_venv_is_left_alone_and_a_broken_one_needs_force(task):
    _, dest = task
    (dest / ".venv/bin").mkdir(parents=True)
    (dest / ".venv/bin/python").write_text("")
    runner = Runner(probe=str(dest / "src/merlin/__init__.py"))
    status, text = _setup(dest, runner)
    assert status == 0 and "ready   .venv" in text and not runner.ran("pip")
    status, text = _setup(dest, Runner(probe="/elsewhere/merlin/__init__.py"))
    assert status == 1 and "rerun with --force" in text
    runner = Runner(probe="/elsewhere/merlin/__init__.py")
    assert _setup(dest, runner, force=True)[0] == 0 and "--clear" in runner.ran("venv")[0]


def test_a_shared_venv_is_overlaid_without_installing_anything(task, tmp_path):
    _, dest = task
    shared = tmp_path / "venvs" / "merlin"
    (shared / "bin").mkdir(parents=True)
    (shared / "bin" / "python").write_text("")
    runner = Runner()
    status, text = _setup(dest, runner, environ=_env(MERLIN_VENV=str(shared)))
    assert status == 0, text
    assert not runner.ran("pip") and runner.ran("venv")[0][:4] == [str(shared / "bin/python"), "-m", "venv",
                                                                    "--without-pip"]
    pth = (dest / ".venv/lib/site-packages" / checkout.PTH).read_text().splitlines()
    assert pth == [str(dest / "src"), str(shared / "lib/site-packages")]
    assert "from merlin.cli import main" in (dest / ".venv/bin/merlin").read_text()


def test_sims_problems_are_warnings_and_a_crashing_listing_is_an_error(task):
    _, dest = task
    rows = [{"design": "alpha", "fidelity": "functional", "engine": "spike", "available": True, "chosen": True,
             "pin": "mismatch", "reasons": ["sha256 differs"]}]
    status, text = _setup(dest, Runner(rows=rows, sims_rc=1))
    assert status == 0 and "warning: alpha spike: differs from its pin: sha256 differs" in text
    rows = [{"design": "alpha", "fidelity": "functional", "engine": "spike", "available": False, "chosen": False,
             "pin": "absent", "reasons": []}]
    ready = str(dest / "src/merlin/__init__.py")  # the first run made .venv
    status, text = _setup(dest, Runner(rows=rows, probe=ready))
    assert status == 0 and "warning: alpha: no simulator is usable here" in text
    status, text = _setup(dest, Runner(sims_rc=2, probe=ready))
    assert status == 1 and "error: `merlin oot sims --check" in text


def test_a_named_source_that_is_not_configured_is_an_error(task, tmp_path):
    _, dest = task
    status, text = _setup(dest, Runner(), given=tmp_path / "nowhere")
    assert status == 1 and "is not another Merlin checkout" in text and not (dest / ".env").exists()


# ---- teardown -------------------------------------------------------------------------------


@pytest.fixture
def worktree(task, tmp_path):
    """A set-up worktree whose out/ holds a file linked from the shared cache and one that is not."""
    source, dest = task
    store = source / "out" / "cached"
    (store / "objects" / "ab").mkdir(parents=True)
    obj = store / "objects" / "ab" / "abcd"
    obj.write_bytes(b"w" * 8192)
    (dest / ".env").write_text(f"MERLIN_CACHE={store}\n")
    (dest / "out" / "runs").mkdir(parents=True)
    os.link(obj, dest / "out" / "runs" / "weights.bin")
    (dest / ".venv" / "bin").mkdir(parents=True)
    (dest / ".venv" / "bin" / "python").write_bytes(b"p" * 4096)
    (dest / "src" / "merlin.egg-info").mkdir()
    return source, dest, store


def _teardown(dest, **options):
    out = io.StringIO()
    status = checkout.teardown(dest, environ=_env(), out=out, **options)
    return status, out.getvalue()


def test_teardown_deletes_generated_directories_and_keeps_the_cache(worktree):
    _, dest, store = worktree
    status, text = _teardown(dest, dry_run=True)
    assert status == 0, text
    assert "delete  out: would free 0B (8.0K more is hard-linked elsewhere and stays)" in text
    assert "delete  .venv: would free 4.0K" in text and "delete  src/merlin.egg-info" in text
    assert (dest / "out").exists() and (dest / ".venv").exists()
    assert _teardown(dest)[0] == 0
    assert not (dest / "out").exists() and not (dest / ".venv").exists()
    assert not (dest / "src" / "merlin.egg-info").exists() and (dest / "src" / "merlin" / "cli.py").exists()
    assert (store / "objects" / "ab" / "abcd").read_bytes() == b"w" * 8192


def test_teardown_refuses_on_files_not_in_the_cache_unless_forced(worktree):
    _, dest, _ = worktree
    (dest / "out" / "runs" / "result.json").write_text("{}")
    status, text = _teardown(dest, dry_run=True)
    assert status == 1 and "would refuse: 1 file(s)" in text and "not cached: out/runs/result.json" in text
    status, text = _teardown(dest)
    assert status == 1 and (dest / "out" / "runs" / "result.json").exists() and (dest / ".venv").exists()
    assert _teardown(dest, force=True)[0] == 0 and not (dest / "out").exists()


def test_teardown_releases_this_checkouts_leases_pins_and_registrations(worktree, tmp_path):
    _, dest, store = worktree
    (store / "leases").mkdir()
    dead = store / "leases" / "1-0.json"
    dead.write_text(json.dumps({"pid": 2 ** 22 + 7, "holder": "gone", "paths": [str(dest / "out")]}))
    other = store / "leases" / "2-0.json"
    other.write_text(json.dumps({"pid": 2 ** 22 + 8, "holder": "else", "paths": [str(tmp_path / "x")]}))
    (store / "pins.json").write_text(json.dumps([str(dest / "out" / "keep"), str(tmp_path / "keep")]))
    (store / "builds").mkdir()
    (store / "builds" / "mine-1").symlink_to(dest / "out")
    (store / "builds" / "theirs-1").symlink_to(tmp_path)
    assert _teardown(dest)[0] == 0
    assert not dead.exists() and other.exists()
    assert json.loads((store / "pins.json").read_text()) == [str(tmp_path / "keep")]
    assert not (store / "builds" / "mine-1").is_symlink() and (store / "builds" / "theirs-1").is_symlink()


def test_a_live_lease_blocks_teardown_unless_forced(worktree):
    _, dest, store = worktree
    (store / "leases").mkdir()
    (store / "leases" / "me.json").write_text(json.dumps({"pid": os.getpid(), "holder": "grading",
                                                          "paths": [str(dest / "out" / "runs")]}))  # fmt: skip
    status, text = _teardown(dest)
    assert status == 1 and "a live process in this checkout holds cache leases" in text
    assert _teardown(dest, force=True)[0] == 0 and not (store / "leases" / "me.json").exists()


def test_teardown_refuses_in_the_checkout_that_holds_the_shared_cache(task):
    source, _ = task
    (source / "out" / "cached").mkdir(parents=True)
    status, text = _teardown(source)
    assert status == 1 and "holds the shared cache" in text and (source / "out").exists()


def test_shared_runs_are_never_deleted(worktree):
    source, dest, store = worktree
    (dest / ".env").write_text(f"MERLIN_CACHE={store}\nMERLIN_OUT_ROOT={source}/out\n")
    status, text = _teardown(dest)
    assert status == 0 and "outside this checkout (shared runs): kept" in text and (source / "out").exists()
