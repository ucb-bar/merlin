"""Per-design host bindings: variable lookup order, and `merlin oot sims --setup` finding local checkouts and builds."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.oot import cli, designs
from merlin.oot.engines import declarations, setup

GIT = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "init.defaultBranch=main"]


def _repo(path: Path, remote: str, content: str = "x") -> str:
    path.mkdir(parents=True)
    subprocess.run([*GIT, "init", "-q", str(path)], check=True)
    (path / "f.txt").write_text(content)
    subprocess.run([*GIT, "-C", str(path), "add", "f.txt"], check=True)
    subprocess.run([*GIT, "-C", str(path), "commit", "-qm", "c"], check=True)
    subprocess.run(["git", "-C", str(path), "remote", "add", "origin", remote], check=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def _design(root: Path, options: list[dict], fidelity: str = "functional") -> Path:
    design = root / "thing"
    (design / "sims").mkdir(parents=True)
    level = {"schema": declarations.SCHEMA, "target": "thing", "fidelity": fidelity, "options": options}
    (design / "sims" / f"{fidelity}.json").write_text(json.dumps(level))
    return design


@pytest.fixture
def checkout_root(tmp_path, monkeypatch):
    """A Merlin checkout root whose .env the lookups read, and a clean process environment."""
    root = tmp_path / "merlin"
    root.mkdir()
    monkeypatch.setattr(designs, "repo_root", lambda: root)
    for name in ("MERLIN_T_A", "MERLIN_T_B", "MERLIN_T_C", "MERLIN_EXT_THING", "MERLIN_EXT_BIN", setup.SEARCH_ENV,
                 setup.READONLY_ENV):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(declarations.CACHE_ENV, str(tmp_path / "sha256.json"))
    return root


def test_lookup_prefers_environment_then_design_then_root(checkout_root, tmp_path, monkeypatch):
    design = tmp_path / "d"
    design.mkdir()
    (checkout_root / ".env").write_text("MERLIN_T_A=root\nMERLIN_T_B=root\nMERLIN_T_C=root\n")
    (design / ".env").write_text("# comment\nMERLIN_T_A=design\nMERLIN_T_B=design\nMERLIN_T_C=\n")
    monkeypatch.setenv("MERLIN_T_A", "process")
    assert designs.lookup("MERLIN_T_A", design) == ("process", "environment")
    assert designs.lookup("MERLIN_T_B", design) == ("design", "design .env")
    assert designs.lookup("MERLIN_T_C", design) == ("root", "root .env")  # an empty template value falls through
    assert designs.lookup("MERLIN_T_B", None) == ("root", "root .env")
    assert designs.lookup("MERLIN_T_MISSING", design) == (None, None)
    (design / ".env").write_text("MERLIN_T_B=changed\n")  # re-read when the file changes
    os.utime(design / ".env", ns=(1, 1))
    assert designs.env("MERLIN_T_B", design) == "changed"
    (design / "spec").mkdir()
    assert designs.env("MERLIN_T_B", design / "spec") == "root"
    (design / "spec" / "sw.py").touch()  # an agent run names the design by its spec folder
    assert designs.lookup("MERLIN_T_B", design / "spec") == ("changed", "design .env")


def test_an_option_finds_its_binary_through_its_designs_env(checkout_root, tmp_path):
    binary = tmp_path / "bin" / "sim"
    binary.parent.mkdir()
    binary.write_text("sim")
    design = _design(tmp_path, [{"name": "sim", "driver": None,
                                 "binaries": {"simulator": {"env": "MERLIN_EXT_BIN", "path": "sim"}}}])  # fmt: skip
    option = declarations.option(design / "sims", "sim")
    assert option.design == design and option.variables() == ["MERLIN_EXT_BIN"]
    assert declarations.bindings(option) == {"MERLIN_EXT_BIN": "unset"}
    (design / ".env").write_text(f"MERLIN_EXT_BIN={binary.parent}\n")
    assert option.locate("simulator") == binary
    assert declarations.bindings(option) == {"MERLIN_EXT_BIN": "design .env"}


def test_normalize_spells_ssh_and_https_alike():
    same = {setup.normalize(u) for u in ("git@github.com:Org/thing.git", "https://github.com/Org/thing",
                                          "ssh://git@github.com/Org/thing.git", "https://user@GitHub.com/Org/thing/")}
    assert same == {"github.com/Org/thing"}
    assert setup.normalize("/a/b/../c") == "/a/c"


def test_setup_finds_a_local_checkout_and_writes_the_designs_env(checkout_root, tmp_path, monkeypatch):
    search = tmp_path / "hw"
    commit = _repo(search / "thing-1234", "git@github.com:org/thing.git")
    _repo(search / "other" / "thing-old", "https://github.com/org/thing", content="older")
    design = _design(tmp_path, [{"name": "sim", "driver": None, "sources": [
        {"name": "thing", "repo": "https://github.com/org/thing.git", "commit": commit, "env": "MERLIN_EXT_THING"}]}])
    (checkout_root / ".env").write_text(f"{setup.SEARCH_ENV}={search}\n")
    (finding,) = setup.plan(design)
    assert (finding.state, finding.write, finding.value) == ("found", str(search / "thing-1234"), None)
    assert not (design / ".env").exists()  # planning writes nothing
    changes = setup.apply([finding])
    assert changes == {design: [f"+ MERLIN_EXT_THING={search / 'thing-1234'}"]}
    (again,) = setup.plan(design)
    assert (again.state, again.origin) == ("ok", "design .env")
    assert declarations.status(declarations.Engine(declarations.option(design / "sims", "sim")), None).sources[0][
        "checkout"] == str(search / "thing-1234")  # fmt: skip


def test_setup_names_a_checkout_at_another_commit_and_the_clone_command(checkout_root, tmp_path, capsys):
    search = tmp_path / "hw"
    _repo(search / "thing", "git@github.com:org/thing.git")
    design = _design(tmp_path, [{"name": "sim", "driver": None, "sources": [
        {"name": "thing", "repo": "git@github.com:org/thing.git", "commit": "0" * 40, "env": "MERLIN_EXT_THING"}]}])
    (checkout_root / ".env").write_text(f"{setup.SEARCH_ENV}={search}\n")
    (finding,) = setup.plan(design)
    assert finding.state == "missing" and "not moved" in finding.detail and str(search / "thing") in finding.detail
    assert finding.clone[:4] == ["git", "clone", "--filter=blob:none", "git@github.com:org/thing.git"]
    assert finding.clone[-1] == "0" * 40
    assert cli.main(["sims", "--setup", "--dry-run", "--design", str(design)]) == 1
    out = capsys.readouterr().out
    assert "missing" in out and "fetch: git clone" in out and "dry run" in out
    assert not (design / ".env").exists()


def test_setup_clones_into_a_directory_but_never_a_readonly_one(checkout_root, tmp_path):
    upstream = tmp_path / "upstream" / "thing"
    commit = _repo(upstream, "git@github.com:org/thing.git")
    design = _design(tmp_path, [{"name": "sim", "driver": None, "sources": [
        {"name": "thing", "repo": str(upstream), "commit": commit, "env": "MERLIN_EXT_THING"}]}])
    shared = tmp_path / "shared"
    (checkout_root / ".env").write_text(f"{setup.READONLY_ENV}={shared}\n")
    with raises(ValueError, contains="refusing to clone"):
        setup.apply(setup.plan(design), clone_into=shared / "x")
    changes = setup.apply(setup.plan(design), clone_into=tmp_path / "clones")
    cloned = tmp_path / "clones" / f"thing-{commit[:8]}"
    assert changes == {design: [f"+ MERLIN_EXT_THING={cloned}"]}
    assert declarations.git_state(cloned)[0] == commit
    assert setup.plan(design)[0].state == "ok"


def test_a_clone_fetches_its_submodules_at_depth_one(checkout_root, tmp_path, monkeypatch):
    sub = tmp_path / "upstream" / "sub"
    _repo(sub, "git@github.com:org/sub.git", content="one")
    (sub / "f.txt").write_text("two")
    subprocess.run([*GIT, "-C", str(sub), "commit", "-qam", "second"], check=True)
    top = tmp_path / "upstream" / "top"
    _repo(top, "git@github.com:org/top.git")
    subprocess.run([*GIT, "-c", "protocol.file.allow=always", "-C", str(top), "submodule", "add", "-q",
                    f"file://{sub}", "sub"], check=True)  # fmt: skip
    subprocess.run([*GIT, "-C", str(top), "commit", "-qm", "sub"], check=True)
    commit = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()  # fmt: skip
    design = _design(tmp_path, [{"name": "sim", "driver": None, "sources": [
        {"name": "top", "repo": f"file://{top}", "commit": commit, "env": "MERLIN_EXT_THING"}]}])
    for name, value in (("GIT_CONFIG_COUNT", "1"), ("GIT_CONFIG_KEY_0", "protocol.file.allow"),
                        ("GIT_CONFIG_VALUE_0", "always")):  # fmt: skip
        monkeypatch.setenv(name, value)  # submodules over file:// (allowed by default only for real remotes)
    setup.apply(setup.plan(design), clone_into=tmp_path / "clones")
    cloned = tmp_path / "clones" / f"top-{commit[:8]}"
    assert declarations.git_state(cloned)[0] == commit
    assert (cloned / "sub" / "f.txt").read_text() == "two"
    depth = subprocess.run(["git", "-C", str(cloned / "sub"), "rev-list", "--count", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()  # fmt: skip
    assert depth == "1"  # the submodule's history was not fetched


def test_setup_finds_a_build_by_sha256_at_its_declared_path(checkout_root, tmp_path):
    search = tmp_path / "builds"
    wrong, right = search / "a" / "out" / "sim", search / "b" / "c" / "out" / "sim"
    for path, text in ((wrong, "old build"), (right, "the build")):
        path.parent.mkdir(parents=True)
        path.write_text(text)
    pinned = hashlib.sha256(b"the build").hexdigest()
    design = _design(tmp_path, [{"name": "sim", "driver": None, "build": {"how": "make sim"}, "binaries": {
        "simulator": {"env": "MERLIN_EXT_BIN", "path": "out/sim", "sha256": pinned}}}])
    (checkout_root / ".env").write_text(f"{setup.SEARCH_ENV}={search}\n")
    (finding,) = setup.plan(design)
    assert (finding.kind, finding.state, finding.write) == ("binary", "found", str(right.parent.parent))
    setup.apply([finding])
    assert setup.plan(design)[0].state == "ok"
    right.write_text("rebuilt")
    (missing,) = setup.plan(design)
    assert missing.state == "missing" and "another sha256" in missing.detail and "make sim" in missing.detail


def test_write_env_replaces_a_line_and_keeps_comments(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# keep\nA=1\nB=2\n")
    assert setup.write_env(path, {"B": "3", "C": "4"}) == ["~ B: 2 -> 3", "+ C=4"]
    assert path.read_text() == "# keep\nA=1\nB=3\nC=4\n"
    assert setup.write_env(path, {"A": "1"}) == []
