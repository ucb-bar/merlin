"""Engine pins without real engines: binary digests, source checkouts, remote identifiers, listing, gsim receipts."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from merlin.oot import cli, engines
from merlin.oot import run as execution
from merlin.oot.engines import gsim, pins


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv(pins.CACHE_ENV, str(tmp_path / "sha256.json"))
    monkeypatch.setattr(pins, "_MEMO", {})


class Fake(engines.Engine):
    """An engine that runs ``self.file`` (or lacks it), with optional remote identifiers."""

    name, fidelity = "fake-test", "rtl"

    def __init__(self, file=None, remote_reasons=None):
        self.file, self.remote_reasons = file, remote_reasons

    def command(self, tools, elf, target, *, isa=None):
        self.binaries(tools, target)
        return ["fake"]

    def binaries(self, tools, target):
        if self.file is None:
            raise engines.ToolsMissing("no fake engine on this host")
        return {target: self.file} if self.file != "config" else {}

    def check_remote(self, remote, target):
        return list(self.remote_reasons) if self.remote_reasons is not None else super().check_remote(remote, target)


def _git(path, *args):
    subprocess.run(["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True,
                   capture_output=True)  # fmt: skip
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _setup(tmp_path, monkeypatch, *, remote=None, sources=True):
    """A binary, a git checkout of its source and a pin naming both: (root, binary, checkout, commit)."""
    binary = tmp_path / "sim"
    binary.write_bytes(b"simulator v1")
    checkout = tmp_path / "src"
    checkout.mkdir()
    (checkout / "a.txt").write_text("a")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "a.txt")
    commit = _git(checkout, "commit", "-qm", "one")
    monkeypatch.setenv("MERLIN_TEST_PIN_SRC", str(checkout))
    monkeypatch.setenv("MERLIN_TEST_PIN_BIN", str(tmp_path))
    root = tmp_path / "pins"
    root.mkdir()
    pin = {"engine": "fake-test", "fidelity": "rtl", "build": {"memory_model": "mm_magic"}, "remote": remote,
           "sources": [{"name": "src", "repo": "r", "commit": commit, "env": "MERLIN_TEST_PIN_SRC"}] if sources else [],
           "binaries": {"t": {"env": "MERLIN_TEST_PIN_BIN", "path": "sim",
                              "sha256": hashlib.sha256(b"simulator v1").hexdigest()}}}  # fmt: skip
    (root / "fake-test.json").write_text(json.dumps(pin))
    return root, binary, checkout, commit


def test_a_matching_build_is_pinned(tmp_path, monkeypatch):
    root, binary, _, commit = _setup(tmp_path, monkeypatch)
    for engine in (Fake(binary), Fake("config")):  # the engine names the file, or the pin's env and path find it
        record = pins.check(engine, None, "t", root=root)
        assert record["pinned"] and record["state"] == "match" and "reasons" not in record
        assert record["sha256"] == {"t": hashlib.sha256(b"simulator v1").hexdigest()}
        assert record["sources"][0]["commit"] == commit and record["build"] == {"memory_model": "mm_magic"}


def test_a_different_binary_is_a_grader_error_unless_unpinned(tmp_path, monkeypatch):
    root, binary, _, _ = _setup(tmp_path, monkeypatch)
    binary.write_bytes(b"simulator v2, rebuilt with other settings")
    with pytest.raises(pins.PinMismatch, match="binary t: .* has sha256"):
        pins.check(Fake(binary), None, "t", root=root)
    assert issubclass(pins.PinMismatch, engines.ToolsMissing)  # so --verdict exits 2
    record = pins.check(Fake(binary), None, "t", unpinned=True, root=root)
    assert not record["pinned"] and record["unpinned"] and record["state"] == "mismatch"
    assert record["sha256"]["t"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    other = Fake(tmp_path / "elsewhere")
    (tmp_path / "elsewhere").write_bytes(b"x")
    assert "not pinned" in pins.status(other, None, "u", root).reason  # a target the pin has no entry for


def test_a_missing_binary_or_an_absent_engine(tmp_path, monkeypatch):
    root, binary, _, _ = _setup(tmp_path, monkeypatch)
    binary.unlink()
    assert "sim is missing" in pins.status(Fake("config"), None, "t", root).reason
    monkeypatch.delenv("MERLIN_TEST_PIN_BIN")
    assert "$MERLIN_TEST_PIN_BIN is not set" in pins.status(Fake("config"), None, "t", root).reason
    found = pins.status(Fake(None), None, "t", root)
    assert found.state == "absent" and found.reason == "no fake engine on this host"
    with pytest.raises(engines.ToolsMissing) as caught:
        pins.check(Fake(None), None, "t", unpinned=True, root=root)
    assert not isinstance(caught.value, pins.PinMismatch)


def test_a_source_checkout_must_be_at_the_commit_and_clean(tmp_path, monkeypatch):
    root, binary, checkout, _ = _setup(tmp_path, monkeypatch)
    (checkout / "__pycache__").mkdir()
    (checkout / "__pycache__" / "x.pyc").write_bytes(b"")
    assert pins.status(Fake(binary), None, "t", root).state == "match"  # untracked bytecode is not a change
    (checkout / "notes.txt").write_text("n")
    assert "uncommitted changes: ?? notes.txt" in pins.status(Fake(binary), None, "t", root).reason
    (checkout / "notes.txt").unlink()
    (checkout / "a.txt").write_text("edited")
    assert "uncommitted changes: M a.txt" in pins.status(Fake(binary), None, "t", root).reason
    _git(checkout, "commit", "-qam", "two")
    assert "pinned" in pins.status(Fake(binary), None, "t", root).reason
    monkeypatch.setenv("MERLIN_TEST_PIN_SRC", str(tmp_path / "not-a-checkout"))
    assert pins.status(Fake(binary), None, "t", root).state == "match"  # no local checkout: not checked


def test_an_engine_without_a_pin_runs_unpinned(tmp_path):
    record = pins.check(Fake(None), None, "t", root=tmp_path)
    assert record == {"pinned": False, "state": "unpinned", "reasons": ["no pin file fake-test.json"], "sources": [],
                      "sha256": {}}  # fmt: skip


def test_remote_identifiers_are_compared_by_the_engine(tmp_path, monkeypatch):
    root, *_ = _setup(tmp_path, monkeypatch, remote={"image": "agfi-1"}, sources=False)
    raw = json.loads((root / "fake-test.json").read_text())
    (root / "fake-test.json").write_text(json.dumps({**raw, "binaries": {}}))
    assert pins.check(Fake("config", remote_reasons=[]), None, "t", root=root)["remote"] == {"image": "agfi-1"}
    reason = "platform image agfi-2, pinned agfi-1"
    assert pins.status(Fake("config", remote_reasons=[reason]), None, "t", root).reasons == [reason]
    assert "cannot compare" in pins.status(Fake("config"), None, "t", root).reason


def test_digests_are_cached_by_path_mtime_and_size(tmp_path):
    f = tmp_path / "big"
    f.write_bytes(b"abc")
    assert pins.sha256(f) == hashlib.sha256(b"abc").hexdigest()
    cache = json.loads((tmp_path / "sha256.json").read_text())
    cache[str(f.resolve())][2] = "cached"
    (tmp_path / "sha256.json").write_text(json.dumps(cache))
    pins._MEMO.clear()
    assert pins.sha256(f) == "cached"  # a later process reads the cache instead of the file
    f.write_bytes(b"abcd")
    assert pins.sha256(f) == hashlib.sha256(b"abcd").hexdigest()


def test_the_listing_and_repin(tmp_path, monkeypatch, capsys):
    root, binary, checkout, commit = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(pins, "PINS", root)
    monkeypatch.setattr(engines, "_REGISTRY", {"fake-test": Fake(binary)})
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls: (_ for _ in ()).throw(
        engines.ToolsMissing("no toolchain"))))  # fmt: skip
    assert cli.main(["engines", "--check"]) == 0
    assert "fake-test      rtl          t          yes        match" in capsys.readouterr().out
    binary.write_bytes(b"simulator v2")
    assert cli.main(["engines", "--check", "--json"]) == 1
    (row,) = json.loads(capsys.readouterr().out)
    assert (row["available"], row["pin"], row["fidelity"]) == (True, "mismatch", "rtl")
    assert "sha256" in row["reasons"][0]
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path / "run"))
    assert cli.main(["engines", "--repin", "fake-test"]) == 2  # not from inside an agent's run
    monkeypatch.delenv("MERLIN_LOOP_RUN_DIR")
    capsys.readouterr()
    assert cli.main(["engines", "--repin", "fake-test"]) == 0
    diff = capsys.readouterr().out
    assert diff.startswith("--- a/pins/fake-test.json") and hashlib.sha256(b"simulator v2").hexdigest() in diff
    assert cli.main(["engines", "--check"]) == 0
    capsys.readouterr()
    (checkout / "a.txt").write_text("dirty")
    assert cli.main(["engines", "--repin", "fake-test"]) == 2  # a dirty checkout cannot be pinned
    assert "uncommitted changes" in capsys.readouterr().err
    monkeypatch.setattr(engines, "_REGISTRY", {"fake-test": Fake(None)})
    assert cli.main(["engines", "--check"]) == 0  # an engine this host lacks is listed, not a mismatch
    assert "absent" in capsys.readouterr().out


def test_a_run_checks_the_pin_before_any_work(tmp_path, monkeypatch, capsys):
    root, binary, _, _ = _setup(tmp_path, monkeypatch)
    binary.write_bytes(b"simulator v2")
    monkeypatch.setattr(pins, "PINS", root)
    monkeypatch.setitem(engines._REGISTRY, "fake-test", Fake(binary))
    built = []

    def build(repo, command, plan, program, index, seed, dest, **kwargs):
        built.append(program.name)
        outcome = execution.Outcome(program.name, program.family, program.shape, True, "7 cycles", cycles=7)
        return outcome, None

    monkeypatch.setattr(execution, "_one", lambda *a, **k: build(*a, **k)[0])
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"command": lambda self, *a, **k: [], "compile_env": lambda self: {}})()
    with pytest.raises(pins.PinMismatch):
        execution.run(tmp_path, engine="fake-test", count=2, seed=5, out=tmp_path / "o", tools=tools)
    assert built == []
    report = execution.run(tmp_path, engine="fake-test", count=2, seed=5, out=tmp_path / "o", tools=tools,
                           unpinned=True)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"] and verdict["metrics"]["engine_build"]["pinned"] is False
    assert verdict["summary"].endswith("; engine build mismatch, not pinned")
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls: tools))
    monkeypatch.setattr(execution, "ENGINES", (*execution.ENGINES, "fake-test"))
    assert (
        cli.main(["run", str(tmp_path), "--engine", "fake-test", "--verdict", "--seed", "1", "--out", str(tmp_path)])
        == 2
    )
    assert "not its pinned build" in capsys.readouterr().err
    assert cli.main(["run", str(tmp_path), "--engine", "fake-test", "--verdict", "--seed", "1", "--unpinned",
                     "--out", str(tmp_path / "o2")]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["metrics"]["engine_build"]["state"] == "mismatch"


def test_gsim_finds_its_emulator_and_honours_its_receipt(tmp_path, monkeypatch):
    engine = engines.get("gsim")
    assert engine.fidelity == "rtl" and gsim.env_names("testchip") == (
        "MERLIN_TESTCHIP_GSIM",
        "MERLIN_GSIM_EMU_TESTCHIP",
    )
    monkeypatch.delenv("MERLIN_TESTCHIP_GSIM", raising=False)
    monkeypatch.delenv("MERLIN_GSIM_EMU_TESTCHIP", raising=False)
    monkeypatch.setenv(gsim.REQUIRE_RECEIPT, "0")
    with pytest.raises(engines.ToolsMissing, match="set MERLIN_TESTCHIP_GSIM"):
        engine.command(None, Path("a.elf"), "testchip")
    emulator = tmp_path / "emulator"
    emulator.write_bytes(b"model")
    monkeypatch.setenv("MERLIN_GSIM_EMU_TESTCHIP", str(emulator))  # the older spelling still works
    assert engine.command(None, Path("a.elf"), "testchip") == [str(emulator), "a.elf", "+loadmem=a.elf",
                                                               "+max-cycles=200000000"]  # fmt: skip
    monkeypatch.setenv(gsim.REQUIRE_RECEIPT, "1")
    with pytest.raises(engines.ToolsMissing, match="no build_receipt.json"):
        engine.binaries(None, "testchip")
    receipt = {"artifacts": {"binary": {"sha256": hashlib.sha256(b"model").hexdigest()},
                             "firrtl": {"sha256": "f" * 64}}, "schema_version": "merlin.gsim-model-build.v3",
               "commands": [{"stage": "emit", "argv": ["gsim", "--dynamic-clocks", "--dir=/x", "T.fir"]}]}  # fmt: skip
    (tmp_path / "build_receipt.json").write_text(json.dumps(receipt))
    assert engine.binaries(None, "testchip") == {"testchip": emulator}
    observed = engine.observed_build(None, "testchip")
    assert observed["firrtl_sha256"] == "f" * 64 and observed["emitter_flags"] == ["--dynamic-clocks"]
    emulator.write_bytes(b"another model")
    with pytest.raises(engines.ToolsMissing, match="describes another binary"):
        engine.binaries(None, "testchip")


def test_the_shipped_pins_are_well_formed():
    for name in ("spike", "verilator", "gsim"):
        pin = pins.load(name)
        assert pin.engine == name and pin.fidelity == engines.get(name).fidelity
        assert all(len(e["sha256"]) == 64 and "env" in e for e in pin.binaries.values())
        assert all(len(s["commit"]) == 40 for s in pin.sources)
    assert pins.load("verilator").build["memory_model"] == pins.load("gsim").build["memory_model"] == "mm_magic"


def test_a_pin_may_list_further_files_per_target(tmp_path, monkeypatch):
    from merlin.oot import engines
    from merlin.oot.engines import pins

    files = {name: tmp_path / name for name in ("spike", "model.json", "other.json")}
    for path in files.values():
        path.write_text(path.name)
    monkeypatch.setenv("MERLIN_TEST_TIMING", str(tmp_path))
    entry = lambda name, digest=None: {"env": "MERLIN_TEST_TIMING", "path": name,  # noqa: E731
                                       "sha256": digest or pins.sha256(files[name])}  # fmt: skip
    root = tmp_path / "pins"
    root.mkdir()
    pin = {"engine": "spike", "fidelity": "functional", "binaries": {
        "*": entry("spike"), "*:model": entry("model.json"), "rvv:extra": entry("other.json", "0" * 64)}}  # fmt: skip
    (root / "spike.json").write_text(json.dumps(pin))
    engine = engines.get("spike")
    monkeypatch.setattr(type(engine), "binaries", lambda self, tools, target: {})
    assert pins.status(engine, None, "gemmini", root).state == "match"
    files["model.json"].write_text("changed")
    found = pins.status(engine, None, "gemmini", root)
    assert found.state == "mismatch" and "binary *:model" in found.reason
    assert "rvv:extra" not in found.reason


def test_extra_files_are_not_targets(tmp_path):
    from merlin.oot.engines import pins

    (tmp_path / "spike.json").write_text(json.dumps({"engine": "spike", "fidelity": "functional", "binaries": {
        "*": {}, "*:model": {}, "gemmini": {}, "gemmini:lib": {}}}))  # fmt: skip
    assert pins.targets_pinned(tmp_path) == ["gemmini"]
