"""Simulator declarations without real simulators: levels, choice and fallback, pins, listing, gsim receipts."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.common import cache
from merlin.oot import cli, engines
from merlin.oot.engines import base, declarations, profiling
from merlin.oot.engines.drivers import gsim
from merlin.oot.grading import run as execution

DESIGNS = Path(__file__).resolve().parents[3] / "examples" / "designs"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv(declarations.CACHE_ENV, str(tmp_path / "sha256.json"))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setitem(base._DRIVERS, "fake", Fake)


class Fake(engines.Engine):
    """A driver whose option's ``run`` says whether it is absent, adds a file or reports remote reasons."""

    driver = "fake"

    def command(self, tools, elf, *, isa=None):
        if self.option.run.get("absent"):
            raise engines.ToolsMissing(f"no {self.name} on this host")
        return [str(self.binaries(tools).get("sim", "fake")), str(elf)]

    def binaries(self, tools):
        if self.option.run.get("absent"):
            raise engines.ToolsMissing(f"no {self.name} on this host")
        found = super().binaries(tools)
        if self.option.run.get("extra"):
            found["extra"] = Path(self.option.run["extra"])
        return found

    def check_remote(self, remote):
        reasons = self.option.run.get("remote_reasons")
        return list(reasons) if reasons is not None else super().check_remote(remote)


def _git(path, *args):
    subprocess.run(["git", "-C", str(path), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True,
                   capture_output=True)  # fmt: skip
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _option(name="fake-a", *, run=None, digest=None, sources=(), remote=None, path="sim", driver="fake"):
    return {"name": name, "driver": driver, "about": "", "sources": list(sources),
            "build": {"memory_model": "mm_magic"},
            "binaries": {"sim": {"env": "MERLIN_TEST_SIM_BIN", "path": path,
                                 "sha256": digest or hashlib.sha256(b"simulator v1").hexdigest()}},
            "run": run or {}, "remote": remote}  # fmt: skip


def _level(sims: Path, fidelity: str, *options, target="t"):
    sims.mkdir(parents=True, exist_ok=True)
    doc = {"schema": declarations.SCHEMA, "target": target, "fidelity": fidelity, "about": "", "options": list(options)}
    (sims / f"{fidelity}.json").write_text(json.dumps(doc, indent=2) + "\n")


def _setup(tmp_path, monkeypatch, **option):
    """A binary, a git checkout of its source and a cycle-accurate level naming both.

    Returns (sims, binary, checkout, commit).
    """
    binary = tmp_path / "sim"
    binary.write_bytes(b"simulator v1")
    checkout = tmp_path / "src"
    checkout.mkdir()
    (checkout / "a.txt").write_text("a")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "a.txt")
    commit = _git(checkout, "commit", "-qm", "one")
    monkeypatch.setenv("MERLIN_TEST_SIM_SRC", str(checkout))
    monkeypatch.setenv("MERLIN_TEST_SIM_BIN", str(tmp_path))
    sims = tmp_path / "design" / "sims"
    source = {"name": "src", "repo": "r", "commit": commit, "env": "MERLIN_TEST_SIM_SRC"}
    _level(sims, "cycle-accurate", _option(sources=[source], **option))
    return sims, binary, checkout, commit


def _engine(sims, name="fake-a"):
    return engines.build(declarations.option(sims, name))


def test_a_matching_build_is_pinned(tmp_path, monkeypatch):
    sims, _, _, commit = _setup(tmp_path, monkeypatch)
    record = declarations.check(_engine(sims), None)
    assert record["pinned"] and record["state"] == "match" and "reasons" not in record
    assert record["sha256"] == {"sim": hashlib.sha256(b"simulator v1").hexdigest()}
    assert record["sources"][0]["commit"] == commit and record["build"] == {"memory_model": "mm_magic"}
    assert record["declaration"] == "sims/cycle-accurate.json#fake-a"


def test_a_different_binary_is_a_grader_error_unless_unpinned(tmp_path, monkeypatch):
    sims, binary, _, _ = _setup(tmp_path, monkeypatch)
    binary.write_bytes(b"simulator v2, rebuilt with other settings")
    with raises(declarations.PinMismatch, contains=('binary sim:', 'has sha256')):
        declarations.check(_engine(sims), None)
    assert issubclass(declarations.PinMismatch, engines.ToolsMissing)  # so --verdict exits 2
    record = declarations.check(_engine(sims), None, unpinned=True)
    assert not record["pinned"] and record["unpinned"] and record["state"] == "mismatch"
    assert record["sha256"]["sim"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    (tmp_path / "elsewhere").write_bytes(b"x")
    _level(sims, "cycle-accurate", _option(run={"extra": str(tmp_path / "elsewhere")}))
    assert "binary extra: " in declarations.status(_engine(sims), None).reason  # a file the declaration omits


def test_a_missing_binary_or_an_absent_engine(tmp_path, monkeypatch):
    sims, binary, _, _ = _setup(tmp_path, monkeypatch)
    binary.unlink()
    found = declarations.status(_engine(sims), None)
    assert found.state == "absent" and "sim is missing" in found.reason
    monkeypatch.delenv("MERLIN_TEST_SIM_BIN")
    assert "$MERLIN_TEST_SIM_BIN is not set" in declarations.status(_engine(sims), None).reason
    _level(sims, "cycle-accurate", _option(run={"absent": True}))
    found = declarations.status(_engine(sims), None)
    assert found.state == "absent" and found.reason == "no fake-a on this host"
    with pytest.raises(engines.ToolsMissing) as caught:
        declarations.check(_engine(sims), None, unpinned=True)
    assert not isinstance(caught.value, declarations.PinMismatch)


def test_a_binary_may_be_found_in_several_places_and_be_optional(tmp_path, monkeypatch):
    sims, binary, _, _ = _setup(tmp_path, monkeypatch)
    entry = _option()["binaries"]["sim"]
    entry |= {"env": "MERLIN_TEST_SIM_OVERRIDE", "path": "", "or": [{"env": "MERLIN_TEST_SIM_BIN", "path": "sim"}]}
    raw = _option()
    raw["binaries"] = {"sim": entry, "ext": {"env": "MERLIN_TEST_SIM_BIN", "path": "libx.so", "optional": True}}
    _level(sims, "cycle-accurate", raw)
    option = declarations.option(sims, "fake-a")
    assert option.locate("sim") == binary and option.locate("ext") is None  # the override is unset: the next place
    assert _engine(sims).binaries(None) == {"sim": binary}
    other = tmp_path / "override"
    other.write_bytes(b"other")
    monkeypatch.setenv("MERLIN_TEST_SIM_OVERRIDE", str(other))
    assert option.locate("sim") == other


def test_a_source_checkout_must_be_at_the_commit_and_clean(tmp_path, monkeypatch):
    sims, _, checkout, _ = _setup(tmp_path, monkeypatch)
    (checkout / "__pycache__").mkdir()
    (checkout / "__pycache__" / "x.pyc").write_bytes(b"")
    assert declarations.status(_engine(sims), None).state == "match"  # untracked bytecode is not a change
    (checkout / "notes.txt").write_text("n")
    assert "uncommitted changes: ?? notes.txt" in declarations.status(_engine(sims), None).reason
    (checkout / "notes.txt").unlink()
    (checkout / "a.txt").write_text("edited")
    assert "uncommitted changes: M a.txt" in declarations.status(_engine(sims), None).reason
    _git(checkout, "commit", "-qam", "two")
    assert "pinned" in declarations.status(_engine(sims), None).reason
    monkeypatch.setenv("MERLIN_TEST_SIM_SRC", str(tmp_path / "not-a-checkout"))
    assert declarations.status(_engine(sims), None).state == "match"  # no local checkout: not checked


def test_remote_identifiers_are_compared_by_the_engine(tmp_path, monkeypatch):
    sims = tmp_path / "sims"
    remote = {"image": "agfi-1"}
    raw = {**_option(remote=remote, run={"remote_reasons": []}), "binaries": {}}
    _level(sims, "fpga-sim", raw)
    assert declarations.check(_engine(sims), None)["remote"] == remote
    reason = "platform image agfi-2, pinned agfi-1"
    _level(sims, "fpga-sim", {**raw, "run": {"remote_reasons": [reason]}})
    assert declarations.status(_engine(sims), None).reasons == [reason]
    _level(sims, "fpga-sim", {**raw, "run": {}})
    assert "cannot compare" in declarations.status(_engine(sims), None).reason


def test_digests_are_cached_by_path_mtime_and_size(tmp_path):
    f = tmp_path / "big"
    f.write_bytes(b"abc")
    assert declarations.sha256(f) == hashlib.sha256(b"abc").hexdigest()
    memo = json.loads((tmp_path / "sha256.json").read_text())
    memo[str(f.resolve())][2] = "cached"
    (tmp_path / "sha256.json").write_text(json.dumps(memo))
    cache._MEMO.clear()
    assert declarations.sha256(f) == "cached"  # a later process reads the cache instead of the file
    f.write_bytes(b"abcd")
    assert declarations.sha256(f) == hashlib.sha256(b"abcd").hexdigest()


def test_a_level_falls_back_in_order_and_never_across_levels(tmp_path, monkeypatch):
    sims, binary, _, _ = _setup(tmp_path, monkeypatch)
    absent = _option("fake-absent", run={"absent": True})
    stale = _option("fake-stale", digest="0" * 64)
    unbuilt = {**_option("fake-null"), "driver": None}
    no_image = {**_option("fake-image"), "unavailable": "no image built yet"}
    _level(sims, "cycle-accurate", absent, unbuilt, no_image, stale, _option("fake-a"))
    choice = declarations.choose("t", fidelity="cycle-accurate", sims=sims)
    assert choice.engine.name == "fake-a" and choice.engine_build["pinned"]
    assert choice.choice["preferred"] == "fake-absent" and choice.choice["rank"] == 4
    reasons = {s["name"]: s["reason"] for s in choice.choice["skipped"]}
    assert list(reasons) == ["fake-absent", "fake-null", "fake-image", "fake-stale"]
    assert "no fake-absent" in reasons["fake-absent"] and "no driver yet" in reasons["fake-null"]
    assert "not available yet" in reasons["fake-image"] and "no image built yet" in reasons["fake-image"]
    assert "not its pinned build" in reasons["fake-stale"]
    unpinned = declarations.choose("t", fidelity="cycle-accurate", sims=sims, unpinned=True)
    assert unpinned.engine.name == "fake-stale" and unpinned.engine_build["unpinned"]  # available is enough
    binary.unlink()
    with raises(engines.ToolsMissing, contains="no usable cycle-accurate simulator for t") as caught:
        declarations.choose("t", fidelity="cycle-accurate", sims=sims)
    assert all(name in str(caught.value) for name in ("fake-absent", "fake-null", "fake-stale", "fake-a"))
    with raises(engines.ToolsMissing, contains="no cycle-approx simulator declared"):
        declarations.choose("t", fidelity="cycle-approx", sims=sims)  # never another level
    with raises(engines.ToolsMissing, contains="declares simulators for t, not u"):
        declarations.choose("u", fidelity="cycle-accurate", sims=sims)


def test_a_named_engine_has_no_fallback(tmp_path, monkeypatch):
    sims, _, _, _ = _setup(tmp_path, monkeypatch)
    _level(sims, "cycle-accurate", _option("fake-absent", run={"absent": True}), _option("fake-stale", digest="0" * 64),
           _option("fake-a"))  # fmt: skip
    choice = declarations.choose("t", engine="fake-a", sims=sims)
    assert choice.choice == {"by": "engine", "preferred": "fake-a", "rank": 2, "skipped": []}
    with raises(engines.ToolsMissing, contains="no fake-absent"):
        declarations.choose("t", engine="fake-absent", sims=sims)
    with pytest.raises(declarations.PinMismatch):
        declarations.choose("t", engine="fake-stale", sims=sims)
    with raises(engines.ToolsMissing, contains="no simulator 'nope' declared"):
        declarations.choose("t", engine="nope", sims=sims)
    with raises(ValueError, contains="not both or neither"):
        declarations.choose("t", engine="fake-a", fidelity="cycle-accurate", sims=sims)


def test_a_level_file_is_checked(tmp_path):
    sims = tmp_path / "sims"
    _level(sims, "functional", _option("same"))
    _level(sims, "cycle-approx", _option("same"))
    with raises(ValueError, contains="appears twice"):
        declarations.levels(sims)
    (sims / "cycle-approx.json").rename(sims / "fast.json")
    assert [lv.fidelity for lv in declarations.levels(sims)] == ["functional"]  # only the four level names count
    (sims / "functional.json").write_text(json.dumps({"schema": declarations.SCHEMA, "fidelity": "rtl"}))
    with raises(ValueError, contains="must be one of"):
        declarations.levels(sims)


def test_the_listing_and_repin(tmp_path, monkeypatch, capsys):
    sims, binary, checkout, _ = _setup(tmp_path, monkeypatch)
    source = declarations.option(sims, "fake-a").sources
    _level(sims, "cycle-accurate", _option(sources=source), _option("fake-b"))
    _level(sims, "cycle-approx", {**_option("fake-null"), "driver": None})
    _level(sims, "fpga-sim", {**_option("fake-image"), "unavailable": "no image built yet"})
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls: (_ for _ in ()).throw(
        engines.ToolsMissing("no toolchain"))))  # fmt: skip
    assert cli.main(["sims", "--sims", str(sims), "--check"]) == 0
    out = capsys.readouterr().out
    assert "design       cycle-accurate  0  fake-a                 yes        match     <-" in out
    assert "design       cycle-accurate  1  fake-b                 yes        match     \n" in out
    assert "fake-null" in out and "no driver yet" in out
    assert "fake-image" in out and "not available yet: no image built yet" in out
    binary.write_bytes(b"simulator v2")
    assert cli.main(["sims", "--sims", str(sims), "--check", "--json"]) == 1
    rows = {r["engine"]: r for r in json.loads(capsys.readouterr().out)["options"]}
    assert (rows["fake-a"]["available"], rows["fake-a"]["pin"], rows["fake-a"]["fidelity"]) == (
        True, "mismatch", "cycle-accurate")  # fmt: skip
    assert "sha256" in rows["fake-a"]["reasons"][0] and not any(r["chosen"] for r in rows.values())
    monkeypatch.setenv("MERLIN_LOOP_RUN_DIR", str(tmp_path / "run"))
    assert cli.main(["sims", "--sims", str(sims), "--repin", "fake-a"]) == 2  # not from inside an agent's run
    monkeypatch.delenv("MERLIN_LOOP_RUN_DIR")
    capsys.readouterr()
    assert cli.main(["sims", "--sims", str(sims), "--repin", "fake-a"]) == 0
    diff = capsys.readouterr().out
    assert "cycle-accurate.json" in diff.splitlines()[0] and hashlib.sha256(b"simulator v2").hexdigest() in diff
    assert json.loads((sims / "cycle-accurate.json").read_text())["options"][1]["name"] == "fake-b"  # others kept
    capsys.readouterr()
    assert cli.main(["sims", "--sims", str(sims), "--json"]) == 0
    rows = {r["engine"]: r for r in json.loads(capsys.readouterr().out)["options"]}
    assert rows["fake-a"]["pin"] == "match" and rows["fake-b"]["pin"] == "mismatch"  # same file, own entry
    (checkout / "a.txt").write_text("dirty")
    assert cli.main(["sims", "--sims", str(sims), "--repin", "fake-a"]) == 2  # a dirty checkout cannot be pinned
    assert "uncommitted changes" in capsys.readouterr().err
    empty = tmp_path / "other" / "sims"
    empty.mkdir(parents=True)
    assert cli.main(["sims", "--design", str(empty.parent), "--design", str(tmp_path / "design")]) == 0
    assert "other        no simulator declared" in capsys.readouterr().out


def test_a_run_chooses_before_any_work_and_records_the_choice(tmp_path, monkeypatch, capsys):
    sims, binary, _, _ = _setup(tmp_path, monkeypatch)
    _level(sims, "cycle-accurate", _option(), _option("fake-b", path="sim-b"))
    (tmp_path / "sim-b").write_bytes(b"simulator v1")
    binary.write_bytes(b"simulator v2")
    built = []

    def one(repo, command, plan, program, index, seed, dest, **kwargs):
        built.append(kwargs["engine"].name)
        return execution.Outcome(program.name, program.family, program.shape, True, "7 cycles", cycles=7)

    monkeypatch.setattr(execution, "_one", one)
    monkeypatch.setattr(execution, "load", lambda repo: type("M", (), {"target": "t", "accepts": ("matmul",),
                                                                        "build": None, "compile": []})())  # fmt: skip
    monkeypatch.setattr(execution, "resolve", lambda repo: None)
    tools = type("Tools", (), {"compile_env": lambda self: {}})()
    with pytest.raises(declarations.PinMismatch):
        execution.run(tmp_path, engine="fake-a", count=2, seed=5, out=tmp_path / "o", tools=tools, sims=sims)
    assert built == []
    report = execution.run(tmp_path, fidelity="cycle-accurate", count=2, seed=5, out=tmp_path / "o", tools=tools,
                           sims=sims)  # fmt: skip
    verdict = execution.verdict(report)
    assert built == ["fake-b", "fake-b"] and verdict["passed"]
    metrics = verdict["metrics"]
    assert (metrics["engine"], metrics["fidelity"]) == ("fake-b", "cycle-accurate")
    assert metrics["engine_choice"]["preferred"] == "fake-a" and metrics["engine_choice"]["rank"] == 1
    assert "not its pinned build" in metrics["engine_choice"]["skipped"][0]["reason"]
    report = execution.run(tmp_path, engine="fake-a", count=2, seed=5, out=tmp_path / "o", tools=tools, sims=sims,
                           unpinned=True)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"] and verdict["metrics"]["engine_build"]["pinned"] is False
    assert verdict["summary"].endswith("; engine build mismatch, not pinned")
    monkeypatch.setattr(execution.Tools, "find", classmethod(lambda cls, *, repo: tools))
    common = [str(tmp_path), "--sims", str(sims), "--verdict", "--seed", "1"]
    assert cli.main(["run", *common, "--engine", "fake-a", "--out", str(tmp_path / "o1")]) == 2
    assert "not its pinned build" in capsys.readouterr().err
    assert cli.main(["run", *common, "--fidelity", "cycle-accurate", "--out", str(tmp_path / "o2")]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["engine"] == "fake-b"
    assert cli.main(["run", *common, "--fidelity", "functional", "--out", str(tmp_path / "o3")]) == 2
    assert "no functional simulator declared" in capsys.readouterr().err


def test_gsim_finds_its_emulator_and_honours_its_receipt(tmp_path, monkeypatch):
    option = declarations.option(DESIGNS / "gemmini" / "sims", "gsim")
    assert option.binaries["emulator"]["env"] == "MERLIN_GEMMINI_GSIM"
    sims = tmp_path / "sims"
    raw = option.to_dict() | {"binaries": {"emulator": {"env": "MERLIN_TESTCHIP_GSIM", "path": "",
                                                        "or": [{"env": "MERLIN_GSIM_EMU_TESTCHIP", "path": ""}]}}}
    _level(sims, "cycle-accurate", raw, target="testchip")
    engine = _engine(sims, "gsim")
    assert engine.fidelity == "cycle-accurate" and engine.driver == "gsim"
    monkeypatch.delenv("MERLIN_TESTCHIP_GSIM", raising=False)
    monkeypatch.delenv("MERLIN_GSIM_EMU_TESTCHIP", raising=False)
    monkeypatch.setenv(gsim.REQUIRE_RECEIPT, "0")
    with raises(engines.ToolsMissing, contains="$MERLIN_TESTCHIP_GSIM is not set"):
        engine.command(None, Path("a.elf"))
    emulator = tmp_path / "emulator"
    emulator.write_bytes(b"model")
    monkeypatch.setenv("MERLIN_GSIM_EMU_TESTCHIP", str(emulator))  # the second place
    assert engine.command(None, Path("a.elf")) == [str(emulator), "a.elf", "+loadmem=a.elf", "+max-cycles=200000000"]
    monkeypatch.setenv(gsim.REQUIRE_RECEIPT, "1")
    with raises(engines.ToolsMissing, contains="no build_receipt.json"):
        engine.binaries(None)
    receipt = {"artifacts": {"binary": {"sha256": hashlib.sha256(b"model").hexdigest()},
                             "firrtl": {"sha256": "f" * 64}}, "schema_version": "merlin.gsim-model-build.v3",
               "commands": [{"stage": "emit", "argv": ["gsim", "--dynamic-clocks", "--dir=/x", "T.fir"]}]}  # fmt: skip
    (tmp_path / "build_receipt.json").write_text(json.dumps(receipt))
    assert engine.binaries(None) == {"emulator": emulator}
    observed = engine.observed_build(None)
    assert observed["firrtl_sha256"] == "f" * 64 and observed["emitter_flags"] == ["--dynamic-clocks"]
    emulator.write_bytes(b"another model")
    with raises(engines.ToolsMissing, contains="describes another binary"):
        engine.binaries(None)


def test_the_shipped_declarations_are_well_formed():
    gemmini = {lv.fidelity: lv for lv in declarations.levels(DESIGNS / "gemmini" / "sims")}
    assert {f: [o.name for o in lv.options] for f, lv in gemmini.items()} == {
        "functional": ["spike"], "cycle-approx": ["spike-timing"], "cycle-accurate": ["gsim", "verilator"],
        "fpga-sim": ["firesim"]}  # fmt: skip
    for lv in gemmini.values():
        assert lv.target == "gemmini"
        for o in lv.options:
            assert o.driver in engines.driver_names() and engines.build(o).fidelity == lv.fidelity
            assert all(len(e["sha256"]) == 64 for e in o.binaries.values())
            assert all(len(s["commit"]) == 40 for s in o.sources)
    accurate = gemmini["cycle-accurate"].options
    assert accurate[0].build["memory_model"] == accurate[1].build["memory_model"] == "mm_magic"
    atlas = {lv.fidelity: lv for lv in declarations.levels(DESIGNS / "atlas" / "sims")}
    assert {f: [o.name for o in lv.options] for f, lv in atlas.items()} == {
        "functional": ["penguin-functional"], "cycle-approx": ["penguin-perfmodel"],
        "cycle-accurate": ["verilator-atlas", "atlas-arc"], "fpga-sim": ["firesim-atlas-tl100", "firesim-atlas"]}  # fmt: skip
    assert all(o.target == "atlas" for lv in atlas.values() for o in lv.options)
    runnable = [o for lv in atlas.values() for o in lv.options if o.driver is not None and not o.unavailable]
    assert [o.name for o in runnable] == ["verilator-atlas", "firesim-atlas-tl100"]
    assert engines.build(runnable[0]).fidelity == "cycle-accurate"
    tl100, historical = atlas["fpga-sim"].options
    assert tl100.run["region"] == "us-east-1" and tl100.run["batch"] == 1
    assert tl100.remote["agfi"] == {"env": "MERLIN_EXT_ATLAS_TL100_AGFI"}  # the host supplies the image id
    assert historical.unavailable and historical.remote is None
    mx = {lv.fidelity: lv for lv in declarations.levels(DESIGNS / "mx_gemmini" / "sims")}
    assert {f: [o.name for o in lv.options] for f, lv in mx.items()} == {
        "functional": ["spike-mx"], "cycle-approx": ["spike-mx-timed"], "cycle-accurate": ["verilator-mx"]}
    for lv in mx.values():
        assert lv.target == "mx_gemmini"
        for o in lv.options:
            assert o.driver in engines.driver_names()
            if o.unavailable:  # not built: it pins no digest
                assert all(e["sha256"] is None for e in o.binaries.values())
                continue
            assert engines.build(o).fidelity == lv.fidelity
            assert all(len(e["sha256"]) == 64 for e in o.binaries.values())
    names = [o.name for lv in [*gemmini.values(), *atlas.values(), *mx.values()] for o in lv.options]
    assert len(names) == len(set(names))  # an engine name picks one option across designs too
    for name in ("gemmini", "atlas", "mx_gemmini"):
        assert "## Simulators" in (DESIGNS / name / "README.md").read_text()


def test_spike_loads_its_extension_by_path_with_the_declared_environment(tmp_path, monkeypatch):
    sims = tmp_path / "sims"
    root = tmp_path / "host"
    (root / "lib").mkdir(parents=True)
    for name in ("spike", "lib/libacc.so"):
        (root / name).write_text(name)
    monkeypatch.setenv("MERLIN_EXT_FAKE", str(root))
    option = {"name": "spike-acc", "driver": "spike", "sources": [],
              "binaries": {"spike": {"env": "MERLIN_EXT_FAKE", "path": "spike", "sha256": "0" * 64},
                           "extension": {"env": "MERLIN_EXT_FAKE", "path": "lib/libacc.so", "sha256": "0" * 64}},
              "run": {"extension": "acc", "memory": "-m0x80000000:0x400000000",
                      "env": {"MODE": "both", "OUT": "{dest}/report.txt"}, "report": "report.txt"}}
    _level(sims, "cycle-approx", option)
    engine = _engine(sims, "spike-acc")
    elf = tmp_path / "job" / "forward.elf"
    assert engine.command(None, elf) == [str(root / "spike"), f"--extlib={root / 'lib/libacc.so'}", "--extension=acc",
                                         "-m0x80000000:0x400000000", str(elf)]  # fmt: skip
    alone = engine.without_extension()
    assert alone.command(None, elf) == [str(root / "spike"), "-m0x80000000:0x400000000", str(elf)]
    assert "--extension=acc" in engine.command(None, elf)
    job = base.Job(elf, tmp_path / "job", "t", None)
    env = engine.env(job)
    assert env["MODE"] == "both" and env["OUT"] == f"{tmp_path / 'job'}/report.txt" and "PATH" in env
    assert engine.profile(job, "") == {}
    job.dest.mkdir()
    (job.dest / "report.txt").write_text("model: 12 commands")
    assert engine.profile(job, "")["report"] == "model: 12 commands"


def test_run_limits_are_declared_per_option_checked_and_held_host_wide(tmp_path, monkeypatch, capsys):
    from merlin.common import cpu_pool

    sims = tmp_path / "sims"
    _level(sims, "cycle-accurate", _option("fake-a", run={"concurrency": 2, "cpus": 3}), _option("fake-b"))
    a, b = _engine(sims, "fake-a"), _engine(sims, "fake-b")
    assert a.limits == (2, 3) and b.limits == (None, 1)
    monkeypatch.setenv(cpu_pool.CPUS_ENV, "8")
    monkeypatch.setenv(cpu_pool.POOL_ENV, str(tmp_path / "cpu-pool"))
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    with a.hold(priority=cpu_pool.GRADE, label="fake-a p0"):
        found = cpu_pool.status()
        assert found["held_cpus"] == 3 and found["limits"] == {"t-fake-a": {"held": 1, "queued": 0}}
        assert a.env(base.Job(Path("x.elf"), tmp_path, "t", None))["OMP_NUM_THREADS"] == "3"
    monkeypatch.setenv("MERLIN_TEST_SIM_BIN", str(tmp_path))
    assert cli.main(["sims", "--sims", str(sims)]) == 0
    assert "runs: at most 2 at once on this host, 3 CPU slot(s) each" in capsys.readouterr().out
    for bad in ({"concurrency": 0}, {"cpus": "2"}, {"concurrency": 1.5}, {"cpus": True}):
        _level(sims, "cycle-accurate", _option("fake-a", run=bad))
        with raises(ValueError, contains="must be a positive integer"):
            declarations.levels(sims)
        assert cli.main(["sims", "--sims", str(sims), "--check"]) == 1
    assert "run.cpus must be a positive integer" in capsys.readouterr().err


def test_the_shipped_rtl_simulators_declare_their_host_limits():
    for design, name in (("gemmini", "gsim"), ("gemmini", "verilator"), ("atlas", "verilator-atlas"),
                         ("mx_gemmini", "verilator-mx")):  # fmt: skip
        concurrency, cpus = base.run_limits(declarations.option(DESIGNS / design / "sims", name).run)
        assert concurrency and 1 <= concurrency <= 32 and cpus >= 1


def test_busy_units_are_read_from_a_text_report_and_classified_by_the_declaration(tmp_path):
    option = declarations.option(DESIGNS / "mx_gemmini" / "sims", "spike-mx-timed")
    (tmp_path / "gemmini-perf.txt").write_text(  # an MX-Gemmini run of a 23x10x18 product, abridged
        "gemmini perf [mx_rocket]: 24 commands, 0 loops, 4 fences; last activity 1212; host stalled 636 cycles\n"
        "  mesh: 4 tiles, 92 busy cycles; VPU: 0 commands\n"
        "  memory: L2 89 hits (27 on a pending fill), 7 misses; bus busy 162, DRAM busy 240 cycles\n")
    job = engines.Job(tmp_path / "p.elf", tmp_path, "mx_gemmini", None)
    assert engines.build(option).profile(job, "")["busy_cycles"] == {"mesh": 92, "bus": 162, "dram": 240}
    raw = {"name": "x", "driver": None}
    where = {"fidelity": "cycle-approx", "target": "t", "file": tmp_path / "f.json", "rank": 0}
    for run, message in (({"units": {"magic": []}}, "run.units names ['magic']"),
                         ({"placement_cycles": -1}, "run.placement_cycles is a number of cycles"),
                         ({"busy": {"mesh": "busy"}}, "needs one group")):
        with raises(ValueError, contains=message):
            declarations.Option.parse({**raw, "run": run}, **where)


def test_advisory_runner_only_accepts_checked_results_for_the_declared_engine(tmp_path, monkeypatch):
    sims = tmp_path / "renamed" / "sims"
    profile = {"interface": "jsonl", "model": "sample", "runner": "measure"}
    option = {"name": "estimate", "driver": None, "run": {"profile": profile}}
    _level(sims, "functional", option, target="independent")
    row, = declarations.survey(None, [sims])
    assert not row["chosen"] and row["pin"] == "declared" and row["profile"] == "jsonl"
    with pytest.raises(engines.ToolsMissing):
        declarations.choose("independent", engine="estimate", unpinned=True, sims=sims)

    monkeypatch.setenv("MERLIN_BENCHMARKS", str(tmp_path))
    (tmp_path / "measure").write_text("runner")
    receipt = {"model": "sample", "model_sha256": "a" * 64, "workload": "dot", "checked": True}
    monkeypatch.setattr(profiling, "execute", lambda argv: json.dumps(receipt))
    assert profiling.benchmarks(profile, tmp_path, "dot")["records"] == [receipt]
    for key, wrong in (("model", "other"), ("checked", False), ("workload", "copy"), ("model_sha256", "")):
        original = receipt[key]
        receipt[key] = wrong
        with pytest.raises(ValueError, match="mismatched"):
            profiling.benchmarks(profile, tmp_path, "dot")
        receipt[key] = original
    profile["runner"] = "../measure"
    _level(sims, "functional", option, target="independent")
    with pytest.raises(ValueError, match="relative benchmark runner"):
        declarations.option(sims, "estimate")
