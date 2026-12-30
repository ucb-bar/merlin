"""Check the promotion, executable and hardware boundaries without contacting an FPGA."""

from contextlib import nullcontext

import pytest

from merlin.common.digest import sha256_file
from merlin.oot.grading import frozen
from merlin.oot.grading.measurement import design_identity, read, write
from merlin.oot.repository import versions


@pytest.fixture
def promoted(tmp_path, monkeypatch):
    monkeypatch.delenv("MERLIN_LOOP_WORKSPACE", raising=False)
    monkeypatch.delenv("MERLIN_ALLOW_FPGA", raising=False)
    run, design, compiler = (tmp_path / name for name in ("run", "design", "compiler"))
    for path in (run / "final", design / "spec", design / "sims", compiler):
        path.mkdir(parents=True)
    write(design / "sims/fpga-sim.json", {
        "schema": "merlin.oot.sims", "target": "prototype", "fidelity": "fpga-sim",
        "options": [dict(name="firesim", driver="firesim", about="test", sources=[], build={}, binaries={},
                         run={"batch": 3}, remote={"agfi": "agfi-a", "hw_config": "test", "host_mhz": 100.0})],
    })
    write(compiler / "merlin-oot.json", {"target": "prototype"})
    repo = run / "oot.git"
    versions.init(repo)
    revision = versions.commit(repo, compiler, "candidate")
    versions.tag(repo, "construction", "frozen", revision)
    verdict = dict(passed=True, artifacts=[], checks=[], metrics_by_tier={"functional": {}})
    for case in ("a", "b", "c", "d"):
        path = run / "final" / f"{case}.elf"
        path.write_bytes(case.encode())
        verdict["checks"].append(dict(name=f"functional/{case}", passed=True))
        verdict["artifacts"].append(dict(path=str(path), sha256=sha256_file(path), run=f"fpga-run-elf {path} {case}"))
    write(run / "final" / f"{revision}.json", verdict)
    stage = dict(commit=revision, name="construction", status="done")
    final = dict(commit=revision, stage=stage["name"], passed=True, verdict=verdict, checks="4/4", tiers=["functional"])
    write(run / "stages.json", dict(status="done", stages=[stage], incumbent={"commit": revision},
                                     design_identity=design_identity(design / "spec"), final=final))
    return dict(run=run, design=design, out=tmp_path / "evaluation")


def test_archived_design_with_find_style_paths_still_requires_all_pins(promoted):
    run, design = promoted["run"], promoted["design"]
    record = read(run / "stages.json")
    del record["design_identity"]
    write(run / "stages.json", record)
    spec = design / "spec/config.py"
    spec.write_text("width = 16")
    snapshot = run.parent / "files.sha256"
    pins = "".join(f"{sha256_file(p)}  ./{p.relative_to(run.parent)}\n"
                   for p in (spec, design / "sims/fpga-sim.json"))
    snapshot.write_text(pins)
    frozen._verify_design(run, design)
    snapshot.write_text(pins + pins.replace("  ./", "  "))
    with pytest.raises(ValueError, match="duplicate"):
        frozen._verify_design(run, design)
    snapshot.write_text(pins)
    spec.write_text("width = 8")
    with pytest.raises(ValueError, match="source snapshot"):
        frozen._verify_design(run, design)


def test_frozen_rejects_development_changed_payload_and_unpromoted_grade(promoted, monkeypatch):
    with monkeypatch.context() as env:
        env.setenv("MERLIN_LOOP_WORKSPACE", "1")
        with pytest.raises(ValueError, match="evaluator-only"):
            frozen.evaluate(**promoted)
    run = promoted["run"]
    (run / "final/a.elf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        frozen.evaluate(**promoted)
    record = read(run / "stages.json")
    record["final"]["commit"] = "0" * 40
    write(run / "stages.json", record)
    with pytest.raises(ValueError, match="promoted compiler"):
        frozen.evaluate(**promoted)


def test_frozen_grade_cannot_drop_an_entire_tier(promoted):
    path = promoted["run"] / "stages.json"
    row = read(path)
    row["evaluation"] = {"tiers": ["functional", "replay-performance"]}
    write(path, row)
    with pytest.raises(ValueError, match="pre-authoring tier list"):
        frozen.evaluate(**promoted)


def test_review_then_resume_exact_batches_and_verify_pins(promoted, monkeypatch):
    from dataclasses import replace

    from tests.unit.oot.test_oot_firesim import engine_with, passing

    device, _ = engine_with(passing, monkeypatch)
    device.option = replace(device.option, target="prototype")
    submit = device.execute
    batches = []

    def execute(tools, jobs, timeout_s):
        batches.append([job.elf.read_bytes() for job in jobs])
        if len(batches) == 2:
            raise RuntimeError("interrupted")
        submit(tools, jobs, timeout_s)

    monkeypatch.setattr(frozen, "engine", lambda *args, **kwargs: device)
    monkeypatch.setattr(device, "execute", execute)
    monkeypatch.setattr(device, "hold", lambda **kwargs: nullcontext())
    with pytest.raises(ValueError, match="review"):
        frozen.evaluate(**promoted, execute=True)
    assert frozen.evaluate(**promoted)["timed"] == 0
    with pytest.raises(ValueError, match="MERLIN_ALLOW_FPGA"):
        frozen.evaluate(**promoted, execute=True)
    monkeypatch.setenv("MERLIN_ALLOW_FPGA", "1")
    with pytest.raises(RuntimeError, match="interrupted"):
        frozen.evaluate(**promoted, execute=True)
    assert frozen.evaluate(**promoted)["timed"] == 3
    assert frozen.evaluate(**promoted, execute=True)["complete"]
    assert batches == [[b"a", b"b", b"c"], [b"d"], [b"d"]]
    saved = promoted["out"] / "receipts/0000/result.json"
    result = read(saved)
    write(saved, result | {"cycles": 1})
    with pytest.raises(ValueError, match="hardware log"):
        frozen.evaluate(**promoted)
    del result["profile"]["agfi"]
    write(saved, result)
    with pytest.raises(ValueError, match="unmatched FPGA"):
        frozen.evaluate(**promoted)


def test_reject_changed_spec_and_omitted_tier(promoted):
    design = promoted["design"]
    (design / "spec/isa.py").write_text("# different design")
    with pytest.raises(ValueError, match="design or FPGA"):
        frozen.evaluate(**promoted)
    record = read(promoted["run"] / "stages.json")
    record["final"]["tiers"].append("missing")
    write(promoted["run"] / "stages.json", record)
    with pytest.raises(ValueError, match="declared tiers"):
        frozen.evaluate(**promoted)


def test_firesim_replay_checks_logged_measurements_and_duplicate_results(promoted, monkeypatch):
    from tests.unit.oot.test_oot_firesim import engine_with, passing

    device, wrapper = engine_with(passing, monkeypatch)
    monkeypatch.setattr(frozen, "engine", lambda *args, **kwargs: device)
    monkeypatch.setattr(device, "hold", lambda **kwargs: nullcontext())
    from dataclasses import replace
    device.option = replace(device.option, target="prototype")
    monkeypatch.setenv("MERLIN_ALLOW_FPGA", "1")
    assert not frozen.evaluate(**promoted)["complete"]
    report = frozen.evaluate(**promoted, execute=True)
    assert len(wrapper.calls) == 2
    assert [case["fpga_cycles"] for case in report["cases"]] == [678] * 4
    directory = promoted["out"] / "receipts/0000"
    # A different slot in this same batch passed on identical hardware with the
    # same cycle count. Replacing the whole remote receipt must still fail.
    result = directory / "result.json"
    original = read(result)
    other = directory.with_name("0001")
    for file in ("firesim.slot", "firesim.log"):
        (directory / file).rename(directory / (file + ".saved"))
        (directory / file).write_bytes((other / file).read_bytes())
    write(result, read(other / "result.json") | {key: original[key] for key in ("name", "elf_sha256")})
    with pytest.raises(ValueError, match="boot image"):
        frozen.evaluate(**promoted)
    write(result, original)
    for file in ("firesim.slot", "firesim.log"):
        (directory / (file + ".saved")).replace(directory / file)
    log = directory / "firesim.log"
    log.write_text(log.read_text() + "merlin-oot-run cycles=1 mismatches=0\n")
    with pytest.raises(ValueError, match="changed FPGA"):
        frozen.evaluate(**promoted)
    result = directory / "result.json"
    write(result, read(result) | {"log_sha256": sha256_file(log)})
    with pytest.raises(ValueError, match="hardware log"):
        frozen.evaluate(**promoted)


def test_incomplete_comparison_does_not_report_a_geomean():
    plan = dict(commit="example", cases=[
        dict(name=name, tier="historical", reference_cycles=100) for name in ("a", "b")
    ])
    results = {"a": dict(passed=True, cycles=102), "b": dict(passed=False, cycles=5)}
    for status, outcome in (("failed", results["b"]), ("untimed", dict(passed=True, cycles=None))):
        results["b"] = outcome
        report = frozen.summary(plan, results)
        assert report["cases"][1]["status"] == status
        assert report["paired"] == report["within_2pct"] == 1
        assert report["historical_speedup"] is None
    results["b"] = dict(passed=True, cycles=103)
    report = frozen.summary(plan, results)
    assert report["complete"] and report["within_2pct"] == 1
    assert report["historical_speedup"] == round(100 / (102 * 103) ** 0.5, 3)


def test_linked_session_must_match_the_promoted_tree_and_output_check(promoted):
    from merlin.oot.grading import session
    from merlin.oot.grading.measurement import FIRST_PROTOCOL

    run = promoted["run"]
    _, _, tree, _ = frozen._promotion(run)
    path = run / "final/a.elf"
    harness = path.with_name("session.c")
    harness.write_text("checked")
    declaration = dict(schema=session.SCHEMA, name="decode", bundle_sha256="1" * 64, oracle_sha256="2" * 64,
                       repeats={"prefill": 1, "decode": 2})
    receipt = dict(compiler_sha256=tree, elf_sha256=sha256_file(path), declaration=declaration,
                   harness_sha256=sha256_file(harness), phase_sha256=["3" * 64, "4" * 64])
    metrics = dict(engine_build=dict(pinned=True), session=receipt, invocation_protocol=FIRST_PROTOCOL,
                   fidelity="cycle-approx", cycles_by_program={"decode": 111})
    verdict = dict(artifacts=[dict(path=str(path), run=f"fpga-run-elf {path} decode", sha256=sha256_file(path))],
                   checks=[dict(name="model-session/decode", passed=True)],
                   metrics_by_tier={"model-session": metrics})
    (_, row), = frozen._independent(run, verdict, tree)
    assert row["session"]["declaration"] == declaration
    with pytest.raises(ValueError, match="linked session"):
        list(frozen._independent(run, verdict, "0" * 64))
    harness.write_text("unchecked")
    with pytest.raises(ValueError, match="linked session"):
        list(frozen._independent(run, verdict, tree))


def test_native_evaluation_uses_the_frozen_target_without_a_manifest(promoted):
    run = promoted["run"]
    record = read(run / "stages.json")
    record["evaluation"] = {"native_target": "prototype"}
    write(run / "stages.json", record)
    with pytest.raises(ValueError, match="executable compile"):
        frozen.evaluate(**promoted)
    compiler = run.parent / "compiler"
    (compiler / "merlin-oot.json").unlink()
    entry = compiler / "compile"
    entry.write_text("#!/bin/sh\nexit 1\n")
    entry.chmod(0o755)
    revision = versions.commit(run / "oot.git", compiler, "native")
    versions.tag(run / "oot.git", "native", "frozen", revision)
    record["incumbent"]["commit"] = revision
    record["stages"] = [dict(name="native", status="done", commit=revision)]
    record["final"].update(commit=revision, stage="native")
    write(run / "final" / f"{revision}.json", record["final"]["verdict"])
    write(run / "stages.json", record)
    assert frozen.evaluate(**promoted)["total"] == 4


def test_pending_session_is_bound_to_input_and_cannot_award_a_numerical_pass(promoted, monkeypatch):
    from merlin.oot.grading import session
    from merlin.oot.grading.measurement import FIRST_PROTOCOL

    run = promoted["run"]
    revision, _, tree, _ = frozen._promotion(run)
    record = read(run / "stages.json")
    final = record["final"]
    final["tiers"].append("session-link")
    final["pending_fpga"] = ["model-session"]
    record["evaluation"] = dict(session_mode="fpga", session_input_sha256="a" * 64)
    path = run / "final/session.elf"
    path.write_bytes(b"session")
    harness = path.with_name("session.c")
    harness.write_text("checked")
    spec = dict(schema=session.SCHEMA, name="stateful", bundle_sha256="1" * 64, oracle_sha256="2" * 64,
                repeats={"prefill": 1, "decode": 2})
    receipt = dict(compiler_sha256=tree, elf_sha256=sha256_file(path), declaration=spec, input_sha256="b" * 64,
                   harness_sha256=sha256_file(harness), phase_sha256=["3" * 64, "4" * 64])
    verdict = final["verdict"]
    verdict["artifacts"].append(dict(path=str(path), kind="session-link", sha256=sha256_file(path)))
    link = dict(session=receipt, evaluation="pending_fpga", invocation_protocol=FIRST_PROTOCOL)
    verdict["metrics_by_tier"]["session-link"] = link

    def save():
        write(run / "stages.json", record)
        write(run / "final" / f"{revision}.json", verdict)

    save()
    with pytest.raises(ValueError, match="pre-authoring"):
        frozen.evaluate(**promoted)
    receipt["input_sha256"] = record["evaluation"]["session_input_sha256"]
    link["cycles_by_program"] = {"stateful": 1}
    save()
    with pytest.raises(ValueError, match="numerical credit"):
        frozen.evaluate(**promoted)
    del link["cycles_by_program"]
    save()
    monkeypatch.setenv("MERLIN_FIRESIM_MAX_CYCLES", "100")
    with pytest.raises(ValueError, match="MAX_CYCLES"):
        frozen.evaluate(**promoted)
    monkeypatch.setenv("MERLIN_FIRESIM_MAX_CYCLES", "none")
    report = frozen.evaluate(**promoted)
    assert not report["complete"] and report["total"] == 5 and report["timed"] == 0
    assert final["checks"] == "4/4"
    stateful = report["cases"][-1]
    assert stateful["status"] == "pending" and stateful["name"] == "model-session/stateful"
    assert stateful["model_cycles"] is stateful["fpga_cycles"] is None
    assert stateful["simulation"] == "not_run"


def test_stock_replay_requires_a_real_executed_window_even_when_timing_is_unsupported(tmp_path):
    from merlin.oot.grading import measurement as m, historical_cases, historical_libraries

    root = tmp_path / "stock"
    root.mkdir()
    engine = dict(pinned=True, sha256={"model": "a" * 64}, build={"feature_engine_sha256": "b" * 64})
    common = dict(engine=engine, protocol=m.WARM_PROTOCOL)
    coverage = tmp_path / "historical-coverage.json"
    write(tmp_path / m.INDEX, dict(identity=dict(**common, toolchains=["toolchain"])))
    identity = dict(**common, inventory_sha256=historical_libraries.INVENTORY_SHA256,
                    catalog_sha256=historical_cases.CATALOG_SHA256, programs=["sample"], toolchain="toolchain")
    measurement = m.open_measurement(root, identity)
    systems = {}
    replay = [(None, dict(name="historical/sample", protocol=m.WARM_PROTOCOL, useful_macs=16))]
    for system, cycles in zip(historical_libraries.SYSTEMS, (None, 15), strict=True):
        directory = root / system / "sample"
        directory.mkdir(parents=True)
        elf = directory / "forward.elf"
        elf.write_bytes(system.encode())
        digest = sha256_file(elf)
        scope = dict(begin_pc=10, end_pc=20, occurrence=0, elf_sha256=digest)
        report = directory / "timing.json"
        timing = dict(model_sha256=engine["sha256"]["model"], feature_engine_sha256="b" * 64,
                      execution_completed=True, functional_status="PASS", raw_functional_exit_code=0,
                      elf_sha256=digest, scope_binding=scope, counter_windows=[scope],
                      timing_complete=cycles is not None, estimated_cycles=cycles)
        write(report, timing)
        outcome = frozen.Outcome("sample", "example", {}, True, cycles=cycles, elf=str(elf),
                                 sha256=digest, profile={"report": str(report)})
        measurement.finish(system, 0, "sample", outcome)
        systems[system] = {"sample": dict(passed=True, elf_sha256=digest, cycles=cycles)}
    libraries = root / "libraries.json"
    write(libraries, dict(schema="merlin.historical_library_replay", systems=systems, **identity))
    assert [row["model_cycles"] for _, row in frozen._controls(libraries, replay, coverage)] == [None, 15]
    for field, changed in (("estimated_cycles", 14), ("model_sha256", "c" * 64),
                           ("execution_completed", False), ("counter_windows", [])):
        write(report, dict(timing, **{field: changed}))
        with pytest.raises(ValueError, match="invalid simulator evidence"):
            list(frozen._controls(libraries, replay, coverage))
    write(report, timing)
    elf.write_bytes(b"other executable")
    with pytest.raises(ValueError, match="invalid frozen ELF"):
        list(frozen._controls(libraries, replay, coverage))


def test_reference_summary_cannot_change_the_denominator(tmp_path):
    from merlin.oot.grading import measurement as m, historical_cases

    case = tmp_path / "one"
    case.mkdir()
    elf = case / "forward.elf"
    elf.write_bytes(b"reference")
    digest = sha256_file(elf)
    engine = dict(pinned=True, sha256={"model": "a" * 64}, build={"feature_engine_sha256": "b" * 64})
    scope = dict(begin_pc=10, end_pc=20, occurrence=0, elf_sha256=digest)
    write(case / "spike-timing.json", dict(
        model_sha256="a" * 64, feature_engine_sha256="b" * 64, execution_completed=True,
        functional_status="PASS", raw_functional_exit_code=0, elf_sha256=digest,
        scope_binding=scope, counter_windows=[scope], timing_complete=True, estimated_cycles=500))
    catalog = tmp_path / "cases.json"
    write(catalog, dict(cases=[dict(case_id="one", family="pair")]))
    row = dict(passed=True, elf_sha256=digest, cycles=500, family="pair", firesim_cycles=520)
    manifest = dict(schema=historical_cases.REFERENCE_SCHEMA, catalog_sha256=sha256_file(catalog),
                    engine=engine, protocol=m.WARM_PROTOCOL, cases={"one": row})
    reference = tmp_path / "historical-reference.json"
    write(reference, manifest)
    write(case / "outcome.json", dict(row, engine=engine))
    assert frozen.checked_reference(reference, catalog, engine) == manifest
    row["firesim_cycles"] += 1
    write(reference, manifest)
    with pytest.raises(ValueError, match="disagrees"):
        frozen.checked_reference(reference, catalog, engine)
    row["cycles"] += 1
    write(reference, manifest)
    write(case / "outcome.json", dict(row, engine=engine))
    with pytest.raises(ValueError, match="invalid simulator"):
        frozen.checked_reference(reference, catalog, engine)


def test_scored_replay_binds_inputs_and_engine_without_requiring_identical_timings():
    from merlin.oot.grading import measurement as m

    original = dict(cycles_by_program={"a": 24, "b": 100}, engine_build={"pinned": True},
                    fidelity="cycle-approx", workload_sha256="a" * 64, invocation_protocol=m.WARM_PROTOCOL)
    stage = dict(plan={"objective": {"tier": "speed"}}, measured={"speed": original})
    replay = dict(original, cycles_by_program={"a": 23, "b": 99})
    verdict = dict(metrics_by_tier={"replay-speed": replay},
                   checks=[{"name": "replay-speed/a"}, {"name": "replay-speed/b"}])
    assert frozen._verified_replays(stage, verdict) == {"speed": {"a": -1, "b": -1}}
    with pytest.raises(ValueError, match="objective"):
        m.verify_replays(stage, {"metrics_by_tier": {}}, required=True)
    for replacement in (dict(workload_sha256="b" * 64), dict(invocation_protocol=m.FIRST_PROTOCOL),
                        dict(engine_build={"pinned": False}), dict(cycles_by_program={"a": 23}),
                        dict(cycles_by_program={"a": 0, "b": 99}), dict(cycles_by_program={"a": True, "b": 99})):
        verdict["metrics_by_tier"]["replay-speed"] = replay | replacement
        with pytest.raises(ValueError, match="frozen replay changed"):
            frozen._verified_replays(stage, verdict)
    stage["plan"]["objective"]["also"] = ["other"]
    with pytest.raises(ValueError, match="objective"):
        frozen._verified_replays(stage, verdict)


@pytest.mark.parametrize("passed", [None, False])
def test_only_a_case_that_passed_reaches_the_fpga(promoted, passed):
    run = promoted["run"]
    _, _, tree, final = frozen._promotion(run)
    verdict = read(next((run / "final").glob("*.json")))
    assert len(list(frozen._independent(run, verdict, tree))) == 4
    verdict["checks"][1]["passed"] = passed
    with pytest.raises(ValueError, match="incomplete qualification case"):
        list(frozen._independent(run, verdict, tree))
