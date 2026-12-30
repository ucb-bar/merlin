import json

from tests.assertions import raises

from merlin.common.digest import sha256_file
from merlin.oot.grading import image_panel, panel, phase, run


def test_case_floor_refuses_regression_even_when_the_average_improves():
    candidate = run.RunReport("spike-timing", 0)
    baseline = run.RunReport("spike-timing", 0)
    candidate.results = [run.Outcome("fast", "convolution", {}, True, cycles=10),
                         run.Outcome("slow", "convolution", {}, True, cycles=110)]
    baseline.results = [run.Outcome(name, "convolution", {}, True, cycles=100) for name in ("fast", "slow")]
    result = run.verdict(candidate, baseline)
    assert result["passed"] and result["metrics"]["speedup"] > 2
    panel._case_floor(result, ["fast", "slow"], 0.99)
    assert not result["passed"] and "slow" in result["checks"][-1]["detail"]
    assert result["metrics"]["below_floor_paired_speedup"] == result["metrics"]["speedup"]
    candidate.results.pop()
    result = run.verdict(candidate, baseline)
    panel._case_floor(result, ["fast", "slow"], 0.99)
    assert "below_floor_paired_speedup" not in result["metrics"]


def test_image_panel_binds_checked_issue_to_the_preparation_facts(tmp_path):
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    panel = {"facts_sha256": sha256_file(facts)}
    image_panel._check_facts(panel, tmp_path)
    facts.write_text('{"changed": true}')
    for folder in (None, tmp_path):
        with raises(ValueError, contains="RTL facts"):
            image_panel._check_facts(panel, folder)


def test_image_checker_cannot_credit_incomplete_or_inconsistent_runs():
    from merlin.common.digest import sha256_bytes
    from merlin.runtime.device_image import DeviceImage

    image = DeviceImage({}, {}, b"code", "compiled")
    result = {"passed": True, "summary": "ok", "cycles": 7, "memory_exact": True, "timing_scope": "device"}

    def check(**updates):
        return image_panel._checked_run(result | updates, image, [b"answer"], "runner", False)

    assert check() == result
    assert check(passed=False)["cycles"] is None
    assert check(image_sha256=sha256_bytes(image.code), golden_sha256=[sha256_bytes(b"answer")])["passed"]
    for field, wrong in (("passed", 1), ("completed", False), ("cycles", True), ("cycles", 0),
                         ("memory_exact", False), ("timing_scope", "host"), ("interlocked", True),
                         ("actual_memory_sha256", "unexpected"), ("compile_sha256", "other"),
                         ("runner_sha256", "other"), ("image_sha256", "other"), ("golden_sha256", [])):
        with raises(ValueError, contains="image"):
            check(**{field: wrong})


def test_image_speedup_requires_paired_positive_timings_and_checks_each_program(tmp_path):
    source = tmp_path / "panel"
    source.write_text("paired")

    def result(**cycles):
        rows = {name: {"passed": True, "cycles": value, "summary": "exact"} for name, value in cycles.items()}
        return image_panel.result_record(source, source, "runner", rows, interlocked=False)

    baseline = result(a=100, b=100)
    candidate = result(b=101, a=25)
    image_panel._speedup(baseline, candidate, min_case_speedup=1)
    assert not candidate["passed"] and "b" in candidate["checks"][-1]["detail"]
    assert candidate["metrics"]["speedup"] > 1
    assert candidate["metrics"]["speedup_by_program"] == {"a": 4, "b": 100 / 101}
    exact = result(a=100, b=100)
    image_panel._speedup(baseline, exact, min_case_speedup=1)
    assert exact["passed"] and exact["metrics"]["speedup"] == 1
    for field in ("panel_sha256", "runner_sha256", "checker_sha256"):
        with raises(ValueError, contains=field):
            image_panel._speedup(baseline, exact | {field: "different"})
    with raises(ValueError, contains="complete exact timing"):
        image_panel._speedup(baseline, result(a=25))
    for bad in (None, False, 0, -1, 2.5):
        with raises(ValueError, contains="positive cycle counts"):
            image_panel._speedup(baseline, result(a=25, b=bad))

    guarded = result(a=50, b=5000)
    image_panel._speedup(baseline, guarded, min_case_speedup=1, check_only={"b"})
    assert guarded["passed"] and guarded["metrics"]["speedup"] == 2
    assert guarded["metrics"]["speedup_by_program"] == {"a": 2}
    assert guarded["metrics"]["cycles_by_program"]["b"] == 5000
    rejected = result(a=50, b=None)
    rejected["passed"] = False
    image_panel._speedup(baseline, rejected, check_only={"b"})
    assert not rejected["passed"] and "speedup" not in rejected["metrics"]
    with raises(ValueError, contains="scored case"):
        image_panel._speedup(baseline, result(a=25, b=30), check_only={"a", "b"})


def test_qualified_timing_checks_complete_roster_and_elf_identity(tmp_path):
    catalog = tmp_path / "panel.json"
    catalog.write_text(json.dumps({"families": {"convolution": ["window", "strided"]}}))
    engine = {"pinned": True, "build": "test"}
    receipt = tmp_path / "baseline.json"
    outcomes = []
    for index, name in enumerate(("window", "strided"), start=1):
        elf = tmp_path / f"{name}.elf"
        elf.write_bytes(name.encode())
        digest = sha256_file(elf)
        timing = tmp_path / f"{name}.json"
        timing.write_text(json.dumps({"execution_completed": True, "timing_complete": True,
                                      "estimated_cycles": index, "elf_sha256": digest}))
        outcomes.append(run.Outcome(name, "convolution", {}, True, cycles=index, elf=str(elf), sha256=digest,
                                    profile={"report": str(timing)}))
    options = {"catalog": catalog, "family": "convolution", "engine": engine}
    with raises(ValueError, contains="cover every case"):
        panel.publish_qualified_baseline(receipt, outcomes=outcomes[:1], **options)
    assert not receipt.exists()
    panel.publish_qualified_baseline(receipt, outcomes=outcomes, **options)
    read = {"panel_sha256": sha256_file(catalog), "family": "convolution", "engine": engine}
    assert panel.qualified_baseline(receipt, **read)["strided"]["cycles"] == 2
    with raises(ValueError, contains="different timing panel, engine, or protocol"):
        panel.qualified_baseline(receipt, **(read | {"engine": {"pinned": True, "build": "other"}}))
    outcomes[1].cycles = 1
    with raises(ValueError, contains="evidence differs"):
        panel.publish_qualified_baseline(receipt, outcomes=outcomes, **options)


def test_qualified_phase_is_bound_to_entire_capture(tmp_path):
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    engine = {"pinned": True, "build": "test"}
    receipt = tmp_path / "baseline.json"
    elf = tmp_path / "forward.elf"
    elf.write_bytes(b"forward")
    digest = sha256_file(elf)
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"execution_completed": True, "timing_complete": True,
                                  "estimated_cycles": 23, "elf_sha256": digest}))
    result = run.Outcome("forward", "whole_phase", {}, True, cycles=23, elf=str(elf), sha256=digest,
                         profile={"report": str(timing)})
    panel.publish_baseline(receipt, roster_sha256=sha256_file(bundle), family="whole-phase",
                           roster=["forward"], engine=engine, outcomes=[result])
    assert phase._phase_baseline(tmp_path, receipt, engine, ["forward"])["forward"]["cycles"] == 23
    with raises(ValueError, contains="cover every captured phase"):
        phase._phase_baseline(tmp_path, receipt, engine, ["forward", "decode"])
    bundle.write_text('{"changed": true}')
    with raises(ValueError, contains="different timing panel"):
        phase._phase_baseline(tmp_path, receipt, engine, ["forward"])


def test_invocation_context_is_part_of_baseline_identity(tmp_path):
    from merlin.oot.grading import measurement

    first = measurement.invocation_protocol("first", default_warm=True)
    warm = measurement.invocation_protocol("warm", default_warm=False)
    assert first != warm
    assert measurement.invocation_protocol(None, default_warm=True) == warm
    assert measurement.invocation_protocol(None, default_warm=False) == first
    with raises(ValueError, contains="expected first or warm"):
        measurement.invocation_protocol("unknown", default_warm=False)
    path = tmp_path / "baseline.json"
    engine = {"pinned": True}
    keys = dict(panel_sha256="test", family="dense", engine=engine)
    row = dict(passed=True, cycles=23, elf_sha256="a" * 64, timing_sha256="b" * 64)
    measurement.write(path, dict(schema=panel.QUALIFIED_BASELINE, **keys, protocol=first, cases={"case": row}))
    assert panel.qualified_baseline(path, **keys, protocol=first)["case"]["cycles"] == 23
    with raises(ValueError, contains="protocol"):
        panel.qualified_baseline(path, **keys)
