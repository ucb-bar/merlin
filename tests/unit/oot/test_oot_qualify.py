"""Model qualification without an engine: sites, their choice, the model's operands, and the verdict."""

import threading
from pathlib import Path

import numpy as np
from oot_fixtures import fake_sims, make_compiler

from merlin.api import prepare
from merlin.oot import cli
from merlin.oot.grading import qualify
from merlin.oot.grading import run as execution
from merlin.verification import reference

BUNDLE = Path(__file__).resolve().parents[2] / "fixtures" / "frontend" / "int8"


def _sites():
    (program,) = prepare(BUNDLE)
    module = reference.parse(program.prepared_text)
    return module, qualify.sites(module, program.name)


def test_the_bundle_contractions_are_the_sites():
    _, found = _sites()
    assert [(s.name, s.shape, s.macs) for s in found] == [
        ("forward.matmul_0", (16, 27, 4), 1728),
        ("forward.matmul_1", (16, 4, 4), 256),
        ("forward.matmul_2", (16, 4, 2), 128),
    ]


def test_sites_are_chosen_by_seed_distinct_shapes_first_and_within_bounds():
    found = [qualify.Site("p", f"r{i}", i, shape) for i, shape in
             enumerate([(4, 4, 4), (4, 4, 4), (4, 4, 4), (2, 8, 8), (64, 64, 64), (2, 4, 4, 4)])]  # fmt: skip
    chosen, skipped = qualify.choose(found, 2, seed=7, max_macs=1000)
    assert {s.shape for s in chosen} == {(4, 4, 4), (2, 8, 8)}
    assert [s.index for s in chosen] == sorted(s.index for s in chosen)
    assert qualify.choose(found, 2, seed=7, max_macs=1000)[0] == chosen
    reasons = {s["site"]: s["reason"] for s in skipped}
    assert reasons["p.r4"] == "above 1000 MACs" and reasons["p.r5"] == "batched"
    assert sorted(reasons.values()).count("not drawn") == 2
    assert len(qualify.choose(found, 9, seed=7, max_macs=1000)[0]) == 4


def test_operands_come_from_the_model_else_from_the_seed(tmp_path):
    module, found = _sites()
    qualify.capture(BUNDLE, "forward", module, found, seed=1)
    assert [s.data for s in found] == ["model"] * 3
    assert [tuple(x.shape for x in s.inputs) for s in found] == [((16, 27), (27, 4)), ((16, 4), (4, 4)),
                                                                 ((16, 4), (4, 2))]  # fmt: skip
    assert all(x.dtype == np.int8 for s in found for x in s.inputs)
    _, again = _sites()
    qualify.capture(tmp_path / "no-bundle", "forward", module, again[:1], seed=1)
    assert again[0].data == "random" and again[0].inputs[0].shape == (16, 27)


def _two_programs():
    """The fixture's sites, and the same shapes in a second program the bundle does not hold (seeded operands)."""
    module, found = _sites()
    other = [qualify.Site("other", s.region, s.index, s.shape) for s in found]
    return {"forward": module, "other": module}, found + other


def test_programs_are_captured_at_once_with_the_operands_of_a_serial_capture(monkeypatch):
    modules, serial = _two_programs()
    for name, module in modules.items():
        qualify.capture(BUNDLE, name, module, [s for s in serial if s.program == name], seed=5)
    held = []
    slot = qualify.cpu_pool.slot

    def recording(cpus=1, *, priority, label=""):
        held.append((priority, label))
        return slot(cpus, priority=priority, label=label)

    monkeypatch.setattr(qualify.cpu_pool, "slot", recording)
    _, chosen = _two_programs()
    qualify.capture_all(BUNDLE, modules, chosen, 5, jobs=2)
    assert [s.data for s in chosen] == [s.data for s in serial] == ["model"] * 3 + ["random"] * 3
    assert all(np.array_equal(a, b) for s, t in zip(chosen, serial) for a, b in zip(s.inputs, t.inputs))
    assert sorted(held) == [(qualify.cpu_pool.PREPARE, "capture forward"), (qualify.cpu_pool.PREPARE, "capture other")]
    # Both programs are in flight together: a serial capture would never reach the barrier twice.
    barrier = threading.Barrier(2, timeout=10)
    monkeypatch.setattr(qualify, "capture", lambda *args: barrier.wait())
    qualify.capture_all(BUNDLE, modules, chosen, 5, jobs=2)


def test_the_verdict_names_model_sites_and_feeds_their_operands(tmp_path, monkeypatch):
    repo = make_compiler(tmp_path / "r")
    seen = {}

    class Tools:
        def command(self, *args, **kwargs):
            return ["engine"]

        def compile_env(self):
            return {}

    def build(repo, command, plan, program, index, seed, dest, **kwargs):  # compiled, linked and run
        seen[program.name] = kwargs["inputs"]
        return execution.Outcome(program.name, program.family, program.shape, True, "100 cycles", cycles=100), None

    monkeypatch.setattr(execution, "_build", build)
    sims = fake_sims(tmp_path / "sims", monkeypatch, "functional")
    result = qualify.qualify(repo, BUNDLE, count=2, seed=3, out=tmp_path / "out", tools=Tools(), sims=sims)
    # Sites run at once, so they reach the engine in any order; the checks keep the chosen order.
    assert result["passed"] and sorted(c["name"] for c in result["checks"]) == sorted(seen)
    assert all(c["detail"].endswith("(model operands): 100 cycles") for c in result["checks"])
    metrics = result["metrics"]
    assert metrics["model"] == "merlin_fixture/int8" and len(metrics["bundle_sha256"]) == 64
    assert (metrics["sites_total"], metrics["sites_eligible"], metrics["sites_chosen"]) == (3, 3, 2)
    assert metrics["cycles_by_program"] == dict.fromkeys(seen, 100)
    module, found = _sites()
    qualify.capture(BUNDLE, "forward", module, found, seed=3)
    model = {s.name: s.inputs for s in found}
    assert all(np.array_equal(a, b) for name, xs in seen.items() for a, b in zip(xs, model[name], strict=True))

    none = qualify.qualify(repo, BUNDLE, count=2, seed=3, max_macs=10, out=tmp_path / "out", tools=Tools(),
                           sims=sims)  # fmt: skip
    assert not none["passed"] and none["checks"][-1]["name"] == "sites" and len(none["skipped"]) == 3


def test_a_missing_bundle_is_a_grader_error(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("MERLIN_QUALIFY_BUNDLE", raising=False)
    assert cli.main(["qualify", str(make_compiler(tmp_path / "r")), "--verdict"]) == 2
    assert "MERLIN_QUALIFY_BUNDLE" in capsys.readouterr().err


def test_whole_phase_passes_one_module_with_the_captured_oracle(tmp_path, monkeypatch):
    from merlin.oot.grading.phase import qualify_phase
    from merlin.verification.numerical import load_program

    repo = make_compiler(tmp_path / "r")
    (phase,) = prepare(BUNDLE)
    data = load_program(BUNDLE, phase.name, io_only=True)

    class Tools:
        def command(self, *args, **kwargs):
            return ["engine"]

        def compile_env(self):
            return {}

    def build(repo, command, plan, program, index, seed, dest, **kwargs):
        assert program.text == phase.prepared_text
        assert len(qualify.sites(reference.parse(program.text), phase.name)) == 3
        for field, expected in [("inputs", data.arguments), ("goldens", data.goldens)]:
            for got, want in zip(kwargs[field], expected, strict=True):
                np.testing.assert_array_equal(got, want)
        return execution.Outcome(program.name, program.family, {}, True, cycles=1), None

    monkeypatch.setattr(execution, "_build", build)
    sims = fake_sims(tmp_path / "sims", monkeypatch, "cycle-accurate")
    result = qualify_phase(repo, BUNDLE, out=tmp_path / "out", tools=Tools(), sims=sims)
    assert result["metrics"]["engine"] == "fake-cycle-accurate" and result["metrics"]["engine_build"]["pinned"]
    assert result["passed"] and len(result["checks"]) == 1
    assert result["programs"][0]["prepared_sha256"] == phase.prepared_sha256
