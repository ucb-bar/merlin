"""Cross-design regression on retained instruction streams. No design analysis callbacks."""

import gzip
import json
import os
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.tools.cca import api, oracle
from merlin.tools.cca.lifting import load_elf

DESIGNS = Path(__file__).resolve().parents[4] / "examples/designs"


@pytest.fixture
def shared(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("loaded a CCA provider during shared analysis")

    from merlin.tools.cca import compiler, word_image
    monkeypatch.setattr(compiler, "bind", forbidden)
    monkeypatch.setattr(word_image, "bind", forbidden)

    def analyze(name, facts, *, write_cursors_at_origin=False, **inputs):
        source, = inputs.values()
        directory = tmp_path / source.parent.name / source.stem
        lift = api.lift(target=DESIGNS / name / "spec", facts=facts, out=directory,
                        shared_only=True, html=False, write_cursors_at_origin=write_cursors_at_origin, **inputs)
        assert {"block_object", "word_image"}.isdisjoint(lift["target"]["spec"])
        observation = api.analyze(directory, directory)["candidate"]
        assert observation["path"]["complete"] and not observation["path"]["assumptions"]
        assert observation["schedule"]["coverage"]["unknown_operands"] == 0
        assert (directory / "cca.mlir").is_file()
        return lift, observation

    return analyze


def retained(key):
    if path := os.getenv(key):
        return Path(path)
    pytest.skip(f"set {key}")


def test_register_groups_without_provider(shared):
    root, facts = retained("MERLIN_CCA_REGISTER_CASES"), retained("MERLIN_ATLAS_FACTS")
    name = "dual_mxu_pipeline_vpu"
    source = root / "pinned-source" / (name + ".hex")
    pin = json.loads((root / "final/receipt.json").read_text())["cases"][name]
    assert sha256_file(source) == pin["words_sha256"]
    lift, original = shared("atlas", facts, words=source)
    changed, invalid = shared("atlas", facts, words=root / "final/odd-mreg.hex")
    assert len(lift["events"]) == len(changed["events"]) == pin["events"]
    assert original["register_dependencies"]["resolved_reads"]
    assert original["schedule"]["dataflow"]["candidate_handoffs"] == [
        {"producer": 89, "consumer": 108, "engines": ["systolic", "vpu"], "memory": "mreg"},
        {"producer": 90, "consumer": 108, "engines": ["tree", "vpu"], "memory": "mreg"},
    ]
    assert not invalid["schedule"]["dataflow"]["candidate_handoffs"]
    assert len(invalid["barriers"]) == len(original["barriers"]) + 1
    assert "illegal mreg register group" in str(changed["events"][108])


def test_residency_pair_without_provider(shared):
    root, facts = retained("MERLIN_CCA_RESIDENCY_PAIR"), retained("MERLIN_GEMMINI_MX_FACTS")
    reads = []
    for variant in ("reload", "resident"):
        elf = root / variant / "pair.elf"
        lift, observation = shared("mx_gemmini", facts, elf=elf, write_cursors_at_origin=True)
        with gzip.open(elf.parent / "commit.log.gz", "rt", errors="replace") as lines:
            trace = oracle.commands(lines, entry=load_elf(elf).symbols["main"])
        checked = oracle.compare(trace, lift)
        assert checked["exact_command_match"] and not checked["assumed_from_trace"]["decisions"]
        witness, = observation["block_scaled"]["witnesses"]
        assert witness["kind"] == {"reload": "requant_scale_reload", "resident": "resident_requantization"}[variant]
        reads.append(observation["effect_profile"]["host_footprints"]["read"]["unattributed_bytes"])
    assert reads == [10688, 10560]


def test_pre_emission_compiler_does_not_import_machine_conversion(tmp_path, monkeypatch):
    from merlin.contracts import load_design
    from merlin.oot.repository import forms, scaffold
    from merlin.oot import cli
    from argparse import Namespace

    facts = retained("MERLIN_GEMMINI_FACTS")
    spec = DESIGNS / "gemmini/spec"
    repo, source, output = tmp_path / "oot", tmp_path / "input.mlir", tmp_path / "output"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=spec, input="merlin.placed")
    source.write_text(forms.placed_program("dispatch", 9, 48, 64, design=load_design(spec)))
    (repo / "conversion/commands_to_isa/__init__.py").write_text('raise AssertionError("ISA conversion ran")')
    monkeypatch.setattr(api, "lift", lambda **kwargs: pytest.fail("attempted to lift candidate"))
    args = Namespace(repo=repo, input=source, out=output, through="cca", with_cca=False, artifacts=None, validate=False, design=spec,
                     facts=facts, bundle=None, context=None, sandbox=False, timeout=120,
                     cca_entry=None, cca_expert_catalog=None, cca_expert_id=None, no_probes=True)
    assert cli._compile(args) == 0
    record = json.loads((output / "compile.json").read_text())
    assert "artifact" not in record and [s["level"] for s in record["stages"]] == ["commands"]
    review = json.loads((output / "cca/opportunities.json").read_text())
    assert not review["probes_enabled"] and review["probes"] == []
    assert review["emission"] is None and review["expert"] is None
    assert review["cca_sha256"] == sha256_file(output / "cca/cca.mlir")
    assert review["commands_sha256"] == sha256_file(output / record["stages"][0]["ir"])
    assert '"cca.product"' in (output / "cca/cca.mlir").read_text()


def test_declared_pool_geometry_and_unknown_store_modes():
    from types import SimpleNamespace

    from merlin.tools.cca.lifting import load_target
    from merlin.verification.command_stream import Windows

    target = load_target(DESIGNS / "gemmini/spec", retained("MERLIN_GEMMINI_FACTS"))
    writes = target.memory_writes["STORE_CMD"]
    settings = dict(pool_size=2, pool_stride=2, upper_padding=0, left_padding=0, pool_out_rows=2,
                    pool_out_columns=3, pool_out_dim=5, out_rows=4, out_columns=6, host_stride_bytes=16, activation=0)
    operands = dict(source_read_full=0, source_is_accumulator=1, source_row=16, source_columns=8,
                    source_norm_command=0, host_address=256)

    def footprint(config=settings, **changes):
        values = {f"CONFIG_CMD.store.{key}": value for key, value in config.items()}
        return writes.evaluate(target.constants | values | operands | changes, target.machine.mask)

    # The store samples literal zeros at the border. Compare its host destinations
    # with the command interpreter, including a partial last window.
    for top, height in ((0, 4), (1, 4), (0, 3)):
        source = SimpleNamespace(first=16, columns=8)
        windows = Windows(source, SimpleNamespace(), 2, 2, height, 6, 2, 3, 5, 512, top, 0)
        assert any(None in samples for _, samples in windows) == (top == 1 or height == 3)
        assert [i for i, _ in windows] == [0, 1, 2, 5, 6, 7]
        expected = [[256 + 16 * i, 264 + 16 * i] for i, _ in windows]
        assert footprint(settings | dict(upper_padding=top, out_rows=height))["ranges"] == expected

    # An entirely padded first or last window cannot establish a footprint.
    for change in (dict(upper_padding=2), dict(pool_out_dim=2), dict(pool_stride=0), dict(out_rows=2),
                   dict(pool_out_rows=None), dict(pool_out_columns=0)):
        assert "unbounded" in footprint(settings | change)
    assert "unbounded" in footprint(source_row=511)
    assert "unbounded" in footprint(source_read_full=1)
    assert "unbounded" in footprint(source_norm_command=None)
    assert "unbounded" in footprint(settings | {"activation": 2})


def test_resume_checked_commands_without_repeating_scheduling(tmp_path):
    from merlin.contracts import load_design
    from merlin.oot.grading import probe
    from merlin.oot.repository import forms, scaffold

    spec = DESIGNS / "gemmini/spec"
    repo, source, out = tmp_path / "oot", tmp_path / "input.mlir", tmp_path / "out"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=spec, input="merlin.placed")
    source.write_text(forms.placed_program("dispatch", 9, 48, 64, design=load_design(spec)))
    stopped = probe.compile(repo, source, out, design=spec, through="commands")
    path = out / stopped["stages"][-1]["ir"]
    digest = sha256_file(path)
    (repo / "conversion/input_to_commands/__init__.py").write_text('raise AssertionError("scheduled twice")')
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        probe.compile(repo, source, out, design=spec, resume_commands="0" * 64)
    resumed = probe.compile(repo, source, out, design=spec, resume_commands=digest)
    assert sha256_file(path) == digest
    assert [s["level"] for s in resumed["stages"]] == ["commands", "isa", "llvm"]


@pytest.mark.parametrize("design,key", [
    ("gemmini", "MERLIN_GEMMINI_FACTS"), ("atlas", "MERLIN_ATLAS_FACTS"),
    ("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS"),
])
def test_portable_controller_has_the_same_bound_effects_without_plugins(tmp_path, design, key):
    from merlin.contracts.cli import main
    from merlin.contracts.isa.command_binding import (
        CommandBindingError,
        binding_document,
    )
    from merlin.tools.cca.lifting import load_target

    spec, facts = DESIGNS / design / "spec", retained(key)
    exported = tmp_path / "exported"
    assert main(["export", str(spec), "--out", str(exported)]) == 0
    assert binding_document(exported) == binding_document(spec)
    original = load_target(spec, facts, shared_only=True)
    with pytest.raises(CommandBindingError, match="matching design and top"):
        load_target(exported, facts)
    portable = load_target(exported, facts, reference=spec)
    assert "publication_sha256" not in portable.spec
    assert original.effect_identity == portable.effect_identity
    assert original.spec["sha256"] == portable.spec["sha256"]
    assert original.roles == portable.roles
    changed = binding_document(exported)
    changed["machine"]["object_base"] = 0x1234
    (exported / "command-binding.json").write_text(json.dumps(changed))
    with pytest.raises(CommandBindingError, match="reference command binding"):
        load_target(exported, facts, reference=spec)


def test_rtl_selector_width_must_match_isa():
    from merlin.contracts.isa.command_binding import CommandBindingError, binding_document, load_command_binding
    from merlin.tools.circt.facts import FactSet

    spec = DESIGNS / "gemmini/spec"
    facts = FactSet.read(retained("MERLIN_GEMMINI_FACTS") / "facts.json")
    command = binding_document(spec)["commands"]
    facts.get(command["catalog"]).value["field_width"] += 1
    with pytest.raises(CommandBindingError, match="RTL selector width"):
        load_command_binding(spec, facts)
