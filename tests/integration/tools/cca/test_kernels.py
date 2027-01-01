"""Commands lifted from real Gemmini and Atlas programs.

Runs only when the inputs are given: MERLIN_GEMMINI_FACTS (a `merlin circt extract` directory) with
MERLIN_GEMMINI_ELF (gemmini-rocc-tests matmul_ws-baremetal, whose 236 RoCC commands Spike with the
Gemmini extension executes before exit(0)), and MERLIN_ATLAS_FACTS with
MERLIN_ATLAS_WORDS and MERLIN_ATLAS_SOURCE (atlas-mlir test/examples/mxu0_k2, assembled with the
atlas-npu baremetal assembler). Expected values are the programs' own sources. MERLIN_GEMMINI_MX_FACTS
(the MxGemminiRocketConfig extraction) checks only the MX target, since no MX program exists here.
"""

import os
from pathlib import Path

import pytest

from merlin.tools.cca import api
from merlin.tools.cca.lifting import load_target

DESIGNS = Path(__file__).resolve().parents[4] / "examples" / "designs"


def _env(*names):
    values = [os.environ.get(n) for n in names]
    if not all(values):
        pytest.skip("set " + ", ".join(names))
    return [Path(v) for v in values]


def test_cca_binds_the_placed_schedule_and_generated_isa_to_the_object(tmp_path):
    import json

    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.contracts import load_design
    from merlin.infra.toolchains import ToolNotFound
    from merlin.oot.grading import probe
    from merlin.oot.repository import forms, hooks, scaffold
    from merlin.runtime.artifact import assemble_llvm, llvm_tool

    (facts,) = _env("MERLIN_GEMMINI_FACTS")
    try:
        for tool in ("mlir-opt", "mlir-translate", "clang"):
            llvm_tool(tool)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")
    spec = DESIGNS / "gemmini" / "spec"
    repo, build = tmp_path / "oot", tmp_path / "compile"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=spec, input="merlin.placed")
    pipeline = {"schema": hooks.PIPELINE_SCHEMA, "passes": [
        {"name": "group", "after": "commands", "library": "dense.widen_loads"},
    ]}
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps(pipeline))
    placed = tmp_path / "placed.mlir"
    placed.write_text(forms.placed_program("dispatch", 17, 64, 64, design=load_design(spec)))
    record = probe.compile(repo, placed, build, design=spec)
    stages = {row["level"]: build / row["ir"] for row in record["stages"]}
    symbol = record["program_bindings"]["0"]
    schedule = read_schedules(stages["commands"].read_text())[symbol]
    elf = assemble_llvm(stages["llvm"], build / "device.o", entry=None, parameter_count=None, timeout=120)
    kwargs = dict(elf=elf, target=spec, facts=facts, entry=symbol, html=False,
                  compile_dir=build, compile_input=placed,
                  buffers={f"a{i}": (arg.name, arg.nbytes, None) for i, arg in enumerate(schedule.args)})
    lift = api.lift(out=tmp_path / "lift", **kwargs)
    compiler = lift["compiler"]
    assert compiler["binary_sha256"] == lift["program"]["sha256"]
    assert len(compiler["events"]) == lift["status"]["commands"]
    assert compiler["contract"]["tensors"][0]["shape"] == [17, 64]
    assert compiler["passes"][0]["declared_library"] == "dense.widen_loads"
    assert compiler["passes"][0]["changed_selected_commands"]
    report = api.analyze(tmp_path / "lift", tmp_path / "analysis")
    reads = report["candidate"]["effect_profile"]["host_footprints"]["read"]
    assert reads["by_buffer"]["rhs"]["footprint_bytes"] == 64 * 64

    with pytest.raises(ValueError, match="requires a complete, unassumed binary lift"):
        api.lift(out=tmp_path / "prefix", max_events=1, **kwargs)

    # Change the first generated load configuration's host stride, leaving the object intact.
    isa = stages["isa"].read_text()
    changed = isa.replace("value = 64 : i64", "value = 80 : i64", 1)
    assert changed != isa
    stages["isa"].write_text(changed)
    with pytest.raises(ValueError, match="ISA stage differs from lifted command"):
        api.lift(out=tmp_path / "wrong-stride", **kwargs)


@pytest.mark.parametrize("design, env, missing", [
    ("gemmini", "MERLIN_GEMMINI_FACTS", []),
    ("atlas", "MERLIN_ATLAS_FACTS", []),
    ("mx_gemmini", "MERLIN_GEMMINI_MX_FACTS", ["MX_READ_SMEM"]),  # described, never decoded by the RTL
])
def test_every_decoded_command_joins_its_description_and_has_a_role(design, env, missing):
    (facts,) = _env(env)
    target = load_target(DESIGNS / design / "spec", facts)
    assert target.spec["described_not_decoded"] == missing
    assert target.spec["decoded_not_described"] == []
    if design != "atlas":  # Atlas scalar instructions run on the scalar machine and need no role
        assert {p.name for p in target.patterns} == set(target.roles)


def test_gemmini_matmul_ws_commands_match_the_test_source(tmp_path):
    facts, elf = _env("MERLIN_GEMMINI_FACTS", "MERLIN_GEMMINI_ELF")
    lifted = api.lift(target=DESIGNS / "gemmini" / "spec", facts=facts, out=tmp_path / "plain", elf=elf)
    names = [e["name"] for e in lifted["events"]]
    assert names[:3] == ["FLUSH_CMD", "CONFIG_CMD", "LOAD_CMD"]  # gemmini_flush, gemmini_config_ld, mvin A
    config = lifted["events"][1]  # CONFIG_LD with stride DIM * sizeof(elem_t), the spec's "load" payload
    assert config["form"] == "load" and config["fields"]["load.host_stride_bytes"] == 16
    loads = [e for e in lifted["events"] if e["name"] == "LOAD_CMD"][:4]
    assert [e["fields"]["destination_row"] for e in loads] == [0, 16, 32, 48]  # A_addr + n*DIM
    assert all((e["fields"]["destination_columns"], e["fields"]["destination_rows"]) == (16, 16) for e in loads)
    assert lifted["commands"]["LOAD_CMD"]["described_as"] == "MVIN"
    assert loads[1]["local"] == {"destination_row": {"memory": "scratchpad", "bank": 0, "row": 16}}
    # MVOUT of C[0]: 16 rows of 16 one-byte elements (accumulator read narrowed), CONFIG_ST stride 16
    store = next(e for e in lifted["events"] if e["name"] == "STORE_CMD")
    (lo, hi), = store["memory"]["ranges"]
    (region,) = store["memory"]["regions"]
    assert (lo, hi - lo, region["element_bytes"]) == (store["fields"]["host_address"], 256, 1)
    # the self-check reads C, which only the accelerator wrote: the lift stops there instead of calling exit
    status = lifted["status"]
    assert status["reason"].startswith("branch on an unknown value (bne") and status["assumptions"] == []
    assert any(r.startswith("accelerator wrote memory") for r in _unknown_roots(lifted))
    assert lifted["findings"] == []

    # assuming the compare in the check holds, the lift runs every command to exit(0)
    assumed = api.lift(target=DESIGNS / "gemmini" / "spec", facts=facts, out=tmp_path / "assumed", elf=elf,
                       assume_branches={status["pc"]: False})
    st = assumed["status"]
    assert (st["reason"], st["argument"]) == ("the program called exit", 0)
    assert len([e for e in assumed["events"] if e["name"] != "fence"]) == 236
    (assumption,) = st["assumptions"]
    # the assumption decided one compare per byte the MVOUTs wrote, and no other
    assert assumption["applied"] == st["memory_writes"]["bytes"] > 0


def test_atlas_mxu0_k2_commands_match_the_assembly(tmp_path):
    facts, words, source = _env("MERLIN_ATLAS_FACTS", "MERLIN_ATLAS_WORDS", "MERLIN_ATLAS_SOURCE")
    lifted = api.lift(target=DESIGNS / "atlas" / "spec", facts=facts, out=tmp_path, words=words, source=source)
    assert lifted["status"]["reason"] == "ecall"
    first_load = next(e for e in lifted["events"] if e["name"] == "DMA_LOAD_ANY")
    # DMA.LOAD x6=0, x1=0x90000<<12, x2=1024, channel 0
    assert {k: o["value"] for k, o in first_load["operands"].items()} == {
        "local_address_register": 0, "host_address_register": 0x90000000, "size_register": 1024}
    assert first_load["fields"] == {"channel": 0}
    assert first_load["memory"]["ranges"] == [[0, 1024]]  # VMEM lines 0-31, which scalar loads address
    names = [e["name"] for e in lifted["events"]]
    assert {"VMATPUSH_W_MXU0", "VMATMUL_MXU0", "VMATMUL_ACC_MXU0", "VMATPOP_BF16_MXU0", "DMA_STORE_ANY"} <= set(names)
    roles = {s["name"]: s["role"] for s in lifted["sites"]}
    assert (roles["DMA_LOAD_ANY"], roles["VMATMUL_MXU0"], roles["DMA_WAIT_ANY"]) == ("load", "compute", "sync")


def _unknown_roots(lifted: dict) -> set[str]:
    """Why the values behind a stopping branch are unknown."""
    return set(lifted["status"].get("unknown", []))


def test_every_atlas_program_runs_to_its_halt_or_to_data_the_emulator_cannot_know(tmp_path):
    """MERLIN_ATLAS_PROGRAMS: directories of `<name>.hex` files separated by ':' (assembled programs, and
    atlas-mlir kernels compiled with atlas-opt and atlas-emit); MERLIN_ATLAS_SOURCES: directories of
    `<name>.S` separated by ':' (atlas-npu baremetal/assembly and atlas-mlir test/examples)."""
    (facts,) = _env("MERLIN_ATLAS_FACTS")
    _env("MERLIN_ATLAS_PROGRAMS")
    programs = [Path(d) for d in os.environ["MERLIN_ATLAS_PROGRAMS"].split(":") if d]
    dirs = [Path(d) for d in os.environ.get("MERLIN_ATLAS_SOURCES", "").split(":") if d]
    hexes = sorted(h for d in programs for h in d.glob("*.hex"))
    assert hexes
    allowed = {"memory the program did not write", "control and status register", "history cut after 48 writes"}
    for words in hexes:
        source = next((d / f"{words.stem}.S" for d in dirs if (d / f"{words.stem}.S").exists()), None)
        lifted = api.lift(target=DESIGNS / "atlas" / "spec", facts=facts, out=tmp_path / words.parent.name / words.stem,
                          words=words, source=source)
        reason = lifted["status"]["reason"]
        roots = {r for r in _unknown_roots(lifted) if not r.startswith("accelerator wrote memory")}
        assert reason in ("ecall", "ebreak", "ran past the last instruction") or (reason.startswith("branch on an unknown value")
                                                and roots <= allowed), (words.stem, reason)
        assert all(s["role"] for s in lifted["sites"]), words.stem


def _gemmini_programs():
    programs = os.environ.get("MERLIN_GEMMINI_PROGRAMS")
    return sorted(Path(programs).glob("*-baremetal")) if programs else []


@pytest.mark.parametrize("elf", _gemmini_programs(), ids=lambda p: p.name)
def test_every_gemmini_baremetal_test_lifts_to_its_end_or_to_accelerator_results(elf, tmp_path):
    """MERLIN_GEMMINI_PROGRAMS: gemmini-rocc-tests build/bareMetalC. The runtime calls main(0, 0).
    MERLIN_CCA_BUDGET bounds the scalar instructions per program (default one billion)."""
    (facts,) = _env("MERLIN_GEMMINI_FACTS")
    # a value computed from data whose recorded history was cut (after 48 writes) has no traceable origin
    allowed = {"memory the program did not write", "accelerator response", "history cut after 48 writes"}
    budget = int(os.environ.get("MERLIN_CCA_BUDGET", 1_000_000_000))
    lifted = api.lift(target=DESIGNS / "gemmini" / "spec", facts=facts, out=tmp_path, elf=elf,
                      registers={"a0": 0, "a1": 0}, budget=budget, max_events=100)
    reason = lifted["status"]["reason"]
    ended = reason in ("returned from the entry", "the program called exit")
    roots = {r for r in _unknown_roots(lifted) if not r.startswith(("accelerator wrote memory", "accelerator may have written"))}
    assert ended or (reason.startswith("branch on an unknown value") and roots <= allowed), (reason, _unknown_roots(lifted))
    assert all(s["role"] for s in lifted["sites"])


def test_atlas_pinned_vpu_and_accumulator_effects(tmp_path):
    from merlin.tools.cca.analysis import compare
    from merlin.tools.cca.lifting import LiftError
    from merlin.tools.circt.facts import FactSet

    facts, words, source = _env("MERLIN_ATLAS_FACTS", "MERLIN_ATLAS_VPU_WORDS", "MERLIN_ATLAS_VPU_SOURCE")
    binding = DESIGNS / "atlas" / "spec"
    lifted = api.lift(target=binding, facts=facts, words=words, source=source, out=tmp_path / "real", html=False)
    readouts = {e["name"]: e for e in lifted["events"] if e["name"].startswith("VMATPOP_BF16_")}
    mxu0, mxu1 = (readouts[f"VMATPOP_BF16_MXU{i}"] for i in range(2))
    for idx, row in enumerate((mxu0, mxu1)):
        acc, = row["effects"]["local_reads"]
        assert (acc["memory"], acc["rows"], acc["columns"]) == (f"mxu{idx}_accumulator", [0, 32], 64)
        assert acc["storage_instance"] == f"AtlasCore/mxu{idx}/accBuf"
        assert acc["storage_facts"] == [f"storage.AccumulationBuffers.buffer{i}" for i in range(2)]
    vpu = next(e for e in lifted["events"] if e["name"] == "VSUB_BF16" and e["seq"] > mxu1["seq"])
    assert vpu["effects"]["local_reads"][0]["rows"] == mxu0["effects"]["local_writes"][0]["rows"]
    assert vpu["effects"]["local_reads"][1]["rows"] == mxu1["effects"]["local_writes"][0]["rows"]
    assert vpu["effects"]["local_reads"][0]["operand_fact"] == "operand.io_instr.18_13"
    products = [e["effects"] for e in lifted["events"] if e["name"] == "VMATMUL_ACC_MXU0"]
    assert products
    altered = FactSet.read(facts / "facts.json")
    if any(f.id == "register_array.AtlasCore.mxu0.wbuf.weightSlot0" for f in altered.facts):
        assert all("unmodeled_register_files" not in e and "scope" not in e for e in products)
        assert [r["rows"] for e in products for r in e["local_reads"]
                if r["memory"] == "mxu0_weights"] == [[0, 32], [32, 64]]
        for effect in products:
            write, = effect["local_writes"]
            assert write["memory"] == "mxu0_accumulator" and write in effect["local_reads"]
    else:
        assert all(e["scope"] == "operand_only" and e["unmodeled_register_files"] == ["mxu_weight_slot"]
                   for e in products)
    assert compare(lifted, lifted)["opportunities"] == []

    # The exact same unknown hardware field must fail admission before analysis uses storage footprints.
    altered.facts = [fact for fact in altered.facts if fact.id != "operand.io_instr.18_13"]
    with pytest.raises(LiftError, match="no compatible ISA/RTL layout"):
        load_target(binding, altered)

    contents = words.read_text().splitlines()
    # Change only the low bit of the first source register in the authentic final VPU instruction.
    contents[vpu["pc"]] = f"{int(contents[vpu['pc']], 16) ^ (1 << 13):08x}"
    odd = tmp_path / "odd.hex"
    odd.write_text("\n".join(contents) + "\n")
    refused = api.lift(target=binding, facts=facts, words=odd, out=tmp_path / "odd", html=False)
    event = next(e for e in refused["events"] if e["seq"] == vpu["seq"])
    assert event["effects"] == {"unknown": "lhs: unresolved or illegal mreg register group"}
    assert compare(refused, lifted)["opportunities"] == []


def test_declared_storage_rejects_rtl_with_a_different_bank_count():
    from merlin.contracts.isa.command_binding import CommandBindingError, load_command_binding
    from merlin.tools.circt.facts import FactSet

    (directory,) = _env("MERLIN_GEMMINI_FACTS")
    facts = FactSet.read(directory / "facts.json")
    spec = DESIGNS / "gemmini/spec"
    load_command_binding(spec, facts)
    bank = facts.get("storage.ScratchpadBank.mem").value
    bank["banks"] *= 2
    with pytest.raises(CommandBindingError, match="inconsistent row and bank geometry"):
        load_command_binding(spec, facts)
    # A consistent capacity for twice as many banks still disagrees with the spec.
    bank["total_bytes"] *= 2
    with pytest.raises(CommandBindingError, match="memory scratchpad.*banks"):
        load_command_binding(spec, facts)


def test_narrow_convolution_without_bias_survives_emission(tmp_path):
    import json

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.contracts import load_design
    from merlin.oot.grading import probe
    from merlin.oot.repository import scaffold
    from merlin.runtime.artifact import assemble_llvm
    from merlin.tools.cca import placed

    facts, = _env("MERLIN_GEMMINI_FACTS")
    spec = DESIGNS / "gemmini/spec"
    design = load_design(spec)
    source = Path(__file__).parents[3] / "fixtures/cca/gemmini/window.mlir"
    module = ir.parse(source.read_text())
    outlined.stamp(module, {design.name: design.sha256})
    repo, build, model = tmp_path / "repo", tmp_path / "build", tmp_path / "model.mlir"
    model.write_text(ir.print_custom(module))
    scaffold.create(repo, target=design.name, flavor="xdsl", levels=["commands", "isa"],
                    design=spec, input="merlin.placed")
    record = probe.compile(repo, model, build, design=spec)
    stages = {row["level"]: build / row["ir"] for row in record["stages"]}
    declared = tmp_path / "declared"
    dispatch, = placed.publish(declared, model, [design], commands=stages["commands"],
                               target=spec, facts=facts)["dispatches"]
    window, = json.loads((declared / "opportunities.json").read_bytes())["windows"]
    assert window["rolling_readout"]["status"] == "refused"
    assert window["checked_command_route"]["contract"]["seed"] == "zero"
    assert dispatch["contract"]["operation"] == "conv2d"
    assert dispatch["contract"]["tensors"][-1]["dtype"] == "i8"
    schedule = read_schedules(stages["commands"].read_text())[dispatch["routine"]]
    elf = assemble_llvm(stages["llvm"], build / "device.o", entry=None, parameter_count=None, timeout=120)
    recovered = api.lift(elf=elf, target=spec, facts=facts, entry=dispatch["routine"], html=False,
                         compile_dir=build, compile_input=model, out=tmp_path / "lift", shared_only=True,
                         buffers={f"a{i}": (arg.name, arg.nbytes, None) for i, arg in enumerate(schedule.args)})
    for key in ("contract", "selected", "tensor_roles"):
        assert dispatch[key] == recovered["compiler"][key]
