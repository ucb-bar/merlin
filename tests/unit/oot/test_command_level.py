"""Generated compilers with the shared command level: scaffolded, checked, and open to library passes."""

import json
import shutil
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.oot.grading import probe
from merlin.oot.repository import command_level, forms, hooks, layout, scaffold
from merlin.oot.repository.manifest import load
from merlin.runtime.host_phase import HostProfile
from tests.assertions import raises

GEMMINI = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "spec"
PASSES = [{"name": name, "after": "commands", "library": f"dense.{name}"}
          for name in ("reuse_operands", "reuse_array", "widen_loads", "overlap_loads")]
DROP_LOADS = """from dataclasses import replace

from merlin.compiler.schedule.commands.ir import Loop
from merlin.compiler.target.common.loops.scf_commands import map_schedules


def without_loads(body):
    return tuple(replace(s, body=without_loads(s.body)) if isinstance(s, Loop) else s
                 for s in body if isinstance(s, Loop) or s.instr != "weight_load")


def run(text):
    return map_schedules(text, lambda schedule: replace(schedule, body=without_loads(schedule.body)))
"""


@pytest.fixture
def repo(tmp_path):
    scaffold.create(tmp_path / "r", target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=GEMMINI,
                    input="merlin.placed")
    return tmp_path / "r"


def declare(repo, passes):
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps({"schema": hooks.PIPELINE_SCHEMA, "passes": passes}))


def test_execution_reports_first_command_mismatch_without_raw_operands(repo, tmp_path, monkeypatch):
    from merlin.contracts import load_design
    from merlin.oot.grading import dispatch_trace
    from merlin.verification.command_replay import CommandMismatch

    design = load_design(GEMMINI)
    source = tmp_path / "source.mlir"
    source.write_text(forms.placed_program("dispatch", 16, 32, 16, design=design))
    out = tmp_path / "compile"
    record = probe.compile(repo, source, out, design=GEMMINI)
    symbol = record["program_bindings"]["0"]
    receipt = json.loads((out / command_level.RECEIPT).read_text())
    commands = (out / receipt["commands"]).read_text()
    waits = [(0, None, None, None)] * 3
    monkeypatch.setattr(dispatch_trace, "capture", lambda *a, **kw: [(symbol, [10000, 20000, 30000], waits)])
    with pytest.raises(CommandMismatch) as error:
        dispatch_trace.check_matrix_commands(None, commands, design, None, GEMMINI, timeout=1)
    evidence = error.value.evidence
    assert evidence["observed"] == "wait" and evidence["scheduled"].startswith("CONFIG.")
    assert evidence["index"] == 1 and evidence["fields"] == []


def test_a_new_compiler_can_start_with_the_checked_library_passes(tmp_path):
    scaffold.create(tmp_path / "r", target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=GEMMINI,
                    input="merlin.placed", library_passes=True)
    assert not layout.check(tmp_path / "r").errors
    assert hooks.used_entries(tmp_path / "r") >= {row["library"] for row in PASSES}
    result, = probe.probe(tmp_path / "r", count=1, seed=3, families=("matmul",), design=GEMMINI).results
    assert result.passed, result.detail


def test_host_code_uses_the_extensions_the_design_lists_and_the_simulator_runs(repo):
    extensions = load_design(GEMMINI).software["host"]["extensions"]
    flag, = HostProfile.load(repo).object_flags
    assert flag == "-mattr=" + ",".join(f"+{name}" for name in extensions)
    simulator, = json.loads((GEMMINI.parent / "sims/functional.json").read_text())["options"]
    assert set(extensions) <= set(simulator["run"]["isa"].split("_"))


def test_a_generated_compiler_compiles_products_and_runs_library_passes_by_name(repo):
    assert not layout.check(repo).errors
    declare(repo, PASSES)
    assert hooks.used_entries(repo) >= {row["library"] for row in PASSES}
    report = probe.probe(repo, count=2, seed=3, families=("matmul",), design=GEMMINI)
    assert [result.passed for result in report.results] == [True, True], [r.detail for r in report.results]


def test_a_pass_that_breaks_a_schedule_is_left_out_and_named(repo):
    (repo / "dialect/transforms/passes").mkdir(exist_ok=True)
    (repo / "dialect/transforms/passes/mine.py").write_text(DROP_LOADS)
    declare(repo, [PASSES[0], {"name": "mine", "after": "commands", "module": "mine"}, PASSES[2]])
    result, = probe.probe(repo, count=1, seed=3, families=("matmul",), design=GEMMINI).results
    assert result.passed and '"mine"' in result.detail and "does not hold that much of a matrix" in result.detail

    driver = repo / "tools/compile.py"  # a driver that keeps the result anyway does not get it past Merlin
    driver.write_text(driver.read_text().replace("text = keep_checked(before, text, design, refused)", "pass"))
    result, = probe.probe(repo, count=1, seed=3, families=("matmul",), design=GEMMINI).results
    assert not result.passed and "pass mine:" in result.detail and "does not hold that much of a matrix" in result.detail


def test_a_copy_of_an_in_process_entry_is_judged_by_the_products_it_computes(repo, tmp_path):
    from merlin.library import catalog, entry_sources

    (module, sha256), = entry_sources(catalog()["dense.compact"])[0].items()
    origin = {"entry": "dense.compact", "module": module, "sha256": sha256,
              "checker": entry_sources(catalog()["dense.compact"])[1]["sha256"]}
    (repo / "dialect/transforms/passes").mkdir(exist_ok=True)
    (repo / "dialect/transforms/passes/mine.py").write_text("def run(text):\n    return text\n")
    declare(repo, [{"name": "mine", "after": "commands", "module": "mine", "derived_from": origin}])
    source, out = tmp_path / "source.mlir", tmp_path / "out"
    design = load_design(GEMMINI)
    source.write_text(forms.placed_program("dispatch", 17, 35, 21, design=design))
    record = probe.compile(repo, source, out, design=GEMMINI)
    row, = json.loads((out / hooks.PASS_PROVENANCE).read_text())["lib_passes"]
    assert row["verdict"]["status"] == "accepted" and row["verdict"]["checker"].endswith("check_schedules")

    declare(repo, [PASSES[0], {"name": "again", "after": "commands", "library": PASSES[0]["library"]}])
    again = probe.compile(repo, source, tmp_path / "again", design=GEMMINI)["unchanged"]["again"]
    assert all(reasons for reasons in again.values())  # says, by routine, why the second run did nothing

    before = (out / record["pass_ir"]["mine"]["before"]).read_text()
    broken = {}
    exec(DROP_LOADS, broken)
    with raises(ValueError, contains="does not hold that much of a matrix"):
        hooks.judge_products(before, broken["run"](before), design)
    assert hooks.judge_products(broken["run"](before), before, design)["status"] == "not_run"


@pytest.mark.parametrize("form,scale,relu", [("dispatch_scale", -0.5, False), ("dispatch_relu_scale", 0.5, True)])
def test_scaled_commands_check_the_placed_readout_and_emit_it(tmp_path, form, scale, relu):
    from dataclasses import replace

    from merlin.compiler.schedule.commands.ir import Const, Loop
    from merlin.compiler.target.common.loops.scf_commands import map_schedules
    from merlin.contracts.numerics.readout import scale_bits
    from merlin.compiler.lower.checks import check_schedules
    from merlin.verification.schedule import ScheduleError

    repo = tmp_path / "scaled"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=GEMMINI,
                    input="merlin.placed", accepts=("dispatch", form))
    declare(repo, [PASSES[2]])
    design = load_design(GEMMINI)
    source = tmp_path / "source.mlir"
    source.write_text(forms.placed_program(form, 17, 35, 21, design=design, scale=scale))
    out = tmp_path / "compile"
    record = probe.compile(repo, source, out, design=GEMMINI)
    receipt = json.loads((out / command_level.RECEIPT).read_text())
    symbol = record["program_bindings"]["0"]
    assert receipt["routines"][symbol]["readout"] == {"scale_bits": scale_bits(scale), "relu": relu}

    def change(statement):
        if type(statement) is Loop:
            return replace(statement, body=tuple(map(change, statement.body)))
        if statement.instr == "store_scaled":
            return replace(statement, args=tuple((name, Const(scale_bits(0.25)) if name == "scale_bits" else value)
                                                  for name, value in statement.args))
        return statement

    commands = (out / receipt["commands"]).read_text()
    changed = map_schedules(commands, lambda item: replace(item, body=tuple(map(change, item.body))))
    with pytest.raises(ScheduleError, match="the pass changed the scaled readout"):
        check_schedules(commands, changed, design)
    with pytest.raises(ScheduleError, match="the executed command plan changes the placed readout"):
        command_level.verify_products(source.read_text(), (out / record["host_graph"]).read_text(),
                                      record["program_bindings"], changed, design)


@pytest.mark.parametrize("offset,relu", [(0, False), (-128, False), (0, True), (-9, True)])
def test_a_sum_compiles_to_loads_that_add_and_one_saturating_store(repo, tmp_path, offset, relu):
    from dataclasses import replace

    from merlin.compiler.interface.elementwise import sum_witness
    from merlin.compiler.lower.checks import check_schedules
    from merlin.compiler.target.common.loops.scf_commands import map_schedules, read_schedules
    from merlin.verification.schedule import ScheduleError

    source = tmp_path / "source.mlir"
    design = load_design(GEMMINI)
    source.write_text(sum_witness(design, "byte_sum", (3, 5, 40), offset, relu=relu))
    out = tmp_path / "compile"
    record = probe.compile(repo, source, out, design=GEMMINI)
    receipt = json.loads((out / command_level.RECEIPT).read_text())
    routine, = receipt["routines"].values()
    # Nine rows of 64 bytes and one of 24, then a wait. The offset fills four tiles and two, and both operands are added.
    assert routine == {"commands": (4 + 3) + (2 + 3) if offset else 2 * 3}
    (_, device), = [(level, out / row["ir"]) for row in record["stages"] if (level := row["level"]) == "llvm"]
    assert ("mlir.global" in device.read_text()) == bool(offset)
    commands = (out / receipt["commands"]).read_text()
    schedule, = read_schedules(commands).values()
    assert schedule.sum_relu is relu
    changed = map_schedules(commands, lambda item: replace(item, sum_relu=not relu))
    with pytest.raises(ScheduleError, match="changed which products"):
        check_schedules(commands, changed, design)
    with pytest.raises(ScheduleError, match="host ABI disagree"):
        command_level.verify_products(source.read_text(), (out / record["host_graph"]).read_text(),
                                      record["program_bindings"], changed, design)


def test_a_sum_of_a_sum_keeps_the_layout_of_the_first(repo, tmp_path):
    """Binding the first sum in its operands' layout decides the layout of the second, which is known only then."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.elementwise import sum_witness

    design, nchw, nhwc = load_design(GEMMINI), "tensor<1x20x4x5xi8>", "tensor<1x4x5x20xi8>"
    region = ir.print_generic(list(ir.parse(sum_witness(design, "byte_sum", (1, 20, 4, 5), 0)).ops)[1])
    regions = [region.replace('sym_name = "region"', f'sym_name = "region{i}"').replace("%", f"%r{i}_") for i in (0, 1)]
    turn = f"linalg.transpose ins(%{{}} : {nhwc}) outs(%space : {nchw}) permutation = [0, 3, 1, 2]"
    source = tmp_path / "source.mlir"
    source.write_text(f"""module attributes {{merlin.units = {{{design.name} = "{design.sha256}"}}}} {{
      func.func @forward(%left: {nhwc}, %right: {nhwc}) -> {nchw} {{
        %space = tensor.empty() : {nchw}
        %turned_left = {turn.format("left")}
        %turned_right = {turn.format("right")}
        %first = func.call @region0(%turned_left, %turned_right) : ({nchw}, {nchw}) -> {nchw}
        %second = func.call @region1(%first, %turned_right) : ({nchw}, {nchw}) -> {nchw}
        return %second : {nchw}
      }}
      {regions[0]}
      {regions[1]}
    }}""")
    record = probe.compile(repo, source, tmp_path / "compile", design=GEMMINI)
    host = (tmp_path / "compile" / record["host_graph"]).read_text()
    calls = command_level.host_calls(host, set(record["program_bindings"].values()))
    assert list(calls.values()) == [[((1, 4, 5, 20), "i8")] * 3] * 2


def test_a_pool_compiles_to_stores_that_take_the_maximum(repo, tmp_path):
    from merlin.compiler.interface.elementwise import pool_witness
    from merlin.compiler.semantic.convolution import Window2D

    source, out = tmp_path / "source.mlir", tmp_path / "compile"
    source.write_text(pool_witness(load_design(GEMMINI), "byte_pool", Window2D((1, 8, 8, 20), (3, 3), (2, 2), padding=(1, 1, 1, 1))))
    record = probe.compile(repo, source, out, design=GEMMINI)
    routine, = json.loads((out / command_level.RECEIPT).read_text())["routines"].values()
    assert routine == {"commands": 2 * (1 + 8 * 2 + 1)}  # per tile of channels: the top border, each line's border and pixels, a store
    assert any(row["level"] == "llvm" for row in record["stages"])


@pytest.mark.skipif(shutil.which("codex") is None, reason="sandboxed compiles need the codex CLI")
def test_command_passes_run_in_the_sandbox_of_the_optimized_profile(repo):
    from merlin.agent.architect import LIBRARY_PACKAGES, merlin_source

    source = """from merlin.compiler.target.common.entries import apply


def run_with_context(text, context):
    return apply("dense.widen_loads", text, next(iter(context["designs"].values())))
"""
    (repo / "dialect/transforms/passes/mine.py").write_text(source)
    declare(repo, [*PASSES[:2], {"name": "mine", "after": "commands", "module": "mine"}, PASSES[-1]])
    hidden = tuple(path for path in merlin_source().iterdir() if path.name not in LIBRARY_PACKAGES)
    result, = probe.probe(repo, count=1, seed=3, families=("matmul",), design=GEMMINI,
                          sandbox=True, deny=(*hidden, GEMMINI)).results
    assert result.passed, result.detail


@pytest.mark.skipif(shutil.which("codex") is None, reason="sandboxed compiles need the codex CLI")
def test_the_planner_profile_compiles_products_without_any_library_pass(repo, monkeypatch):
    from merlin.agent.architect import LIBRARY_PACKAGES, library_hidden, merlin_source
    from merlin.common.paths import repo_root

    library = repo_root() / "lib/transformations"
    hidden = (*(path for path in merlin_source().iterdir() if path.name not in LIBRARY_PACKAGES),
              *library_hidden(library, {library / name for name in scaffold.PLANNER_SOURCES}), GEMMINI)
    monkeypatch.setenv("MERLIN_COMPILER_PROFILE", "planner")

    def compiled(**entry):
        declare(repo, [{"name": "mine", "after": "commands", **entry}] if entry else [])
        result, = probe.probe(repo, count=1, seed=3, families=("matmul",), design=GEMMINI,
                              sandbox=True, deny=hidden).results
        return result

    result = compiled()
    assert result.passed, result.detail
    assert "this run has no library passes" in compiled(library="dense.widen_loads").detail
    module = repo / "dialect/transforms/passes/mine.py"
    module.write_text("""from merlin.compiler.schedule.commands import primitives
from merlin.compiler.target.common.loops.scf_commands import map_schedules


def run(text):
    return map_schedules(text, lambda schedule: schedule)
""")
    result = compiled(module="mine")
    assert result.passed, result.detail
    module.write_text("from merlin.compiler.target.systolic.dense.passes import widen_loads as run\n\n\n"
                      "def run_with_context(text, context):\n    return text\n")
    assert "Permission denied" in compiled(module="mine").detail


@pytest.mark.parametrize("entry, reason", [
    ({"library": "dense.compact"}, "a pipeline can run"),
    ({"library": "dense.widen_loads", "after": "isa"}, "runs after commands"),
    ({"library": "dense.widen_loads", "module": "mine"}, "an entry is"),
])
def test_a_library_pass_must_exist_and_run_at_its_own_level(repo, entry, reason):
    declare(repo, [{"name": "p", "after": "commands", **entry}])
    problems = [text for _, text in hooks.load(repo, load(repo)).problems]
    assert any(reason in text for text in problems), problems


def test_designs_without_an_addressable_unit_are_refused_before_anything_is_written(tmp_path):
    with pytest.raises(ValueError, match="keeps its partial sums in the unit"):
        scaffold.create(tmp_path / "r", target="atlas", flavor="xdsl", levels=["commands", "isa"],
                        design=GEMMINI.parents[1] / "atlas" / "spec", input="merlin.placed")
    assert not (tmp_path / "r").exists()


def test_placed_compiler_delegates_the_host_graph_to_merlin(repo, tmp_path):
    assert not (repo / "tools/_host_abi.py").exists()
    source = tmp_path / "dispatch.mlir"
    source.write_text(forms.placed_program("dispatch", 9, 13, 7, design=load_design(GEMMINI)))
    out = tmp_path / "checked"
    record = probe.compile(repo, source, out, design=GEMMINI)
    assert record["program_bindings"] == {"0": "gemmini_device_0"}
    assert "device_symbols" not in record
    assert (out / record["host_graph"]).is_file()
    assert (out / "program-schedule-lowering.json").is_file()

    conversion = repo / "conversion/isa_to_llvm/__init__.py"
    conversion.write_text(conversion.read_text().replace("gemmini_device_", "undefined_"))
    with pytest.raises(RuntimeError, match="distinct defined device symbol"):
        probe.compile(repo, source, tmp_path / "invalid", design=GEMMINI)


def test_empty_placed_compiler_uses_standalone_symbol_hook(tmp_path):
    import runpy

    repo = tmp_path / "standalone"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"], design=GEMMINI,
                    input="merlin.placed", author_lowering=True, outlined_dispatches=True)
    hook = runpy.run_path(str(repo / "conversion/isa_to_llvm/__init__.py"))["device_symbols"]
    assert hook({"dispatches": []}) == {}
    assert hook({"dispatches": [{"index": 0}]}) == {"0": "device_0"}


def test_ablation_replays_final_stages_and_refuses_stale_evidence(repo, tmp_path):
    from merlin.oot.grading import run, versions
    from merlin.oot.grading.schedule_feedback import compare_schedules

    source = tmp_path / "source.mlir"
    source.write_text(forms.placed_program("dispatch", 30, 32, 13, design=load_design(GEMMINI)))
    reports = []
    for name, passes in (("without", []), ("with", [PASSES[2]])):
        declare(repo, passes)
        root = tmp_path / name
        build = root / "tail" / "compile"
        build.parent.mkdir(parents=True)
        probe.compile(repo, source, build, design=GEMMINI)
        result = run.Outcome("tail", "matmul", {}, True)
        reports.append(run.RunReport("test", 0, [{"name": "tail"}], [result], out=str(root)))
    grading = versions.Grading([versions.Version(n, n, repo) for n in ("without", "with")], reports)
    feedback = compare_schedules(grading, GEMMINI)
    routine, = feedback["programs"]["tail"]["routines"].values()
    assert routine["changed_tensors"]["lhs"] == {"direction": "load", "bytes": [960, 960], "transfers": [4, 2]}
    record = json.loads((build / command_level.RECEIPT).read_text())
    (build / record["commands"]).write_text("stale")
    assert "unavailable" in compare_schedules(grading, GEMMINI)["programs"]["tail"]
    result.passed = False
    assert "both versions must pass" == compare_schedules(grading, GEMMINI)["programs"]["tail"]["unavailable"]
