"""Reviewable authoring layout and executable examples for the bundled designs."""

import struct
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import pytest

from examples.designs.gemmini.spec import app, config, isa, nums
from merlin.contracts import load_design
from merlin.contracts.applications import Metric, Phase, Tensor
from merlin.contracts.hardware.configuration import Queue
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    word,
)
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.numerics.integer import equation
from merlin.contracts.programming import Step
from merlin.contracts.structure import ENTRY_POINTS, check_structure
from merlin.tools.circt.configuration import rtl_declaration

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
SPEC = DESIGNS / "gemmini/spec"


@pytest.mark.parametrize("path", sorted(DESIGNS.glob("*/spec")), ids=lambda p: p.parent.name)
def test_shared_authoring_contract(path):
    check_structure(path)


def test_a_spec_that_claude_code_was_given_to_read_still_loads(tmp_path):
    for name in ENTRY_POINTS:
        copyfile(SPEC / name, tmp_path / name)
    (tmp_path / ".claude/.cc-writes").mkdir(parents=True)
    check_structure(tmp_path)


@pytest.mark.parametrize("entry", ["tables", "controller.py"])
def test_spec_rejects_extra_evaluator_files(tmp_path, entry):
    for name in ENTRY_POINTS:
        copyfile(SPEC / name, tmp_path / name)
    extra = tmp_path / entry
    if extra.suffix:
        extra.touch()
    else:
        extra.mkdir()
    with pytest.raises(ValueError, match="unexpected spec entries"):
        check_structure(tmp_path)


@pytest.mark.parametrize(
    ("file", "before", "after", "error"),
    [
        ("isa.py", "GemminiISA(InstructionCatalog, encoding=GemminiEncoding)", "GemminiISA(object)", "InstructionCatalog"),
        ("isa.py", "def transfers(self, op: GemminiEncoding)", "def transfers(tiles)", "selected encoding"),
        ("isa.py", "encoding=GemminiEncoding", "encoding=object", "bind encoding"),
        ("isa.py", "from .isa_encoding", "from .config", "import GemminiEncoding"),
        ("isa.py", "UNRESOLVED = (", "ISA = []\nUNRESOLVED = (", "derives ISA"),
        ("isa.py", "UNRESOLVED = (", "UNRESOLVED = 'missing comma'\nOTHER = (", "tuple of nonempty strings"),
        ("isa.py", "@command.instruction()", "@command.instruction(funct=3)", "function codes"),
        ("isa.py", "UNRESOLVED = (", "ISA = CATALOG.build()\nISA.reverse()\nUNRESOLVED = (", "derives ISA"),
        ("app.py", "def application()", "def other()", "application"),
        ("isa_encoding.py", "class GemminiEncoding", "class Other", "GemminiEncoding"),
        ("sw.py", "name = TARGET", 'name = TARGET\n    engine = ""', "named engine"),
        ("sw.py", "self.cfg.mesh_dim", "self.isa.build()", "assembles catalogs"),
        ("sw.py", "def execution(self)", "def traffic(self)", "derives traffic"),
        ("sw.py", "def compute(self)", "def compute(isa, cfg)", "compute"),
        ("sw.py", "def interface(self)", "def interface(self, cfg: GemminiConfig)", "interface"),
        ("sw.py", "Architecture[GemminiConfig, GemminiISA]", "Architecture[GemminiConfig, OtherISA]", "GemminiSoftware"),
        ("sw.py", "class GemminiSoftware", "def traffic(): pass\nclass GemminiSoftware", "mix software"),
        ("sw.py", "class GemminiSoftware", "PROGRAMMING = {}\nclass GemminiSoftware", "typed declaration"),
        (
            "nums.py",
            "return signed_reduction(",
            "data = dict(schema='raw')\n    return signed_reduction(",
            "serialized",
        ),
        ("config.py", "CIRCT = RTL(", "CIRCT = dict(", "typed declaration"),
    ],
)
def test_lint_rejects_drift_without_importing(tmp_path, file, before, after, error):
    for name in ENTRY_POINTS:
        copyfile(SPEC / name, tmp_path / name)
    source = tmp_path / file
    assert before in source.read_text(), f"missing mutation site in {file}"
    source.write_text("raise RuntimeError('do not import')\n" + source.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        check_structure(tmp_path)


def test_banks_ports_and_controller_match_the_authored_config():
    cfg = config.CONFIG
    assert rtl_declaration("gemmini", SPEC)[1] == config.CIRCT.record()
    selector = isa.GemminiEncoding.rocc.selector
    assert config.CIRCT.controller.selector[1:] == (selector.offset, selector.width)
    assert (cfg.scratchpad.rows, cfg.scratchpad.bank_rows) == (16384, 4096)
    assert (cfg.accumulator.rows, cfg.accumulator.bank_rows) == (1024, 512)
    small = replace(cfg, mesh_dim=8)
    assert small.scratchpad.rows == 2 * cfg.scratchpad.rows
    assert config.configuration(small)["constants"]["ACCUMULATOR_ADDRESS_BITS"] == 11
    with pytest.raises(ValueError, match="whole rows"):
        replace(cfg, accumulator_bytes=cfg.accumulator_bytes + 1)
    with pytest.raises(ValueError, match="positive"):
        Queue(depth=0, reservations=1)
    catalog = isa.GemminiISA()
    load = Step(catalog["CONFIG"], "load")
    store = Step(catalog["CONFIG"], "store")
    assert load.field("host_stride_bytes", store) == "host_stride_bytes"
    with pytest.raises(ValueError, match="pixel_repeats"):
        load.field("pixel_repeats", store)


def test_signed_ports_and_each_reduction_boundary():
    arithmetic = nums.GemminiMath(16)
    assert arithmetic.dot([127] * 16, [-128] * 16) == 16 * 127 * -128
    assert arithmetic.mac(1, 1, 2**19 - 1) == -(2**19)
    assert arithmetic.accumulator_add(-(2**31), -1) == 2**31 - 1
    assert arithmetic.full_readout(-(2**31)) == -(2**31)
    with pytest.raises(ValueError, match="does not fit"):
        arithmetic.mac(128, 1, 0)
    for value in range(-257, 258):
        assert arithmetic.shifted_cell_output(value, 1, True, False) == round(value / 2)
        assert arithmetic.shifted_cell_output(value, 1, True, True) == value
    snapshot = arithmetic.mac.record()
    snapshot["result"][0] = 1
    assert arithmetic.mac(2, 3, 0) == 6


@pytest.mark.parametrize("scale", [0.5, 1.5, 0.125, 2**-24, 2**-127])
def test_readout_against_host_binary32(scale):
    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    bits = struct.unpack("I", struct.pack("f", scale))[0]
    for acc in [-(2**31), -257, -255, -5, -3, -1, 0, 1, 3, 5, 253, 255, 2**24 + 1, 2**31 - 1]:
        for relu in (True, False):
            value = max(0, acc) if relu else acc
            rounded = round(f32(f32(value) * scale))
            assert nums.GemminiMath.narrow_readout(acc, bits, relu) == max(-128, min(127, rounded))


def test_equations_reject_missing_widths_and_implicit_branches():
    with pytest.raises(ValueError, match="signed widths"):

        @equation
        def bad_width(x) -> 8:
            return x

    with pytest.raises(ValueError, match="cannot branch"):

        @equation
        def branch(x: 8) -> 8:
            return x if x else x + x


def test_phase_ports_follow_the_tensor_and_require_matching_shape_and_type():
    state = Tensor("state", "i8", (8,))
    score = Tensor("score", "i32", (1,))
    phase = Phase("update", inputs=(state,), outputs=(score, state))
    assert phase.observe(state) == ("update", 1)
    assert replace(phase, outputs=(state, score)).observe(state) == ("update", 0)
    assert phase.carries(phase, state, label="carry") == ("update", "update", "carry")
    for other in (replace(state, dtype="u8"), replace(state, shape=(9,))):
        with pytest.raises(ValueError, match="one input"):
            phase.carries(replace(phase, inputs=(other,)), state, label="carry")
    with pytest.raises(ValueError, match="one output"):
        replace(phase, outputs=(state, state)).observe(state)


def test_models_bind_phases_and_observable_outputs():
    design = load_design(SPEC)
    tiny = app.tiny_llama()
    application = next(w for w in design.application["workloads"] if w["id"] == tiny.id)
    assert application["repeats"] == {"decode": 32}
    with pytest.raises(ValueError, match="unknown phase"):
        replace(tiny, dependencies=(("prefill", "unknown", "cache"),)).record(app.DATASET)
    with pytest.raises(ValueError, match="missing output"):
        replace(tiny, quality={"outputs": [{"program": "decode", "output": 3}]}).record(app.DATASET)
    with pytest.raises(ValueError, match="comparison bound"):
        Metric("score", min=0, max=1).record()
    with pytest.raises(ValueError, match="dimensions"):
        Tensor("cache", "f32", (-1, 1))


def test_named_commands_require_one_reachable_encoding_each():
    class Encoding:
        rocc = word(0x0B)
        FIRST = Command(0, SourceRegisters())
        SECOND = Command(0, SourceRegisters())

    catalog = InstructionCatalog(encoding=Encoding)
    family = catalog.family(Encoding.rocc)
    family(Encoding.FIRST, "First command.")
    with pytest.raises(ValueError, match="unbound commands.*SECOND"):
        catalog.build()
    family(Encoding.SECOND, "Unreachable command.")
    with pytest.raises(ValueError, match="duplicate function code"):
        catalog.build()


def test_forms_cannot_shadow_each_other():
    class Encoding:
        rocc = word(0x0B)
        CHOOSE = Command(0)

    catalog = InstructionCatalog(encoding=Encoding)
    choose = catalog.family(Encoding.rocc)(Encoding.CHOOSE)
    registers = SourceRegisters.selected(bits("kind", 0), 1, rs1=(), rs2=None)
    choose.define("First form.", registers, name="first")
    choose.define("Unreachable form.", registers, name="second")
    with pytest.raises(ValueError, match="distinct selector"):
        catalog.build()


def test_binding_field_must_exist_on_the_selected_operand():
    source = Fields(isa.GemminiEncoding.MVOUT.registers, operand="source")
    with pytest.raises(ValueError, match="source_stride"):
        _ = source.stride
    with pytest.raises(TypeError, match="symbolic conditions"):
        bool(source.read_full)


def test_store_requires_consistent_isa_cases():
    from examples.designs.gemmini.spec import sw

    device = sw.GemminiSoftware(config.CONFIG, isa.GemminiISA())
    software = device.target()
    unit, = software.dot
    store, = unit.readout.instruction.payloads
    case = store.cases[0]
    source = case.result.reads[0]
    case.writes[0].reads[0] = replace(source, block_stride=source.block_stride + 1)
    with pytest.raises(ValueError, match="block stride"):
        device.interface().project(software)
    case.writes[0].reads[0] = source
    case.conditions.clear()
    with pytest.raises(ValueError, match="readout flag"):
        device.interface().project(software)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"repeets": {"predict": 2}}, "unknown workload fields"),
    ({"dependencies": [["predict", "absent", "state"]]}, "invalid phase dependency"),
    ({"repeats": {"predict": True}}, "repeat count"),
    ({"quality": {"outputs": [{"program": "predict", "output": 1}]}}, "missing output"),
])
def test_workload_contract_applies_to_serialized_records(changes, reason):
    design = load_design(SPEC)
    phase = Phase("predict", inputs=(), outputs=(Tensor("scores", "f32", (4,)),))
    case = dict(id="independent", phases=[phase.id], observed_phases=[phase.record()])
    design.application["workloads"] = [case]
    design.validate()
    case.update(changes)
    with pytest.raises(ValueError, match=reason):
        design.validate()


def test_custom_word_registers_and_selectors():
    from merlin.contracts.isa.rv32 import Commands, InstructionCatalog, RegisterBankEncoding, RV32I

    bank = RegisterBankEncoding("sample")
    dest = bank.write(11, 7).group(2, alignment=2)
    form = RV32I.custom(0x0B, dest, RV32I.rs1, function=(14, 12))
    catalog = InstructionCatalog()
    collect = catalog.family(Commands.by(form, "function", SAMPLE=5))
    collect("SAMPLE", "Write two samples.")
    mode, = catalog.build()
    word = encode([mode], "SAMPLE", {"sample": 4, "rs1": 3})
    assert word == (3 << 15) | (5 << 12) | (4 << 7) | 0x0B
    assert mode["register_operands"][0]["span"] == 2
    with pytest.raises(ValueError):
        encode([mode], "SAMPLE", {"sample": 3, "rs1": 3})
    with pytest.raises(ValueError, match="overlapping selector"):
        RV32I.custom(0x0B, function=(8, 6)).word({"function": 0})


def test_word_equations_require_typed_ports_and_symbolic_arithmetic():
    from merlin.contracts.numerics.arithmetic import scalar, unsigned, word_equation

    @word_equation
    def upper(value: unsigned(16)) -> unsigned(8):
        return value >> 8

    assert upper == scalar("upper", [("value", 16, False)], (8, False), "value >> 8")
    with pytest.raises(TypeError, match="word ports"):
        word_equation(lambda value: value)
    with pytest.raises(TypeError, match="symbolic conditions"):
        @word_equation
        def broken(value: unsigned(16)) -> unsigned(8):
            return value if value else 0


def test_row_programs_bind_operands_and_require_distinct_stages():
    from types import SimpleNamespace
    from merlin.contracts.programming import row_programs

    instructions = {"add": SimpleNamespace(name="SUM")}

    def twice(row, x):
        row.total = x + x
        row.offset = row.total + 1

    def overwrite(row, x):
        row.x = x + 1

    def unknown(row, x):
        row.total = x.missing()

    assert row_programs(instructions, (twice,))["twice"]["stages"] == [
        ["total", "SUM", "x", "x"], ["offset", "SUM", "total", 1]
    ]
    with pytest.raises(ValueError, match="duplicate row name"):
        row_programs(instructions, (overwrite,))
    with pytest.raises(AttributeError, match="unknown row"):
        row_programs(instructions, (unknown,))
    with pytest.raises(ValueError, match="distinct row program"):
        row_programs(instructions, (twice, twice))


def test_model_scoring_requires_bound_observations():
    from merlin.contracts.applications import model_quality_gaps, require_model_quality

    design = load_design(SPEC)
    workload = next(row for row in design.application["workloads"] if "revision" in row)
    require_model_quality(workload)
    for rule in workload["quality"]["admission"]:
        rule["report_only"] = True
    assert model_quality_gaps(workload) == ["quality bound"]
    with pytest.raises(ValueError, match="quality bound"):
        require_model_quality(workload)
    workload["quality"]["admission"][0]["min"] = float("nan")
    with pytest.raises(ValueError, match="finite quality"):
        design.validate()


@pytest.mark.parametrize("name", ["atlas", "mx_gemmini"])
def test_unpinned_model_is_only_a_probe(name):
    from merlin.contracts.applications import require_model_quality

    design = load_design(DESIGNS / name / "spec")
    for row in design.application["workloads"]:
        if "revision" in row:
            with pytest.raises(ValueError, match="evaluation roster"):
                require_model_quality(row)


def test_operand_storage_modes_cover_the_selector_table():
    from itertools import product

    from examples.designs.mx_gemmini.spec.nums import (
        Packing,
        direct_fp6,
        packed,
        table_bits,
    )
    from merlin.contracts.formulas import Symbols
    from merlin.contracts.isa.effect_expression import Expr

    q = Symbols()
    flag = Symbols(flags=True)
    # Encoding order is primary FP8, FP6, FP4. Alternate FP8 and the FP6
    # index path use packed groups. A direct FP6 occupies a byte.
    for kind, alt, lookup in product(range(3), range(2), range(2)):
        env = {"kind": kind, "alt": alt, "lookup": lookup}
        expected = (bool(alt), bool(lookup), True)[kind]
        assert Expr(str(packed(q.kind, flag.alt, flag.lookup)), set(env))(env) == expected
        assert Expr(str(table_bits(q.kind, flag.lookup)), set(env))(env) == (6 if kind == 1 and lookup else 8)
        assert Expr(str(direct_fp6(q.kind, flag.lookup)), set(env))(env) == (kind == 1 and not lookup)
        output = {"out_format": kind, "alt": alt}
        assert Expr(str(Packing.primary_fp8), set(output))(output) == (kind == 0 and not alt)


def test_mixed_word_selectors_reject_ambiguity_at_declaration():
    from merlin.contracts.isa.rv32 import RV32I

    word = RV32I.custom(0x0B, selectors=(RV32I.funct3, RV32I.funct7))
    group = word.table(READ={"funct3": 1}, WRITE={"funct3": 2, "funct7": 6})
    assert group.form.word(group.selectors["WRITE"])[1] == 0x0B | (2 << 12) | (6 << 25)
    with pytest.raises(ValueError, match="overlapping"):
        word.table(FIRST={"funct3": 1}, SECOND={"funct3": 1, "funct7": 3})
    with pytest.raises(ValueError, match="fit"):
        word.table(OUTSIDE={"funct3": 8})
    with pytest.raises(ValueError, match="unknown selector"):
        word.table(WRONG={"absent": 2})


def test_type_lint_rejects_unchecked_helpers(tmp_path):
    from merlin.contracts.lint import check_python

    pytest.importorskip("mypy")
    pytest.importorskip("ruff")
    (tmp_path / "app.py").write_text(
        "from typing import Any\n\n"
        "def capture(value: Any) -> Any:\n    return value\n"
    )
    with pytest.raises(ValueError, match="explicit-any"):
        check_python(tmp_path)


@pytest.mark.parametrize("items", ["one", ("",), (1,), ("  ",), None])
def test_exporter_rejects_invalid_unresolved_declarations(items):
    from merlin.contracts.views import requirements

    with pytest.raises(ValueError, match="unresolved requirements"):
        requirements(items)
