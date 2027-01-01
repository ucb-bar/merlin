"""Check language rules against renamed packages, symbolic programs and physical holes."""

import json
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.placement import RowLayout
from merlin.contracts.hardware.profile import Profile
from merlin.contracts.isa.controller import ImmediateScan
from merlin.contracts.isa.effects import action, hardware_loop, requires
from merlin.contracts.isa.equations import Bytes, LoopInputs, Rows
from merlin.contracts.isa.operands import InstructionCase, Operand, trace
from merlin.contracts.isa.rocc import (
    Command,
    Form,
    Instruction,
    SourceRegisters,
    family,
    packed,
    word,
)
from merlin.contracts.isa.rocc import InstructionCatalog as CommandCatalog
from merlin.contracts.isa.rocc_binding import RoCCBinding
from merlin.contracts.isa.row_port import RowBuffer, ScalarPort
from merlin.contracts.isa.rv32 import InstructionCatalog, RV32Arithmetic
from merlin.contracts.isa.traversal import Launch, ProductStages
from merlin.contracts.lint import check_python
from merlin.contracts.numerics.arithmetic import (
    evaluate_scalar,
    unsigned,
    word_equation,
)
from merlin.contracts.numerics.declarations import BinaryFloat, ScalarArithmetic
from merlin.contracts.numerics.integer import equation
from merlin.contracts.programming import Memory
from merlin.contracts.structure import ENTRY_POINTS, check_structure

ROOT = Path(__file__).parents[3]


@pytest.fixture
def renamed(tmp_path):
    source = ROOT / "examples/designs/gemmini/spec"
    root = tmp_path / "spec"
    root.mkdir()
    for name in ENTRY_POINTS:
        (root / name).write_text((source / name).read_text().replace("Gemmini", "Example"))
    return root


def test_renamed_views(renamed):
    assert check_structure(renamed) == "Example"


@pytest.mark.parametrize(("file", "old", "new", "diagnostic"), [
    ("sw.py", "Architecture[ExampleConfig,", "Architecture[int,", "expected ExampleSoftware"),
    ("config.py", "-> Configuration:", "-> Numerics:", "must return Configuration"),
    ("app.py", "-> Application:", "-> dict:", "must return Application"),
    ("nums.py", "target: str | None", "target", "explicit type"),
])
def test_wrong_view_signature(renamed, file, old, new, diagnostic):
    path = renamed / file
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=diagnostic):
        check_structure(renamed)


def test_view_ownership_without_execution(renamed):
    with (renamed / "nums.py").open("a") as f:
        f.write("\nfrom merlin.contracts.applications import workloads as cases\nraise RuntimeError()\ncases()\n")
    with pytest.raises(ValueError, match="declare workloads in app.py"):
        check_structure(renamed)


@pytest.mark.parametrize(("declaration", "expression"), [
    ("LoopInputs", "alias.panels({})"), ("Stage", "alias()"), ("RowBuffer", "alias()"),
    ("Matmul", "alias()"), ("PanelRead", "alias()"), ("ScalePlane", "alias()"),
    ("HostInterface", "alias()"), ("TileLoad", "alias()"), ("TableLoad", "alias()"),
])
def test_controller_declarations_belong_in_software(renamed, declaration, expression):
    with (renamed / "nums.py").open("a") as f:
        f.write(f"\nfrom merlin.contracts.controllers import {declaration} as alias\n{expression}\n")
    with pytest.raises(ValueError, match=f"declare {declaration} in sw.py"):
        check_structure(renamed)


@pytest.mark.skipif(not all(find_spec(k) for k in ("ruff", "mypy")), reason="install merlin[spec]")
def test_python_lint_finds_typo_without_importing(renamed):
    check_python(renamed)
    with (renamed / "sw.py").open("a") as f:
        f.write("\ndef broken(cfg: ExampleConfig) -> int:\n    return cfg.mesh_dmi\n\nraise RuntimeError()\n")
    with pytest.raises(ValueError, match="mesh_dmi"):
        check_python(renamed)


def test_annotated_ports_and_invalid_metadata():
    half = Annotated[int, 4]

    @equation
    def add(a: half, b: half) -> half:
        return a + b

    assert add(7, 1) == -8

    @word_equation
    def low(a: Annotated[int, unsigned(6)]) -> Annotated[int, unsigned(3)]:
        return a & 7

    assert evaluate_scalar(low, 37) == 5
    with pytest.raises(TypeError, match="signed ports"):
        @equation
        def wrong(a: Annotated[str, 3]) -> half:
            return a

    def wrong_setting(src: Annotated[Operand, 7]):
        pass

    with pytest.raises(ValueError, match="command setting"):
        trace(wrong_setting)


def test_command_names_and_integer_subset():
    def encoding(lanes):
        class Encoding:
            rocc = word(0x0B)
            SET = Command(0, rs1=packed(lanes=lanes), rtl="LATCH")

            class Loop:
                SHIFT = Command(1, SourceRegisters(), description="Shift.")

        return Encoding

    class Catalog(CommandCatalog, encoding=encoding):
        configuration = 3

        @family
        def commands(self, op):
            self.command.fields(op.Loop)
            self.command(op.SET, "Set the lane count.")

    for lanes, isa in ((3, Catalog()), (5, Catalog(5))):
        assert isa.configuration == lanes
        assert str(isa.encoding.SET.state.mode) == "LATCH.mode"
        assert isa.encoding.SET.registers["lanes"].width == lanes
        assert [op.name for op in isa.instructions] == ["SET", "SHIFT"]
    with pytest.raises(ValueError, match="one uppercase mnemonic"):
        class Repeated:
            COPY = Command(2)
            MOVE = COPY
    catalog = InstructionCatalog()
    catalog.integer_arithmetic(RV32Arithmetic)
    rows = catalog.build()
    assert len(rows) == 19
    assert all(row["width"] == 32 for row in rows)


def test_controller_bindings():
    v = Symbols()
    args = dict(source="example", slots=2, values={"width": v.setup.count}, shape=[v.width],
                product_order=["multiply"], unrolls_to={"multiply": v.width}, unrolls_when=v.width > 0,
                overwrites={})
    assert hardware_loop(**args)["slots"] == 2
    for change in (dict(slots=True), dict(shape=[v.height]), dict(product_order=["add"])):
        with pytest.raises(ValueError):
            hardware_loop(**(args | change))
    stage = action("publish", "row", src="base", when=requires("copy", enabled=1))
    assert stage["requires"] == {"copy.enabled": [1]}
    with pytest.raises(ValueError, match="duplicate"):
        action("publish", "row", row="index")


def test_profile_provenance():
    source = {"revision": "a"*40, "sha256": {"core.sv": "b"*64}}
    pin = sha256((json.dumps(source, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    rule = Profile(schema="example.v1", transport="bus", qualification="structural",
                   revisions={"revision": "RTL"}, sources=("core.sv",), source_pins={"selected": pin})
    profile = dict(name="selected", schema="example.v1", transport="bus", qualification="structural",
                   geometry={}, resources={}, source=source)
    assert rule.select(profile).name == "selected"
    with pytest.raises(ValueError, match="pinned build"):
        rule.select({**profile, "name": "other"})
    with pytest.raises(ValueError, match="pinned source"):
        rule.select({**profile, "source": {"revision": "a"*40}})


def test_equal_capacity_different_contiguous_placements():
    memory = Memory("local", 128, 16, 16, "byte", banks=2, bank_mapping="contiguous_rows")
    # Both live sets leave four rows free. Only one permits a four-row transfer.
    layout = memory.layout()
    assert list(layout.starts(4, live=[range(0, 4)])) == [4]
    assert not list(layout.starts(4, live=[range(2, 6)]))
    assert list(layout.starts(4, live=[range(0, 2), range(6, 8)])) == [2]
    assert not list(memory.layout(single_bank=True).starts(4, live=[range(0, 2), range(6, 8)]))
    assert list(layout.starts(2, alignment=2, guard=1)) == [2, 4]
    with pytest.raises(ValueError, match="partition"):
        Memory("opaque", 128, 16, 16, "byte", banks=2).layout(single_bank=True)
    with pytest.raises(ValueError, match="contiguous"):
        list(RowLayout(4).starts(1, live=[range(2, 5)]))


def test_free_uses_remaining_hole_after_random_misses():
    from merlin.verification.command_cases import Generator
    from merlin.verification.command_stream import Abstained

    case = SimpleNamespace(
        isa=SimpleNamespace(stores={"local": dict(registers=None, rows=8)}),
        used={"local": [range(4)]}, random=SimpleNamespace(randint=lambda low, high: low),
    )
    assert Generator.free(case, "local", 4, 0) == 4
    with pytest.raises(Abstained, match="no contiguous span"):
        Generator.free(case, "local", 1, 0)


def test_scalar_binding_checks_encoded_fields_and_live_rows():
    fmt = BinaryFloat("e3m4", 3, 4, 3)
    arithmetic = ScalarArithmetic(fmt, "rne", ("plus",))
    with pytest.raises(ValueError, match="duplicate"):
        ScalarArithmetic(fmt, "rne", ("plus", "plus"))
    with pytest.raises(ValueError, match="named operations"):
        ScalarArithmetic(fmt, "rne", ())

    registers = SourceRegisters(packed(src=4, dst=4, length=4), packed(func=1, const=8))
    form = Form("scalar", "Apply a scalar.", registers, cases=(InstructionCase([]),))
    command = Instruction("apply", word(0x0b), 0, [form])
    memory = dict(bytes=64, banks=2, address_unit={"bytes": 4})
    record = {"isa": {"instructions": [command.record(0)]}, "sw": {"memories": {"local": memory}}, "nums": {}}
    scan = ImmediateScan("func", "const", "length", ("src", "dst"), {}, {})
    fields = dict(instruction=command, scan=scan,
                  opcodes={"plus": 1}, live_buffers=2, format=fmt.name,
                  arithmetic=arithmetic, buffer=RowBuffer("window", "local", Rows(16), Bytes(4)))

    def bind(**changes):
        ScalarPort(**(fields | changes)).mapping("offset", semantics="add", tile_rows=2).bind(record)

    with pytest.raises(ValueError, match="selector"):
        bind(opcodes={"plus": 2})
    with pytest.raises(ValueError, match="widths"):
        bind(scan=replace(scan, immediate="func"))
    with pytest.raises(ValueError, match="no such field"):
        bind(scan=replace(scan, addresses=("absent", "dst")))
    encoding = record["isa"]["instructions"][0]["payloads"][0]["registers"][0]["fields"][0]
    with pytest.raises(ValueError, match="layout disagree"):
        encoding["width"] += 1
        bind()
    encoding["width"] -= 1
    assert record["nums"] == {}
    bind()
    assert record["sw"]["elementwise_mappings"]["offset"]["max_rows"] == 8
    assert record["nums"]["elementwise"]["add"]["operations"] == ["plus"]


def test_loop_transfer_binding_preserves_explicit_setup_effects():
    word = SimpleNamespace(selector=SimpleNamespace(offset=25, width=7))
    bus = RoCCBinding(word, "bus", "i", 0, (), ())
    bus.command("configure", requires="enabled")
    controller = {"launch": {"kind": "launch", "configured_by": ["configure", "dimensions"], "slots": 1, "resets": {}}}
    stages = ProductStages("INIT", "COMPUTE", "AGAIN")
    height = Symbols().height
    loop = Launch(
        source="test", inputs=LoopInputs(shape={"n": height}), when=height > 0, overwrites={},
        counts={"INIT": height, "COMPUTE": 1, "AGAIN": height - 1}, reads={"in": 1}, writes={"out": 2},
    )
    with pytest.raises(ValueError, match="one expansion"):
        bus.products(controller, stages)
    result = bus.products(controller, stages, launch=loop)
    assert result["hardware_loops"]["launch"]["unrolls_to"]["INIT"] == "height"
    assert result["memory_reads"]["launch"] == {"in": 1}
    assert result["command_effects"] == {"configure": {"requires": "enabled"}, "dimensions": {}}
    assert result["memory_writes"]["launch"] == {"out": 2}
    assert "dimensions" not in bus.record()["command_effects"]


@pytest.mark.parametrize(("snippet", "owner"), [
    ("from merlin.contracts import architecture as hw\nx = hw.Transfers(())", "Transfers in sw.py"),
    ("import merlin.contracts.dataflow as ports\nports.Engine('unit', ('operation',))", "Engine in sw.py"),
    ("import merlin.contracts.isa.fields\nmerlin.contracts.isa.fields.bits('op', 4, 0)", "bits in isa_encoding.py"),
    ("from merlin import contracts as d\ndef helper() -> None:\n    d.isa.pipeline.Route()", "Route in isa.py"),
    ("from merlin.contracts import controllers\nmake = controllers.Matmul\nmake()", "Matmul in sw.py"),
    ("from merlin.contracts import hardware as hw\nclass Extra(hw.tiles.TileControl): pass", "TileControl in sys.py"),
    ("from merlin.contracts import numerics as n\n@n.arithmetic.word_equation\ndef f() -> int: return 0",
     "word_equation in nums.py"),
    ("from merlin.contracts import indexed as i\nmake = i.Tensor\nmake()", "Tensor in nums.py"),
    ("from merlin.contracts import hardware as hw\nhw.configuration.Queue()", "Queue in config.py"),
    ("from merlin.contracts import model\nmodel.assemble()", "Merlin assembles"),
    ("from merlin.contracts.architecture import *", "import declarations by name"),
])
def test_constructor_ownership_follows_imports(renamed, snippet, owner):
    path = renamed / "app.py"
    content = path.read_text().replace("def application()", snippet + "\n\ndef application()")
    path.write_text("raise RuntimeError('never import')\n" + content)
    with pytest.raises(ValueError, match=owner):
        check_structure(renamed)


def test_constructors_are_qualified_and_scoped(renamed):
    path = renamed / "app.py"
    content = """from merlin.contracts import applications as a
from merlin.contracts import architecture as hw
from merlin.contracts import formulas as f

def use_local(hw: object) -> None:
    hw.Storage()
    a.Tensor("data", "bf16", (1,))
    f.bits(f.Formula.constant(8), 0, 4)

"""
    path.write_text(path.read_text().replace("def application()", content + "def application()"))
    assert check_structure(renamed) == "Example"
