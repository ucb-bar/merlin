"""Reviewable authoring layout and executable examples for the bundled designs."""

import struct
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import pytest

from examples.designs.gemmini.spec import app, config, isa, nums
from merlin.contracts import load_design
from merlin.contracts.applications import Metric, Tensor
from merlin.contracts.hardware.configuration import Queue
from merlin.contracts.isa.encoding import decode, decode_payload, encode, encode_payload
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
    # All targets use the catalog layout. Two existing targets still serialize their own views.
    migrating = {"atlas", "mx_gemmini"}
    check_structure(path, declarations=path.parent.name not in migrating)


@pytest.mark.parametrize(
    ("file", "before", "after", "error"),
    [
        ("isa.py", "GemminiISA(InstructionCatalog)", "GemminiISA(object)", "InstructionCatalog"),
        ("isa.py", "from .isa_encoding", "from .config", "import GemminiEncoding"),
        ("isa.py", "ISA = gemmini.build()", "ISA = []", "export ISA"),
        ("isa.py", "@command(tiles.MVOUT)", "@command(tiles.MVOUT, funct=3)", "function codes"),
        ("isa.py", "ISA = gemmini.build()", "ISA = gemmini.build()\nISA.reverse()", "final catalog"),
        ("app.py", "def application()", "def other()", "application"),
        ("isa_encoding.py", "class GemminiEncoding", "class Other", "GemminiEncoding"),
        ("sw.py", "def target(cfg, isa)", "def target(isa, cfg)", "target"),
        ("sw.py", "def programming(isa)", "PROGRAMMING = {}\ndef programming(isa)", "typed declaration"),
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
    source.write_text("raise RuntimeError('do not import')\n" + source.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        check_structure(tmp_path)


def test_banks_ports_and_controller_match_the_authored_config():
    cfg = config.CONFIG
    assert rtl_declaration("gemmini", SPEC)[1] == config.CIRCT.record()
    assert (cfg.scratchpad.rows, cfg.scratchpad.bank_rows) == (16384, 4096)
    assert (cfg.accumulator.rows, cfg.accumulator.bank_rows) == (1024, 512)
    small = replace(cfg, mesh_dim=8)
    assert small.scratchpad.rows == 2 * cfg.scratchpad.rows
    assert config.configuration(small)["constants"]["ACCUMULATOR_ADDRESS_BITS"] == 11
    with pytest.raises(ValueError, match="whole rows"):
        replace(cfg, accumulator_bytes=cfg.accumulator_bytes + 1)
    with pytest.raises(ValueError, match="positive"):
        Queue(depth=0, reservations=1)
    load = Step(isa.gemmini["CONFIG"], "load")
    store = Step(isa.gemmini["CONFIG"], "store")
    assert load.field("host_stride_bytes", store) == "host_stride_bytes"
    with pytest.raises(ValueError, match="pixel_repeats"):
        load.field("pixel_repeats", store)


def test_signed_ports_and_each_reduction_boundary():
    arithmetic = nums.GemminiNumerics(16)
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
            assert nums.GemminiNumerics.narrow_readout(acc, bits, relu) == max(-128, min(127, rounded))


def test_equations_reject_missing_widths_and_implicit_branches():
    with pytest.raises(ValueError, match="signed widths"):

        @equation
        def bad_width(x) -> 8:
            return x

    with pytest.raises(ValueError, match="cannot branch"):

        @equation
        def branch(x: 8) -> 8:
            return x if x else x + x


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


@pytest.mark.parametrize("mode", isa.ISA, ids=lambda row: row["id"])
@pytest.mark.parametrize("upper", [False, True])
def test_all_word_and_payload_boundaries(mode, upper):
    def values(fields):
        return {
            f["name"]: f.get("maximum", (1 << f["width"]) - 1) if upper else f.get("minimum", 0)
            for f in fields
        }

    operands = values(mode["operands"])
    assert decode(isa.ISA, encode(isa.ISA, mode["id"], operands)) == (mode["id"], operands)
    for form in mode["payloads"]:
        inputs = {reg["register"]: values(reg["fields"]) for reg in form["registers"]}
        if selector := form["selector"]:
            inputs[selector["register"]][selector["field"]] = selector["value"]
        encoded = encode_payload(mode, form["name"], inputs)
        assert decode_payload(mode, encoded) == (form["name"], inputs)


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
    choose.fields("first", "First form.", registers)
    choose.fields("second", "Unreachable form.", registers)
    with pytest.raises(ValueError, match="distinct selector"):
        catalog.build()


def test_binding_field_must_exist_on_the_selected_operand():
    source = Fields(isa.GemminiEncoding.Tiles.MVOUT.registers, operand="source")
    with pytest.raises(ValueError, match="source_stride"):
        _ = source.stride
    with pytest.raises(TypeError, match="symbolic conditions"):
        bool(source.read_full)
