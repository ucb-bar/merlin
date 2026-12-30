"""Exercise the authoring API with a non-matrix device and two host widths."""

import pytest

from merlin.contracts.hardware.configuration import DMA, BankedMemory
from merlin.contracts.isa.encoding import decode_payload, encode_payload
from merlin.contracts.isa.operands import Operand, assume, last
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    family,
    fields_only,
    limit,
    whole,
    word,
)
from merlin.contracts.numerics.integer import SerialDot, equation
from merlin.contracts.programming import Memory, Mover


def sampler(xlen):
    class Encoding:
        rocc = word(0x0B, xlen=xlen)
        SETTINGS = Command(11)

        class Modes:
            kind = bits("mode", 1, 0)
            gain = SourceRegisters.selected(kind, 0, rs1=(bits("channel", 2),), rs2=whole("factor"))
            reset = SourceRegisters.selected(kind, 1, rs1=(), rs2=None)

        class Inputs:
            voltage = SourceRegisters(rs1=whole("sample_level"))
            LEFT = Command(15, voltage)
            RIGHT = Command(4, voltage)

        class Window:
            RANGE = Command.pair(2, "first", "last")

    class Sampler(InstructionCatalog):
        encoding = Encoding

        @family(encoding.Modes, forms=encoding.SETTINGS)
        def settings(configure, modes):
            @configure(modes.gain, bank="channel")
            def gain(factor):
                "Set the gain on one channel."
                assume(factor <= 7)

            @configure(modes.reset)
            def reset():
                "Clear the input state."

        @family(encoding.Inputs)
        def inputs(command, inputs):
            @command.variants((inputs.LEFT, last.gain[0]), (inputs.RIGHT, last.gain[1]))
            def submit(sample: Operand):
                "Require a level within the configured range."
                assume(sample.level <= sample.setting.factor)

        window = fields_only(encoding.Window, hw_ctrl=True)

    return Sampler()


@pytest.mark.parametrize("width", [32, 64])
def test_declarative_sampler(width):
    catalog = sampler(width)
    config, left, right, window = catalog.build()
    assert [op["id"] for op in catalog.build()] == ["SETTINGS", "LEFT", "RIGHT", "RANGE"]
    assert [op["priority"] for op in catalog.build()] == [0, 1, 2, 3]
    assert config["match"] == (11 << 25) | 0x0B
    assert left["payloads"][0]["cases"] != right["payloads"][0]["cases"]
    assert window["hw_ctrl"] and "compiler_use" not in window and "hw_ctrl" not in left
    assert "cases" not in window["payloads"][0]
    assert catalog.step("LEFT").form == "submit"
    assert catalog.step("SETTINGS", "gain", factor=3).field("channel") == "channel"
    with pytest.raises(ValueError, match="select one"):
        catalog.step("SETTINGS")
    with pytest.raises(ValueError, match="no field"):
        catalog.step("SETTINGS", "reset", factor=3)
    maximum = (1 << width) - 1
    values = {"rs1": {"first": maximum}, "rs2": {"last": 0}}
    assert decode_payload(window, encode_payload(window, "range", values)) == ("range", values)
    with pytest.raises(ValueError, match="does not fit"):
        encode_payload(left, "submit", {"rs1": {"sample_level": maximum + 1}})
    # Every construction owns its registrations, even when reusing the encoding class.
    fresh = type(catalog)()
    catalog["LEFT"].payloads.clear()
    assert fresh.build()[1] == left


def test_reject_wrong_word_layout_and_missing_decoding_information():
    sample = SourceRegisters(rs1=limit(whole("sample"), "sample", minimum=2))
    field = sample.records(32)[0]["fields"][0]
    assert field["width"] == 32 and field["minimum"] == 2
    with pytest.raises(ValueError, match="32 or 64"):
        word(0x0B, xlen=16)
    with pytest.raises(ValueError, match="seven bits"):
        word(128)
    with pytest.raises(ValueError, match="no fixed register"):
        family(object, forms=Command(1, SourceRegisters()))

    class Encoding:
        rocc = word(0x2B, xlen=32)

        class Commands:
            RAW = Command(1, rs1=(bits("data", 32, 0),))

    class Catalog(InstructionCatalog):
        encoding = Encoding
        raw = fields_only(encoding.Commands)

    with pytest.raises(ValueError, match="missing command description"):
        Catalog()
    Encoding.Commands.RAW.description = "Set data."
    with pytest.raises(ValueError, match="instruction field"):
        Catalog().build()


def test_groups_reject_mismatched_layouts_and_controller_overrides():
    class Layout:
        ENABLE = Command(1, rs1=(bits("flag", 0),))
        COUNT = Command(2, rs1=whole("counter"))

    register = InstructionCatalog().family(word(0x2B), hw_ctrl=True)
    with pytest.raises(ValueError, match="opt out"):
        register(Layout.ENABLE, "Set enable.", hw_ctrl=False)

    with pytest.raises(ValueError, match="share a register layout"):
        @register.variants((Layout.ENABLE, last.config[0]), (Layout.COUNT, last.config[1]))
        def update():
            "Update the selected channel."


def test_subbyte_memory_and_serial_recurrence():
    banks = BankedMemory.from_lanes(768, 2, 16, 6, rtl="samples")
    memory = Memory.from_banks("buffer", banks, lanes=16, format="i6")
    assert memory.row_bytes == 12 and memory.tiles(2, 32) == 16
    with pytest.raises(ValueError, match="whole bytes"):
        BankedMemory.from_lanes(768, 2, 15, 6, rtl="samples")
    dma = DMA(max_bytes=8, address_bits=32, beat_bytes=4, aligned_to=2)
    mover = Mover.symmetric("bus", dma, minimum_bytes=memory.row_bytes)
    assert mover.load == mover.store and mover.load.max_row_bytes == 12
    assert mover.store.address_multiple == 2

    class SmallDot(SerialDot):
        @equation
        def mac(a: 4, b: 4, acc: 6) -> 6:
            return a * b + acc

    assert SmallDot(2).dot([7, 7], [7, 7], seed=1) == -29
    with pytest.raises(ValueError, match="2 lanes"):
        SmallDot(2).dot([7], [7])


@pytest.mark.parametrize("lanes,bits_count", [(8, 4), (32, 6)])
def test_rectangular_writes_follow_the_declared_geometry(lanes, bits_count):
    from merlin.contracts.isa.effect_expression import Expr
    from merlin.contracts.isa.row_effects import _row_layout

    layout = SourceRegisters(rs2=(bits("height", bits_count - 1, 0), bits("length", 23, 16)))
    source = dict(rows=["this", "height"], columns=["this", "length"])
    valid, height, size = _row_layout(layout, source, width=lanes, prefix_format="byte", zero_is_period=True)
    env = {"height": 0, "length": 0, "element_bytes": 4, "bytes.byte": 1}

    def evaluate(expr):
        return Expr(str(expr), set(env))(env)

    assert not evaluate(valid)
    assert evaluate(height) == 1 << bits_count
    for n in (1, lanes - 1, lanes, lanes + 1, 2 * lanes, 2 * lanes + 3):
        env.update(height=3, length=n)
        assert evaluate(valid) and evaluate(height) == 3
        tail = n % lanes or lanes
        assert evaluate(size) == n - tail + 4 * tail

    valid, height, size = _row_layout(layout, source, width=lanes, prefix_format=None, zero_is_period=False)
    env.update(height=0)
    assert not evaluate(valid)
    assert evaluate(height) == 0
    assert evaluate(size) == 4 * env["length"]


def test_whole_payload_setting_keeps_its_field_limits():
    class Ports:
        STEP = Command(9, rs1=limit(whole("pitch"), "pitch", step=8))

    catalog = InstructionCatalog()
    declare = catalog.family(word(0x0B, xlen=32))
    declare.setting(Ports.STEP, "Latch the byte pitch.")
    mode, = catalog.build()
    form, = mode["payloads"]
    assert form["cases"] == [{"op": "config", "when": [], "reads": [], "writes": []}]
    assert encode_payload(mode, "step", {"rs1": {"pitch": 16}}) == {"rs1": 16}
    with pytest.raises(ValueError):
        encode_payload(mode, "step", {"rs1": {"pitch": 7}})
