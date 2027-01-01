"""Exercise the authoring API with a non-matrix device and two host widths."""

from itertools import product

import pytest

from merlin.contracts.hardware.configuration import DMA, BankedMemory
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.encoding import Padding, decode_payload, encode_payload
from merlin.contracts.isa.fields import BitLayout
from merlin.contracts.isa.operands import Operand, Payload, assume, form, last
from merlin.contracts.isa.rocc import (
    Command,
    InstructionCatalog,
    SourceRegisters,
    bits,
    family,
    registers,
    whole,
    word,
)
from merlin.contracts.numerics.integer import Int, SerialDot, equation
from merlin.contracts.programming import Memory, Mover


def test_only_one_selector_reads_a_second_row():
    from merlin.contracts.isa.operands import Payload, Tile

    class Layout:
        COMBINE = Command(5, rs1=(bits("kind", 1, 0), bits("index", 7, 2)))

    isa = InstructionCatalog()

    @isa.family(word(0x0B)).instruction(Layout)
    def COMBINE(cmd: Payload):
        "Only mode two reads the input buffer."
        assume(cmd.kind == 2)
        assert cmd.index.encoding == bits("index", 7, 2)
        Tile("output")[:] = Tile("input", cmd.index)

    with pytest.raises(ValueError, match="source field missing"):
        @isa.family(word(0x0B)).instruction(Layout)
        def COMBINE(cmd: Payload):
            "Reject an absent source even before its result is used."
            _ = cmd.missing


def test_preloaded_tiles_can_fill_register_gaps():
    class Slot(BitLayout):
        slot = bits(3, 0)

    class Rectangle(Slot):
        height = bits(15, 12, maximum=7)

    class Invalid(Slot):
        active = bits(3)

    with pytest.raises(ValueError, match="overlapping"):
        Invalid.fields()
    rectangle = Rectangle.fields()
    assert rectangle[-1] == bits("height", 15, 12, maximum=7)
    with pytest.raises(ValueError, match="unnamed"):
        Rectangle.height.record()
    preload = registers(preload=Rectangle, destination=Rectangle)
    extended = preload.extend(rs2=(bits("plane", 7, 4),))
    assert [f.name for f in extended.rs2] == ["destination_slot", "plane", "destination_height"]
    assert len(preload.rs2) == 2
    move = registers(pointer=whole, source=Rectangle)
    assert move.rs1 == whole("pointer") and move["source_slot"].width == 4
    assert registers(pad=(bits("i", 3, 0),)).rs1 == (bits("pad_i", 3, 0),)
    with pytest.raises(ValueError, match="overlapping"):
        move.extend(rs2=(bits("stride", 12, 4),))
    with pytest.raises(ValueError, match="one or two"):
        registers(a=Slot, b=Slot, c=Slot)

    class Tagged(Rectangle):
        plane = bits(7, 4)

    # A subclass fills a gap. The register still lists its fields from bit zero upward.
    assert [f.name for f in registers(a=Tagged).rs1] == ["a_slot", "a_plane", "a_height"]


def test_absent_comparison_follows_the_selected_mesh_fields():
    for width in (3, 7):
        class Slot(BitLayout):
            slot = bits(width - 1, 0)
            bank = bits(9)
            height = bits(15, 12)
            absent = 0x3FF
            compare = slot, bank

        local = word(0x2B, local=Slot).local.bind({})
        assert (local["row"], local["select"]) == ("_slot", "_bank")
        assert local["garbage"] == {"_slot": (1 << width) - 1, "_bank": 1}
        for change in ({"compare": (Slot.slot, Slot.height, Slot.bank)}, {"compare": (Slot.slot, bits(8))},
                       {"compare": (Slot.slot, Slot.slot)}, {"compare": (Slot.slot,)}, {"absent": None}):
            with pytest.raises(ValueError, match="absent address|memory select"):
                word(0x2B, local=type("Changed", (Slot,), change))


def test_mesh_sentinel_follows_the_extended_layout_only():
    class Slot(BitLayout):
        slot = bits(3, 0)

    class Mesh(Slot):
        absent = 0xFF

    preload = registers(preload=Mesh, destination=Mesh)
    with pytest.raises(ValueError, match="same absent address"):
        registers(preload=Mesh, destination=Slot)

    class Layout:
        rocc = word(0x0B, xlen=32)
        COPY = Command(2, registers(pointer=whole, destination=Slot), description="Transfer.")
        KEEP = Command(3, preload.extend(rs1=(bits("page", 12),)), description="Keep.")

    class Catalog(InstructionCatalog, encoding=Layout):
        padding = Padding()

        @family
        def transfers(self, layout):
            self.command.fields(type(layout))

    copy, keep = Catalog().build()
    assert "all_ones" not in copy["payloads"][0]["registers"][1]["padding"]
    assert [r["padding"]["all_ones"] for r in keep["payloads"][0]["registers"]] == [0xFF, 0xFF]
    Layout.KEEP.registers = preload.extend(rs2=(bits("index", 7, 4),))
    with pytest.raises(ValueError, match="sentinel"):
        Catalog().build()


def sampler(xlen):
    class Encoding:
        rocc = word(0x0B, xlen=xlen)

        class Modes:
            kind = bits("mode", 1, 0)
            gain = SourceRegisters.selected(kind, 0, rs1=(bits("channel", 2),), rs2=whole("factor"))
            reset = SourceRegisters.selected(kind, 1, rs1=(), rs2=None)

        SETTINGS = Command(11, Modes)

        class Inputs:
            voltage = SourceRegisters(rs1=whole("sample_level"))
            LEFT = Command(15, voltage)
            RIGHT = Command(4, voltage)

        class Window:
            RANGE = Command.pair(2, "first", "last")

    class Sampler(InstructionCatalog, encoding=Encoding):
        class SETTINGS(Payload):
            @form(bank="channel")
            def gain(factor):
                "Set the gain on one channel."
                assume(factor <= 7)

            def reset():
                "Clear the input state."

        # Assembly order and decoder priority are independent.
        @family
        def window(self, layout):
            self.family(layout.rocc, hw_ctrl=True).fields(layout.Window)

        @family
        def inputs(self, layout):
            command, inputs = self.command, layout.Inputs
            @command.variants(inputs.LEFT, inputs.RIGHT, bank=last.gain, name="submit")
            def submit(sample: Operand):
                "Require a level within the configured range."
                assume(sample.level <= sample.setting.factor)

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

    family = InstructionCatalog().family(word(0x0B, xlen=width))
    bind = family.instruction(catalog.encoding.Inputs)

    @bind
    def LEFT(sample: Operand):
        "Select a level."
        assume(sample.level <= 7)

    with pytest.raises(ValueError, match="no command named"):
        bind(lambda: None)


def test_reject_wrong_word_layout_and_missing_decoding_information():
    sample = SourceRegisters(rs1=whole("sample", minimum=2))
    field = sample.records(32)[0]["fields"][0]
    assert field["width"] == 32 and field["minimum"] == 2
    with pytest.raises(ValueError, match="32 or 64"):
        word(0x0B, xlen=16)
    with pytest.raises(ValueError, match="seven bits"):
        word(128)
    with pytest.raises(ValueError, match="without a fixed payload"):
        InstructionCatalog().family(word(0x2B))(Command(1, SourceRegisters()))

    class Encoding:
        rocc = word(0x2B, xlen=32)

        class Commands:
            RAW = Command(1, rs1=(bits("data", 32, 0),))

    class Catalog(InstructionCatalog, encoding=Encoding):
        @family
        def raw(self, layout):
            self.command.fields(layout.Commands)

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
        @register.variants(Layout.ENABLE, Layout.COUNT, bank=last.config)
        def update():
            "Update the selected channel."


def test_subbyte_memory_and_serial_recurrence():
    banks = BankedMemory.from_lanes(768, 2, 16, 6, rtl="samples")
    memory = Memory.view("buffer", banks, bits=6, format="i6")
    assert memory == Memory("buffer", 768, 12, 16, "i6", banks=2, rtl_fact="samples")
    assert memory.row_bytes == 12 and memory.tiles(2, 32) == 16
    assert Memory.view("buffer", banks, element=Int(6), format="i6") == memory
    with pytest.raises(ValueError, match="once"):
        Memory.view("buffer", banks, element=Int(6), bits=8, format="i6")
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
    valid, height, size = _row_layout(layout, "height", "length", width=lanes, prefix_format="byte", zero_is_period=True)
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

    valid, height, size = _row_layout(layout, "height", "length", width=lanes, prefix_format=None, zero_is_period=False)
    env.update(height=0)
    assert not evaluate(valid)
    assert evaluate(height) == 0
    assert evaluate(size) == 4 * env["length"]


def test_whole_payload_setting_keeps_its_field_limits():
    class Ports:
        STEP = Command.pair(9, "pitch", "length", step=8)

    catalog = InstructionCatalog()
    declare = catalog.family(word(0x0B, xlen=32))
    declare.latch(Ports.STEP, "Latch the byte pitch.")
    mode, = catalog.build()
    form, = mode["payloads"]
    assert form["cases"] == [{"op": "config", "when": [], "reads": [], "writes": []}]
    assert encode_payload(mode, "step", {"rs1": {"pitch": 16}, "rs2": {"length": 24}}) == {"rs1": 16, "rs2": 24}
    with pytest.raises(ValueError):
        encode_payload(mode, "step", {"rs1": {"pitch": 7}, "rs2": {"length": 24}})


def test_explicit_result_width_on_an_independent_port():
    small = Int(5)

    @equation(small, small)
    def sum_pair(x: int, y: int) -> int:
        return small(x + y)

    assert sum_pair(15, 1) == -16
    with pytest.raises(TypeError, match="result cast"):
        equation(small)(lambda value: value)


def test_the_last_row_rule_reads_only_the_sources_of_the_selected_equation():
    from merlin.contracts.isa.operands import Tile, own, select_tile
    from merlin.contracts.numerics.declarations import Float, ScalarArithmetic

    kinds = bits("kind", 1, 0).select(both=0, one=1)

    class Layout:
        STREAM = Command(5, rs1=(kinds, bits("x", 7, 2), bits("y", 13, 8)), rs2=(bits("z", 5, 0), bits("count", 9, 6)))

    rules = ScalarArithmetic(Float(e=5, m=10), "nearest_even", ("add",)).lanes | {"add": {"operations": ["add"]}}

    def rows(at):
        return Tile("store", at, own.count, format="word")

    class Kind:
        both = rows(own.z).write(rows(own.x) + rows(own.y))
        one = rows(own.z).write(rows(own.x) + own.y)

    isa = InstructionCatalog()

    @isa.family(word(0x0B)).instruction(Layout)
    def STREAM(cmd: Payload):
        "Add two rows, or a row and an immediate."
        select_tile(kinds, Kind, numerics=rules)

    names = ("kind", "x", "y", "z", "count")
    rule = Expr(str(isa["STREAM"].ends_at(9)), set(names))
    for kind, x, y, z, count in product(range(2), range(9), range(9), range(9), range(1, 4)):
        starts = (x, y, z) if kind == 0 else (x, z)
        if max(starts) + count <= 9:
            expected = any(start + count == 9 for start in starts)
            assert bool(rule(dict(zip(names, (kind, x, y, z, count), strict=True)))) == expected
