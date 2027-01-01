"""A second row protocol uses different names, widths and a non-maximal sentinel."""

from dataclasses import replace

import pytest

from merlin.contracts.hardware.families import BlockScaledArray, SystolicArray
from merlin.contracts.hardware.windows import ResultPanels
from merlin.contracts.isa.operands import (
    InstructionCase,
    Operand,
    OperandMatch,
    Registers,
    Tile,
    last,
    own,
    rescale,
)
from merlin.contracts.isa.rocc import (
    Command,
    Form,
    Instruction,
    InstructionCatalog,
    SourceRegisters,
    bits,
    word,
)
from merlin.contracts.isa.rocc_binding import RoCCBinding
from merlin.contracts.isa.row_products import ScaledRows
from merlin.contracts.isa.traversal import ProductStages
from merlin.contracts.programming import Memory, signed_result


def test_latched_product_uses_its_own_operand_constraints():
    class Encoding:
        rocc = word(0x0B)
        KEEP = Command(2, rtl="REPEAT")

    isa = InstructionCatalog(encoding=Encoding())
    case = InstructionCase([])
    case.conditions = [
        (last.capture.wide, True),
        (OperandMatch(Operand("aux"), index=5, empty=1), True),
    ]
    lhs = Tile("ram", stride=last.issue.ld)
    weights = Tile("weights")
    dest = Tile("sum", stride=last.issue.st, accumulate=last.capture.add)
    case.write(weights, Tile("ram"))
    case.write(dest, lhs @ weights)
    reuse = InstructionCase([])
    reuse.write(dest, lhs @ weights)

    def form(name, fields, *cases, **options):
        return Form(name, "test", SourceRegisters(rs1=fields), cases=cases, forbidden=(), **options)

    def op(name, *forms):
        isa.instructions.append(Instruction(name, Encoding.rocc, len(isa.instructions), list(forms)))

    op("CAPTURE", form("capture", (bits("wide", 0), bits("add", 1)), InstructionCase([]), then=("KEEP", "DOT")))
    op("DOT", form("dot", (bits("aux_index", 2, 0), bits("aux_empty", 3)), case))
    op("KEEP", form("keep", (), reuse))
    issue = InstructionCase([])
    issue.conditions = [(own.fixed == 1, True)]
    op(
        "SET",
        form(
            "issue",
            (bits("ld", 5, 0), bits("st", 11, 6), bits("g", 16, 12), bits("fixed", 17)),
            issue,
        ),
        form("ingress", (bits("pitch", 8, 0), bits("rep", 12, 9), bits("port", 14, 13)), bank="port"),
        form("emit", (bits("pitch", 8, 0), bits("g", 16, 12), bits("act", 19, 18))),
    )
    op("RESET", form("reset", ()))
    op("READ", form("read", ()))
    stage = ProductStages.resident(isa, "CAPTURE")
    reuse.writes[0].reads[1] = Tile("elsewhere")
    with pytest.raises(ValueError, match="resident tile"):
        ProductStages.resident(isa, "CAPTURE")
    reuse.writes[0].reads[1] = weights
    assert stage.order == ("CAPTURE", "DOT", "REPEAT")
    with pytest.raises(ValueError, match="unknown product instruction"):
        ProductStages.bind(isa, "CAPTURE", "DOT", "REPEAT")
    array = ScaledRows(
        isa=isa, setup="CAPTURE", config="SET", load="FILL", store="SEND",
        flush="RESET", repeat="rep",
        destination_flag="wide", source_flag="sums", full="hi",
    )

    output = InstructionCase([])
    output.conditions = [(own.hi, False), (own.sums, True)]
    output.write(Tile("host", stride=last.emit.pitch),
                 rescale(Tile("sum"), last.emit.g, to="byte", relu=last.emit.act == 3))
    op("SEND", form("send", (bits("sums", 0), bits("hi", 1)), output))

    def mapping(unit, stationary="rhs"):
        return unit.mapping(
            "dot",
            product=SystolicArray(tile=2, arithmetic="dot", stationary=stationary),
            operand=Memory("ram", 64, 2, 2, "byte"),
            accumulator=Memory("sum", 64, 4, 2, "wide"),
            result=signed_result(16),
            accumulate="merge",
        )

    with pytest.raises(ValueError, match="declared weight register"):
        mapping(array)
    isa.weights = Registers(1, 3, 2, "byte")
    with pytest.raises(ValueError, match="dimensions"):
        mapping(array)
    isa.weights = Registers(1, 2, 2, "byte")
    product = mapping(array)
    assert product.engine("filter").family.stationary == "rhs"
    with pytest.raises(ValueError, match="stationary"):
        mapping(array, "out")
    packed = BlockScaledArray(tile=3, block=8, packing=(2, 1))
    assert packed.packed("sum").tile == (6, 3, 8)
    folded = replace(packed, panels=ResultPanels(rows=6, columns=5, rows_per_word=2, full_column_groups=True))
    assert folded.packed("sum", group=2).tile == (6, 30, 8)
    with pytest.raises(ValueError, match="group size"):
        folded.packed("sum", group=0)
    with pytest.raises(ValueError, match="packing"):
        BlockScaledArray(tile=3, block=8, packing=(0, 1))
    assert product.load_weights.controls == {"add": "merge", "wide": 1}
    assert product.first_product.controls == {"aux_index": 5, "aux_empty": 1}
    assert product.operands.W.name == "weights"
    binding = RoCCBinding(Encoding.rocc, "control", "i", 0, (), ())
    array.bind_product(binding, preload="panel")
    effects = binding.record()
    assert effects["operation_effects"]["matmul"] == {
        "requires": "SET.issue.fixed == 1 and CAPTURE.wide", "extra_reads": ["aux"],
    }
    assert effects["command_effects"]["CAPTURE"]["reads"] == ["panel"]

    host_read = Tile("host", stride=last.ingress[2].pitch)
    fill = InstructionCase([])
    fill.write(Tile("ram"), host_read)
    op("FILL", form("fill", (bits("wide", 0),), fill))
    rows = array.transfer
    assert (rows.input_pitch, rows.output_pitch) == ("ld", "st")
    assert (rows.host_pitch, rows.gain, rows.repeat, rows.unused_operand) == ("pitch", "g", "rep", "aux")
    assert (array.load_mode.name, array.store_mode.name) == ("ingress", "emit")
    assert product.readout == array.raw
    exits = array.scaled(product)
    assert exits["scaled"]["relu_after_narrow"] == ["SET", "emit", "rs1", "act", 3]
    assert exits["scaled"]["scale"] == ["SET", "emit", "rs1", "g"]
    assert str(array.store_pitch) == "SET.emit.pitch"
    port, = array.load_ports
    assert str(port.pitch) == "SET.ingress.port2.pitch"
    assert str(port.fields.rep) == "SET.ingress.port2.rep"
    fill.writes[0].reads[0] = replace(host_read, stride=last.ingress[2].rep)
    with pytest.raises(ValueError, match="shared host pitch"):
        _ = array.load_ports
    fill.writes[0].reads[0] = host_read
    second = InstructionCase([])
    second.write(Tile("ram"), replace(host_read, stride=last.ingress[1].pitch))
    isa["FILL"].payloads[0] = replace(isa["FILL"].payloads[0], cases=(fill, second))
    with pytest.raises(ValueError, match="single load context"):
        _ = array.load_ports
    with pytest.raises(ValueError, match="raw readout"):
        array.scaled(replace(product, readout=isa.step("READ")))
    with pytest.raises(ValueError, match="select the accumulator"):
        replace(array, full="sums", source_flag="hi").scaled(product)
    output.writes[0].reads[1] = last.ingress.g
    with pytest.raises(ValueError, match="persistent field"):
        replace(array).scaled(product)

    with pytest.raises(ValueError, match="select its destination"):
        mapping(replace(array, destination_flag="bad"))
    case.conditions.append((OperandMatch(Operand("other"), index=5), True))
    with pytest.raises(ValueError, match="unused operand"):
        mapping(array)
    case.conditions.pop()
    case.conditions[-1] = (case.conditions[-1][0], False)
    with pytest.raises(ValueError, match="unused operand"):
        mapping(array)


def test_project_ordered_axes_without_reserving_field_names():
    from merlin.contracts.controllers import panel_pair
    from merlin.contracts.isa.rocc_binding import Fields, axis_fields

    setup = Fields(SourceRegisters(rs1=(bits("bank", 0), bits("w", 1))), scope="TILE")
    assert str(setup.bank) == "TILE.bank" and setup.bank.is_predicate
    selected = axis_fields(setup, "w", "bank")
    assert list(map(str, selected.values())) == ["TILE.w", "TILE.bank"]
    with pytest.raises(ValueError, match="no such field"):
        axis_fields(setup, "missing")
    with pytest.raises(ValueError, match="distinct"):
        axis_fields(setup, "w", "w")

    ambiguous = Fields(SourceRegisters(rs1=(bits("count", 0),), rs2=(bits("count", 7, 0),)))
    with pytest.raises(ValueError, match="source field count.*ambiguous"):
        _ = ambiguous.count

    addresses = Fields(SourceRegisters(rs1=(bits("z", 0),), rs2=(bits("a", 0),)), scope="BASE")
    pitches = Fields(SourceRegisters(rs1=(bits("y", 0),), rs2=(bits("b", 0),)), scope="STEP")
    first, second = panel_pair(addresses, pitches)
    assert first[0].origin.register == "rs1" and second[0].origin.register == "rs2"
    assert first[1].origin.encoding.name == "y" and second[1].origin.encoding.offset == 0
    assert (first[0] + first[1]).origin is None
    assert tuple(map(str, first)) == ("BASE.z", "STEP.y")
    assert tuple(map(str, second)) == ("BASE.a", "STEP.b")
    with pytest.raises(ValueError, match="single-field"):
        panel_pair(addresses, setup)
