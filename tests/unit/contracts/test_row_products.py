"""A second row protocol uses different names, widths and a non-maximal sentinel."""

from dataclasses import replace

import pytest

from merlin.contracts.hardware.families import BlockScaledArray, SystolicArray
from merlin.contracts.hardware.windows import ResultPanels
from merlin.contracts.isa.operands import Registers
from merlin.contracts.isa.rocc import (
    Command,
    Form,
    Instruction,
    InstructionCatalog,
    SourceRegisters,
    bits,
    word,
)
from merlin.contracts.isa.row_products import PreloadedRows, ScaledRows
from merlin.contracts.isa.traversal import ProductStages
from merlin.contracts.programming import Memory, signed_result


def test_latched_product_uses_its_own_operand_constraints():
    class Encoding:
        rocc = word(0x0B)
        KEEP = Command(2, rtl="REPEAT")

    isa = InstructionCatalog(encoding=Encoding())
    case = {
        "op": "matmul",
        "when": [
            [["last", "capture", "wide"], True],
            [["all", [["this", "aux_index"], 5], [["this", "aux_empty"], 1]], True],
        ],
        "reads": [
            {"memory": "ram", "stride": ["last", "issue", "ld"]},
            {"memory": "ram", "through": "weights"},
        ],
        "writes": [
            {
                "memory": "sum",
                "stride": ["last", "issue", "st"],
                "accumulate": ["last", "capture", "add"],
            }
        ],
    }

    def form(name, fields, cases=()):
        return Form(name, "test", SourceRegisters(rs1=fields), {"cases": list(cases)})

    def op(name, *forms):
        isa.instructions.append(Instruction(name, Encoding.rocc, len(isa.instructions), list(forms)))

    op("CAPTURE", form("capture", (bits("wide", 0), bits("add", 1))))
    op("DOT", form("dot", (bits("aux_index", 2, 0), bits("aux_empty", 3)), (case,)))
    op("KEEP", form("keep", ()))
    op(
        "SET",
        form(
            "issue",
            (bits("ld", 5, 0), bits("st", 11, 6), bits("g", 16, 12), bits("fixed", 17)),
        ),
        form("ingress", (bits("pitch", 8, 0), bits("rep", 12, 9), bits("port", 14, 13))),
        form("emit", (bits("pitch", 8, 0), bits("g", 16, 12), bits("act", 19, 18))),
    )
    op("RESET", form("reset", ()))
    op("READ", form("read", ()))
    setup = isa["CAPTURE"].payloads[0].behavior
    setup.update(then=["KEEP", "DOT"], cases=[{"op": "config", "reads": [], "writes": []}])
    reuse = {"memory": "weights"}
    isa["KEEP"].payloads[0].behavior["cases"] = [{**case, "reads": [case["reads"][0], reuse]}]
    stage = ProductStages.resident(isa, "CAPTURE")
    reuse["memory"] = "elsewhere"
    with pytest.raises(ValueError, match="resident tile"):
        ProductStages.resident(isa, "CAPTURE")
    reuse["memory"] = "weights"
    assert stage.order == ("CAPTURE", "DOT", "REPEAT")
    with pytest.raises(ValueError, match="unknown product instruction"):
        ProductStages.bind(isa, "CAPTURE", "DOT", "REPEAT")
    array = PreloadedRows(
        isa=isa,
        stages=stage,
        config="SET",
        execute="issue",
        unused="aux",
        destination_flag="wide",
    )

    def mapping(unit, stationary="rhs"):
        return unit.mapping(
            "dot",
            product=SystolicArray(tile=2, arithmetic="dot", stationary=stationary),
            registers=Registers(1, 2, 2, "byte"),
            operand=Memory("ram", 64, 2, 2, "byte"),
            accumulator=Memory("sum", 64, 4, 2, "wide"),
            result=signed_result(16),
            accumulate="merge",
            readout=isa.step("READ"),
        )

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
    rows = array.rows(
        flush="RESET",
        load="ingress",
        store="emit",
        host_pitch="pitch",
        gain="g",
        repeat="rep",
    )
    assert (rows.input_pitch, rows.output_pitch) == ("ld", "st")
    port = array.port(preload="panel", mode=("fixed", 1), require_clear=())
    assert str(port.product_requires) == "SET.issue.fixed == 1 and CAPTURE.wide"

    output = {
        "op": "rescale",
        "when": [[["this", "hi"], False], [["this", "sums"], True]],
        "reads": [{"memory": "sum"}, ["last", "emit", "g"], ["==", ["last", "emit", "act"], 3]],
        "writes": [{"memory": "host", "stride": ["last", "emit", "pitch"]}],
    }
    op("SEND", form("send", (bits("sums", 0), bits("hi", 1)), (output,)))
    isa["SET"].payloads[1].behavior["bank"] = "port"
    host_read = {"memory": "host", "stride": ["last", "ingress", 2, "pitch"]}
    op("FILL", form("fill", (bits("wide", 0),), ({"reads": [host_read]},)))
    linked = ScaledRows(
        isa=isa,
        stages=stage,
        config="SET",
        execute="issue",
        unused="aux",
        destination_flag="wide",
        load=("FILL", "ingress"),
        store=("SEND", "emit"),
        source_flag="sums",
        full="hi",
    )
    unit = replace(product, readout=linked.raw)
    exits = linked.scaled(unit)
    assert exits["scaled"]["relu_after_narrow"] == ["SET", "emit", "rs1", "act", 3]
    assert exits["scaled"]["scale"] == ["SET", "emit", "rs1", "g"]
    assert linked.transfer(flush="RESET", repeat="rep") == rows
    assert str(linked.store_pitch) == "SET.emit.pitch"
    assert str(linked.load_pitch("FILL")) == "SET.ingress.port2.pitch"
    port, = linked.load_ports("FILL")
    assert str(port.fields.rep) == "SET.ingress.port2.rep"
    host_read["stride"] = ["last", "ingress", 2, "rep"]
    with pytest.raises(ValueError, match="shared host pitch"):
        linked.load_ports("FILL")
    host_read["stride"] = ["last", "ingress", 2, "pitch"]
    second = {"memory": "host", "stride": ["last", "ingress", 1, "pitch"]}
    isa["FILL"].payloads[0].behavior["cases"].append({"reads": [second]})
    with pytest.raises(ValueError, match="single load context"):
        linked.load_pitch("FILL")
    with pytest.raises(ValueError, match="raw readout"):
        linked.scaled(product)
    with pytest.raises(ValueError, match="select the accumulator"):
        replace(linked, full="sums", source_flag="hi").scaled(unit)
    with pytest.raises(ValueError, match="persistent field"):
        replace(linked, store=("SEND", "ingress")).scaled(unit)

    with pytest.raises(ValueError, match="select its destination"):
        mapping(replace(array, destination_flag="bad"))
    with pytest.raises(ValueError, match="unused operand"):
        mapping(replace(array, unused="bad"))
    case["when"][-1][-1] = False
    with pytest.raises(ValueError, match="unused operand"):
        mapping(array)


def test_project_ordered_axes_without_reserving_field_names():
    from merlin.contracts.controllers import panel_pair
    from merlin.contracts.isa.rocc_binding import Fields, axis_fields

    setup = Fields(SourceRegisters(rs1=(bits("bank", 0), bits("w", 1))), scope="TILE")
    selected = axis_fields(setup, "w", "bank")
    assert list(map(str, selected.values())) == ["TILE.w", "TILE.bank"]
    with pytest.raises(ValueError, match="no such field"):
        axis_fields(setup, "missing")
    with pytest.raises(ValueError, match="distinct"):
        axis_fields(setup, "w", "w")

    addresses = Fields(SourceRegisters(rs1=(bits("z", 0),), rs2=(bits("a", 0),)), scope="BASE")
    pitches = Fields(SourceRegisters(rs1=(bits("y", 0),), rs2=(bits("b", 0),)), scope="STEP")
    first, second = panel_pair(addresses, pitches)
    assert tuple(map(str, first)) == ("BASE.z", "STEP.y")
    assert tuple(map(str, second)) == ("BASE.a", "STEP.b")
    with pytest.raises(ValueError, match="single-field"):
        panel_pair(addresses, setup)
