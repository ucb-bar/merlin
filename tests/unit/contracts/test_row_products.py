"""A second row protocol uses different names, widths and a non-maximal sentinel."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.operands import Registers
from merlin.contracts.isa.rocc import (
    Form,
    Instruction,
    InstructionCatalog,
    SourceRegisters,
    bits,
    word,
)
from merlin.contracts.isa.row_products import PreloadedRows
from merlin.contracts.isa.traversal import ProductStages
from merlin.contracts.programming import Memory, signed_result


def test_latched_product_uses_its_own_operand_constraints():
    class Encoding:
        rocc = word(0x0B)

    isa = InstructionCatalog(encoding=Encoding())
    stage = ProductStages("CAPTURE", "DOT", "KEEP")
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
        form("ingress", (bits("pitch", 8, 0), bits("rep", 12, 9))),
        form("emit", (bits("pitch", 8, 0), bits("g", 16, 12))),
    )
    op("RESET", form("reset", ()))
    op("READ", form("read", ()))
    array = PreloadedRows(
        isa=isa,
        stages=stage,
        config="SET",
        execute="issue",
        unused="aux",
        destination_flag="wide",
    )

    def mapping(unit):
        return unit.mapping(
            "dot",
            tile=(2, 2, 2),
            registers=Registers(1, 2, 2, "byte"),
            operand=Memory("ram", 64, 2, 2, "byte"),
            accumulator=Memory("sum", 64, 4, 2, "wide"),
            equation="dot",
            result=signed_result(16),
            accumulate="merge",
            readout=isa.step("READ"),
        )

    product = mapping(array)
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
    assert str(port.product_requires) == "SET.issue.fixed == 1 and SET.issue.st == 1 and CAPTURE.wide"

    with pytest.raises(ValueError, match="select its destination"):
        mapping(replace(array, destination_flag="bad"))
    with pytest.raises(ValueError, match="unused operand"):
        mapping(replace(array, unused="bad"))
    case["when"][-1][-1] = False
    with pytest.raises(ValueError, match="unused operand"):
        mapping(array)
