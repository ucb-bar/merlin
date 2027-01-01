"""The diagnostic delay is an ISA field, with separate timing and padding evidence."""

from copy import deepcopy

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode
from merlin.testgen.qualification.native import image, serial_image


def _decode(design, binary):
    return [decode(design.isa["instructions"], int.from_bytes(binary[i:i + 4], "little"))
            for i in range(0, len(binary), 4)]


def test_serial_image_retains_words_and_separates_unmodeled_delays():
    design = deepcopy(load_design("examples/designs/atlas/spec"))
    # Both the mnemonic and the range are properties of this particular instruction.
    gap = next(m for m in design.isa["instructions"] if m["id"] == "DELAY")
    gap["id"] = "SPACE"
    gap["operands"][0].update(maximum=218, step=4)
    steps = [[("SELD", {"scale_register": 1, "rs1": 3, "offset": 0}),
              ("VFP8PACK", {"destination": 2, "source": 0, "scale_register": 1})]]
    raw = image(design.isa, steps)
    timed, delays, unknown = serial_image(design, steps)
    assert delays == {"SELD": 4, "VFP8PACK": 216}
    assert unknown == ["VFP8PACK"]
    words = _decode(design, timed)
    assert [w for w in words if w[0] != "SPACE"] == _decode(design, raw)
    assert [v["cycles"] for op, v in words if op == "SPACE"] == [4, 216]


def test_timed_tile_and_omitted_image_need_capacity():
    design = deepcopy(load_design("examples/designs/atlas/spec"))
    command = [[("VSTORE", {"source": 2, "rs1": 1024, "offset": 0})]]
    timing = design.software["timing"]
    timing["transfers"]["VSTORE"] = 63
    timed, delays, unknown = serial_image(design, command)
    assert not unknown and delays == {"VSTORE": 63}
    assert _decode(design, timed)[-2] == ("DELAY", {"cycles": 63})
    design.software["programming"]["image_capacity"]["imem_bytes"] = len(timed) - 1
    with pytest.raises(ValueError, match="instruction memory"):
        serial_image(design, command)
    timing["issue_period"] = 2
    with pytest.raises(ValueError, match="single-cycle"):
        serial_image(design, command)


def test_writeback_checks_slots_logic_dependencies_and_stalls():
    from merlin.contracts.hardware.completion import CompletionTrace

    design = load_design("examples/designs/atlas/spec")
    trace = CompletionTrace(design.software["programming"]["writeback"])
    trace.issue("e", "VEXP")
    trace.issue("t", "VTRPOSE_XLU")
    assert not trace.accept("t", 0, 31)
    with pytest.raises(ValueError, match="slots"):
        trace.issue("t2", "VTRPOSE_XLU")
    assert trace.accept("t", 0)
    trace.issue("t2", "VTRPOSE_XLU")
    assert trace.accept("t2", 0, 32)
    with pytest.raises(ValueError, match="logic"):
        trace.issue("e2", "VEXP2")
    trace.issue("p", "VFP8PACK")
    assert trace.accept("p", 0, 32)
    with pytest.raises(ValueError, match="slots"):
        trace.issue("r", "VREDSUM_ROW_BF16")
    with pytest.raises(ValueError, match="dependency"):
        trace.issue("s", "VSIN", after=("e",))
    assert trace.accept("e", 0, 64)
    trace.issue("r", "VREDSUM_ROW_BF16", after=("p", "e"))
    assert not trace.accept("r", 1, 32)
    assert not trace.accept("r", 0, 31)
    with pytest.raises(ValueError, match="unfinished outputs"):
        trace.finish()
    with pytest.raises(ValueError, match="invalid writeback"):
        trace.accept("r", 1)
    assert trace.accept("r", 0)
    trace.finish()


def _output(name, operation):
    from merlin.contracts.isa.operands import Result, Tile
    from merlin.contracts.isa.rv32 import Instruction, InstructionForm

    out = Tile("out")
    return Instruction(name, "test", InstructionForm(0x0B), (), {}, body=out.write(Result(None, out, identity=operation)))


def test_standalone_writeback_pool_uses_declared_counts():
    from merlin.contracts.hardware.completion import (
        CompletionTrace,
        WritebackPool,
        validate_pools,
    )

    pool = WritebackPool("out", 3, (_output("SEND", "stream"),), (2, 7))
    pools = {pool.name: pool.record()}
    validate_pools(pools, {"SEND"})
    trace = CompletionTrace(pools)
    trace.issue("a", "SEND")
    assert not trace.accept("a", 0, 2)
    assert trace.accept("a", 1, 7)
    with pytest.raises(ValueError, match="unknown or ambiguous"):
        validate_pools(pools, {"RECV"})
    with pytest.raises(ValueError, match="invalid resource"):
        validate_pools({"bad": WritebackPool("bad", 1, (_output("SEND", "stream"),), (0,)).record()}, {"SEND"})


def test_visibility_is_distinct_from_service_and_cannot_be_double_counted():
    from merlin.contracts.hardware.completion import (
        CompletionTrace,
        WritebackPool,
        Writes,
    )

    pool = WritebackPool("parallel", 1, (_output("X", "x"),), (Writes(2, after=3), 2))
    pools = {pool.name: pool.record()}
    trace = CompletionTrace(pools)
    trace.issue("first", "X")
    with pytest.raises(ValueError, match="expected 0 visible"):
        trace.respond("first", 0, 2, writes=1)
    assert not trace.respond("first", 0, 2, writes=0)
    assert not trace.respond("first", 0, 2, writes=1)
    with pytest.raises(ValueError, match="cannot mix"):
        trace.accept("first", 0)
    assert not trace.accept("first", 1, 2)
    assert trace.respond("first", 0, 1, writes=1)
    trace.finish()
    pools["parallel"]["instructions"]["X"]["prefix"] = [1]
    with pytest.raises(ValueError, match="prefix"):
        CompletionTrace(pools)


@pytest.mark.parametrize("instruction", ["VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16"])
def test_column_reductions_write_only_the_last_pair(instruction):
    from merlin.contracts.hardware.completion import CompletionTrace

    pools = load_design("examples/designs/atlas/spec").software["programming"]["writeback"]
    trace = CompletionTrace(pools)
    trace.issue("col", instruction)
    assert not trace.respond("col", 0, 64, writes=0)
    with pytest.raises(ValueError, match="shared logic"):
        trace.issue("next", instruction)
    assert not trace.respond("col", 0, 63, writes=63)
    assert trace.respond("col", 0, 1, writes=1)
    trace.issue("next", instruction)
    assert trace.accept("next", 0, 64)
    trace.finish()
