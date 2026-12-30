from merlin.tools.circt.dataflow import CONFLICT, _merge, pattern


def test_command_bits_cross_memories_registers_and_instances(flow, design):
    ctrl = design.modules["Ctrl"]
    funct_arg = ctrl.op.regions[0].block.args[0]
    assert flow.bits("Top/ctrl", funct_arg) == tuple((0, b) for b in range(7))


def test_compares_become_patterns(flow, design):
    ctrl = design.modules["Ctrl"]
    found = [pattern(flow, "Top/ctrl", ctrl, op) for op in ctrl.ops("comb.icmp")]
    assert found == [(0, 0x7F, 2, "=="), (0, 0x7F, 3, "=="), (0, 0x7F, 9, ">"), (0, 0x67, 0x43, "==")]


def test_merge_marks_disagreeing_bits():
    assert _merge(((0, 1), None), (None, (0, 2))) == ((0, 1), (0, 2))
    assert _merge(((0, 1),), ((0, 2),)) == (CONFLICT,)
