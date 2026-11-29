import pytest

from merlin.tools.cca.effects import EffectError, Expr, Footprint, LocalAddresses, LocalMemory

NAMES = {"a", "b", "CFG.store.stride", "sw.line"}


def test_expressions_compute_exactly_and_unknown_inputs_make_them_unknown():
    assert Expr("bits(a, 3, 16) * sw.line", NAMES)({"a": 0x48, "sw.line": 32}) == 9 * 32
    assert Expr("sext(a, 12) * 32 + b", NAMES)({"a": 0xFFF, "b": 64}) == 32
    assert Expr("CFG.store.stride // 2", NAMES)({"CFG.store.stride": 9}) == 4
    assert Expr("a and b", NAMES)({"a": 0, "b": None}) == 0  # false whatever the unknown is
    assert Expr("a and b", NAMES)({"a": 1, "b": None}) is None
    assert Expr("a == 0 or b", NAMES)({"a": 0}) == 1
    assert Expr("a + b", NAMES)({"a": 1}) is None
    with pytest.raises(EffectError, match="c is not a field"):
        Expr("a + c", NAMES)
    with pytest.raises(EffectError, match="unsupported"):
        Expr("a ** 2", NAMES)


def test_a_footprint_needs_its_requirement_and_every_term():
    fp = Footprint("ST", address=Expr("a", NAMES), row_bytes=Expr("b * element_bytes", NAMES | {"element_bytes"}),
                   rows=Expr("2", NAMES), row_stride=Expr("CFG.store.stride", NAMES),
                   elements=((Expr("a == 0x100", NAMES), 4, "wide"), (None, 1, "narrow")),
                   requires=Expr("sw.line == 32", NAMES))
    env = {"a": 0x100, "b": 4, "CFG.store.stride": 16, "sw.line": 32}
    assert fp.evaluate(env, 0xFFFF)["ranges"] == [[0x100, 0x120]]  # 4 wide elements per row, rows touch
    assert fp.evaluate({**env, "a": 0x200}, 0xFFFF)["ranges"] == [[0x200, 0x204], [0x210, 0x214]]
    assert fp.evaluate({**env, "sw.line": 16}, 0xFFFF) == {"unbounded": "sw.line == 32 does not hold"}
    assert fp.evaluate({**env, "CFG.store.stride": None}, 0xFFFF) == {"unbounded": "row_stride CFG.store.stride is unknown"}
    assert fp.evaluate({**env, "a": None}, 0xFFFF) == {"unbounded": "the element format is unknown"}
    assert fp.evaluate({**env, "b": 0}, 0xFFFF) == {"ranges": []}


def test_local_rows_decode_to_memory_bank_and_row():
    local = LocalAddresses("_row", "_is_acc", "_garbage", (
        LocalMemory("spad", 16384, 4, 4096, 16, 8, "storage.S"), LocalMemory("acc", 1024, 2, 512, 64, 32, "storage.A")))
    decoded, outside = local.decode({"d_row": 4100, "d_is_acc": 0, "s_row": 1030, "s_is_acc": 1,
                                     "g_row": 0x3FFF, "g_is_acc": 1, "g_garbage": 1, "u_row": 3, "u_is_acc": None})
    assert decoded == {"d_row": {"memory": "spad", "bank": 1, "row": 4},
                       "s_row": {"memory": "acc", "bank": 2, "row": 6, "outside": True},
                       "g_row": {"garbage": True}}
    assert [(name, mem.name) for name, mem in outside] == [("s_row", "acc")]
