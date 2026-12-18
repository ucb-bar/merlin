from tests.assertions import raises

from merlin.tools.cca.effects import EffectError, Expr, Footprint, LocalAddresses, LocalMemory, Region
from merlin.contracts.isa.command_effects import LocalAccess
from merlin.tools.cca.command_effects import RegionAccess

NAMES = {"a", "b", "CFG.store.stride", "sw.line"}


def test_explicit_register_region_cites_checked_storage_and_rejects_out_of_range():
    storage = LocalMemory("mreg", 128, 4, 32, 32, 8, "storage.test.mreg")
    access = RegionAccess(storage, Expr("a * 8", NAMES), Expr("8", NAMES), Expr("sw.line", NAMES))
    assert access.evaluate({"a": 15, "sw.line": 32}, ()) == [
        {"field": "a * 8", "memory": "mreg", "rows": [120, 128], "columns": 32, "storage_fact": "storage.test.mreg"},
    ]
    with raises(EffectError, contains="out-of-range"):
        access.evaluate({"a": 16, "sw.line": 32}, ())


def test_expressions_compute_exactly_and_unknown_inputs_make_them_unknown():
    assert Expr("bits(a, 3, 16) * sw.line", NAMES)({"a": 0x48, "sw.line": 32}) == 9 * 32
    assert Expr("sext(a, 12) * 32 + b", NAMES)({"a": 0xFFF, "b": 64}) == 32
    assert Expr("CFG.store.stride // 2", NAMES)({"CFG.store.stride": 9}) == 4
    assert Expr("a and b", NAMES)({"a": 0, "b": None}) == 0  # false whatever the unknown is
    assert Expr("a and b", NAMES)({"a": 1, "b": None}) is None
    assert Expr("a == 0 or b", NAMES)({"a": 0}) == 1
    assert Expr("a + b", NAMES)({"a": 1}) is None
    with raises(EffectError, contains="c is not a field"):
        Expr("a + c", NAMES)
    with raises(EffectError, contains="unsupported"):
        Expr("a ** 2", NAMES)


def test_latest_falls_back_only_when_the_command_has_not_executed():
    expr = Expr("a == latest(CFG.store.stride, a)", NAMES)
    assert expr({"a": 1}) == 1  # no store-form CFG yet: the register still holds what it held
    assert expr({"a": 1, "CFG.store.stride": 1}) == 1
    assert expr({"a": 1, "CFG.store.stride": 0}) == 0
    assert expr({"a": 1, "CFG.store.stride": None}) is None  # executed with an unknown value
    with raises(EffectError, contains="unsupported"):
        Expr("latest(a + b, 0)", NAMES)


def test_a_footprint_needs_its_requirement_and_every_term():
    region = Region(None, address=Expr("a", NAMES), row_bytes=Expr("b * element_bytes", NAMES | {"element_bytes"}),
                    rows=Expr("2", NAMES), row_stride=Expr("CFG.store.stride", NAMES))
    fp = Footprint("ST", (region,), elements=((Expr("a == 0x100", NAMES), 4, "wide"), (None, 1, "narrow")),
                   requires=Expr("sw.line == 32", NAMES))
    env = {"a": 0x100, "b": 4, "CFG.store.stride": 16, "sw.line": 32}
    assert fp.evaluate(env, 0xFFFF) == {"ranges": [[0x100, 0x120]], "regions": [  # 4 wide elements per row, rows touch
        {"address": 0x100, "rows": 2, "row_bytes": 16, "row_stride": 16, "element_bytes": 4, "bytes": 32}]}
    assert fp.evaluate({**env, "a": 0x200}, 0xFFFF)["ranges"] == [[0x200, 0x204], [0x210, 0x214]]
    assert fp.evaluate({**env, "sw.line": 16}, 0xFFFF) == {"unbounded": "sw.line == 32 does not hold"}
    assert fp.evaluate({**env, "CFG.store.stride": None}, 0xFFFF) == {"unbounded": "row_stride CFG.store.stride is unknown"}
    assert fp.evaluate({**env, "a": None}, 0xFFFF) == {"unbounded": "the element format is unknown"}
    assert fp.evaluate({**env, "b": 0}, 0xFFFF) == {"ranges": [], "regions": []}


def test_regions_repeat_apply_when_their_condition_holds_and_unite():
    names = NAMES | {"n"}
    tiles = Region("tiles", address=Expr("a", names), row_bytes=Expr("4", names), rows=Expr("3", names),
                   row_stride=Expr("8", names), repeat=((Expr("n", names), Expr("0x100", names)),))
    tail = Region("tail", address=Expr("a + n * 0x100", names), row_bytes=Expr("4", names), when=Expr("b", names),
                  requires=Expr("n < 4", names))
    fp = Footprint("LOOP", (tiles, tail), when=Expr("a != 0", names))
    out = fp.evaluate({"a": 0x1000, "n": 2, "b": 1}, 0xFFFF)
    assert out["ranges"] == [[0x1000, 0x1004], [0x1008, 0x100C], [0x1010, 0x1014],
                             [0x1100, 0x1104], [0x1108, 0x110C], [0x1110, 0x1114], [0x1200, 0x1204]]
    assert [(r["name"], r["bytes"]) for r in out["regions"]] == [("tiles", 24), ("tail", 4)]
    assert out["regions"][0]["repeat"] == [[2, 0x100]]
    assert fp.evaluate({"a": 0x1000, "n": 2, "b": 0}, 0xFFFF)["ranges"][-1] == [0x1110, 0x1114]  # no tail
    assert fp.evaluate({"a": 0, "n": None, "b": None}, 0xFFFF) == {"ranges": [], "regions": []}  # the footprint's when
    assert fp.evaluate({"a": 0x1000, "n": 2, "b": None}, 0xFFFF) == {"unbounded": "tail: b is unknown"}
    assert fp.evaluate({"a": 0x1000, "n": 5, "b": 1}, 0xFFFF) == {"unbounded": "tail: n < 4 does not hold"}
    assert fp.evaluate({"a": 0x1000, "n": 0, "b": 0}, 0xFFFF)["ranges"] == []  # zero repetitions write nothing
    # rows and repetitions that touch merge into one range without listing each
    dense = Region(None, address=Expr("a", names), row_bytes=Expr("8", names), rows=Expr("n", names),
                   row_stride=Expr("8", names), repeat=((Expr("n", names), Expr("n * 8", names)),))
    assert Footprint("D", (dense,)).evaluate({"a": 0, "n": 1000}, 0xFFFFFF)["ranges"] == [[0, 8_000_000]]
    assert Expr("min(a, b) + max(a, b)", NAMES)({"a": 3, "b": 5}) == 8


def test_local_rows_decode_to_memory_bank_and_row():
    local = LocalAddresses("_row", "_is_acc", ("_garbage", "_is_acc", "_full"), (
        LocalMemory("spad", 16384, 4, 4096, 16, 8, "storage.S"), LocalMemory("acc", 1024, 2, 512, 64, 32, "storage.A")))
    decoded, outside = local.decode({"d_row": 4100, "d_is_acc": 0, "s_row": 1030, "s_is_acc": 1,
                                     "g_row": 0x3FFF, "g_is_acc": 1, "g_garbage": 1, "g_full": 1,
                                     "u_row": 3, "u_is_acc": None})
    assert decoded == {"d_row": {"memory": "spad", "bank": 1, "row": 4},
                       "s_row": {"memory": "acc", "bank": 2, "row": 6, "outside": True},
                       "g_row": {"garbage": True}}
    assert [(name, mem.name) for name, mem in outside] == [("s_row", "acc")]
    # LocalAddr.is_garbage needs every flag and every row bit: the garbage bit alone still names a row
    assert local.decode({"x_row": 5, "x_is_acc": 0, "x_garbage": 1, "x_full": 0})[0] == {
        "x_row": {"memory": "spad", "bank": 0, "row": 5}}
    assert local.decode({"y_row": 0x3FFF, "y_is_acc": 1, "y_garbage": 1, "y_full": 0})[0]["y_row"] == {
        "memory": "acc", "bank": 31, "row": 511, "outside": True}
    assert local.decode({"z_row": 7, "z_is_acc": 1, "z_garbage": 1, "z_full": 1})[0]["z_row"] == {
        "memory": "acc", "bank": 0, "row": 7}


def test_a_command_reaches_the_row_of_an_address_that_only_has_the_garbage_bit():
    local = LocalAddresses("_row", "_is_acc", ("_garbage", "_is_acc"), (
        LocalMemory("spad", 16384, 4, 4096, 16, 8, "storage.S"), LocalMemory("acc", 1024, 2, 512, 64, 32, "storage.A")))
    fields = {"d_row": 5, "d_rows": 2, "d_columns": 16, "d_is_acc": 0, "d_garbage": 1}
    access = LocalAccess.compile("d", local, set(fields))
    assert access.evaluate(fields, local.memories) == [
        {"field": "d", "memory": "spad", "rows": [5, 7], "columns": 16, "storage_fact": "storage.S"}]
    assert access.evaluate({**fields, "d_row": 0x3FFF, "d_is_acc": 1}, local.memories) == []
    with raises(EffectError, contains="unknown storage operand"):
        access.evaluate({**fields, "d_row": 0x3FFF, "d_is_acc": 1, "d_garbage": None}, local.memories)


def test_none_is_a_value_the_description_cannot_know():
    assert Expr("a != 0 or None", NAMES)({"a": 1}) == 1
    assert Expr("a != 0 or None", NAMES)({"a": 0}) is None
    assert Expr("a and None", NAMES)({"a": 0}) == 0
    assert Expr("b + (a or None)", NAMES)({"a": 0, "b": 1}) is None


def test_named_values_and_unbounded_regions_of_a_footprint():
    from types import SimpleNamespace

    from merlin.tools.cca.effects import footprints
    from merlin.tools.cca.lifting import Layout
    layouts = {"ST": Layout(fields=({"name": "addr"}, {"name": "rows"}, {"name": "acc"}))}
    design = SimpleNamespace(software={"configuration": {}}, configuration={}, numerics={"formats": {}})
    regions = [{"address": "addr", "rows": "n", "row_stride": "pitch", "row_bytes": "2", "when": "not acc"},
               {"name": "scales", "when": "acc", "unbounded": "walk state no command shows"}]
    doc = {"ST": {"values": {"n": "bits(rows, 0, 4)", "pitch": "2 * n"}, "regions": regions}}
    fp = footprints(doc, layouts, {"ST"}, design)["ST"]
    assert fp.evaluate({"addr": 0x100, "rows": 0x13, "acc": 0}, 0xFFFF)["ranges"] == [
        [0x100, 0x102], [0x106, 0x108], [0x10C, 0x10E]]  # 3 rows, 6 bytes apart
    assert fp.evaluate({"addr": 0x100, "rows": 3, "acc": 1}, 0xFFFF) == {"unbounded": "scales: walk state no command shows"}
    assert "unbounded" in fp.evaluate({"addr": 0x100, "rows": 3, "acc": None}, 0xFFFF)
    with raises(EffectError, contains="is already a field"):
        footprints({"ST": {"values": {"rows": "1"}, "regions": regions}}, layouts, {"ST"}, design)
    with raises(EffectError, contains="unbounded region has its reason"):
        footprints({"ST": {"regions": [{"unbounded": "x", "address": "addr"}]}}, layouts, {"ST"}, design)
