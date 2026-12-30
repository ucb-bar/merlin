"""A linear footprint cannot certify writes that could alias across address zero."""

import pytest

from merlin.contracts.assembly import Assembly
from merlin.contracts.isa.command_binding import checked_binding
from merlin.contracts.isa.effect_memory import Expr, Footprint, Region, constants


@pytest.mark.parametrize("target,command,size", [
    ("gemmini", "STORE_CMD", 32), ("mx_gemmini", "STORE_CMD", 32), ("muon", "SW", 4),
])
def test_actual_bound_store_at_end_of_address_space(target, command, size):
    package = Assembly(f"examples.designs.{target}.spec")
    design = package._design()
    doc, *_, writes = checked_binding(design, package.command_binding(), package._aliases())
    limit = 1 << doc.get("host_address_bits", design.isa["xlen"])
    store = writes[command]
    inputs = {
        **dict.fromkeys(store.names, 0), **constants(design),
        "source_rows": 2, "source_columns": 16,
        "CONFIG_CMD.store.host_stride_bytes": 16, "CONFIG_CMD.store.byte_stride": 16,
    }
    address = "host_address" if "host_address" in store.names else "rs1"
    assert store.evaluate(inputs | {address: limit - size}, limit - 1)["ranges"] == [[limit - size, limit]]
    reason = store.evaluate(inputs | {address: limit - size // 2}, limit - 1)["unbounded"]
    if address == "rs1":
        assert f"lane_address % {size} == 0" in reason
        # Even a naturally aligned lane cannot cross the declared address limit.
        reason = store.evaluate(inputs | {address: limit - size}, limit - 2)["unbounded"]
    assert "address wraps" in reason


def test_negative_pitch_can_be_bounded_but_negative_size_cannot():
    args = {"base": 16, "cols": 8, "rows": 3, "stride": -8, "reps": 2}

    def e(field):
        return Expr(field, set(args))

    region = Region("tiles", e("base"), e("cols"), e("rows"), e("stride"), ((e("reps"), e("32")),))
    fp = Footprint("dma", (region,))
    assert fp.evaluate(args, 63)["ranges"] == [[0, 24], [32, 56]]
    for base in (15, 25):
        assert "address wraps" in fp.evaluate(args | {"base": base}, 63)["unbounded"]
    for field in ("cols", "rows", "reps"):
        assert fp.evaluate(args | {field: 0}, 63)["ranges"] == []
        assert "negative" in fp.evaluate(args | {field: -1}, 63)["unbounded"]
