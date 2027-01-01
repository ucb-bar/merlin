"""A linear footprint cannot certify writes that could alias across address zero."""

import pytest

from merlin.contracts.assembly import Assembly
from merlin.contracts.isa.command_binding import checked_binding
from merlin.contracts.isa.effect_memory import Expr, Footprint, Region, constants


@pytest.mark.parametrize("target,command,size,port_bits", [
    ("gemmini", "STORE_CMD", 32, None), ("mx_gemmini", "STORE_CMD", 32, None), ("muon", "SW", 4, 31),
])
def test_actual_bound_store_at_end_of_address_space(target, command, size, port_bits):
    package = Assembly(f"examples.designs.{target}.spec")
    design = package._design()
    doc, *_, writes = checked_binding(design, package.command_binding(), package._aliases())
    host_limit = 1 << doc.get("host_address_bits", design.isa["xlen"])
    limit = 1 << port_bits if port_bits else host_limit
    store = writes[command]
    inputs = {
        **dict.fromkeys(store.names, 0), **constants(design),
        "source_rows": 2, "source_columns": 16,
        "CONFIG_CMD.store.host_stride_bytes": 16, "CONFIG_CMD.store.byte_stride": 16,
    }
    address = "host_address" if "host_address" in store.names else "rs1"
    assert store.evaluate(inputs | {address: limit - size}, limit - 1)["ranges"] == [[limit - size, limit]]
    if port_bits:
        # The last word in the 32-bit register space aliases the last word on the 31-bit tile port.
        top = store.evaluate(inputs | {address: host_limit - size}, host_limit - 1)
        assert top["ranges"] == [[limit - size, limit]]
        assert store.evaluate(inputs | {address: limit}, host_limit - 1)["ranges"] == [[0, size]]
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
