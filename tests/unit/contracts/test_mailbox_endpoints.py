"""A polled mailbox needs real data transfers and a correctly scoped core drain."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.components import Component
from merlin.contracts.hardware.mailbox import Access, RegisterPage, widths
from merlin.contracts.isa.semantics import describe


@pytest.fixture(scope="module")
def system():
    (s,), _ = load_systems(Path("examples/designs/radiance/spec"))
    return s


@pytest.mark.parametrize("change", [
    {"word_bits": 16}, {"store": "SW"}, {"load": "LW"}, {"store": "LW_SHARED", "load": "SW_SHARED"},
    {"fences": ()}, {"fences": ("BEQ", "BNE")}, {"fences": ("FENCE_SHARED", "FENCE_RW")},
    {"fences": ("FENCE_I", "FENCE_SHARED")},
    {"fences": ("FENCE_SHARED",)}, {"page": RegisterPage("shared", 1 << 32, 4096)},
])
def test_wrong_issuer(system, change):
    with pytest.raises(ValueError):
        box = replace(system.fabric.mailbox, **change)
        replace(system, fabric=replace(system.fabric, mailbox=box))


@pytest.mark.parametrize("status", ["disabled", "reserved"])
@pytest.mark.parametrize("name", ["SW_SHARED", "LW_SHARED", "FENCE_SHARED"])
def test_decodable_but_unavailable(system, name, status):
    design = load_design("examples/designs/muon/spec")
    row = next(m for m in design.isa["instructions"] if m["id"] == name)
    row["availability"] = status
    unit = Component.bind("issuer", design)
    assert name in unit.commands
    with pytest.raises(ValueError, match="available"):
        system.fabric.mailbox.check_issuer(unit, 32)


def test_drain_reaches_shared_semantics():
    design = load_design("examples/designs/muon/spec")
    effects = describe(design)
    data = {"drains": ["global", "shared"], "flush": ["global"], "acquire": ["global"], "coalesce": True}
    assert effects["FENCE_RW"]["lane_fence"] == data
    assert effects["FENCE_I"]["lane_fence"] == {**data, "invalidate_fetch": True}
    assert effects["FENCE_SHARED"]["lane_fence"] == {"drains": ["shared"], "flush": []}
    row = next(m for m in design.isa["instructions"] if m["id"] == "FENCE_SHARED")
    row["lane_fence"]["drains"] = ["missing"]
    with pytest.raises(ValueError, match="undeclared"):
        design.validate()


def test_idle_requires_a_real_status_read(system):
    box = system.fabric.mailbox
    frame = tuple(Access(box.store, offset, value)
                  for offset, value in zip(box.writes, (1, 2, 3, 4, 0x3620B07B), strict=True))
    fences = tuple(Access(k) for k in box.fences)
    with pytest.raises(ValueError, match="busy status"):
        box.completed(frame + fences + (Access(box.load, box.busy, 2), Access(box.load, box.busy, 0)))
    for addr in (0x600, 0x20000, 0x84001, 0x85000, 0x40084000):
        with pytest.raises(ValueError, match="canonical"):
            box.page.offset("shared", addr, 4)


@pytest.mark.parametrize("header", [77, 0x3620B0FB, 0xFE20B07B])
def test_unrecognized_or_wrong_pins(system, header):
    box = system.fabric.mailbox
    frame = tuple(Access(box.store, offset, value)
                  for offset, value in zip(box.writes, (1, 2, 3, 4, header), strict=True))
    with pytest.raises(ValueError, match="command header"):
        box.completed(frame)


def test_payload_decode_checks_the_pinned_receiver(system):
    port = system.fabric.mailbox.port
    design = load_design("examples/designs/mx_gemmini/spec")
    assert len(port.headers) == 38
    command = (0x3620B07B, 0x1000000200000, 0x2000000000080)
    row, = port.decode(design, (command,))
    assert row["instruction"] == "MX_LOAD_SCALES"
    assert row["fields"]["rs1"]["dram"] == command[1] % (1 << 40)
    with pytest.raises(ValueError, match="alignment"):
        port.decode(design, ((command[0], command[1] + 1, command[2]),))
    with pytest.raises(ValueError, match="selected ISA"):
        port.decode(load_design("examples/designs/gemmini/spec"), (command,))


def test_receiver_address_width_is_independent_of_issuer_pointers(system):
    from merlin.verification.mailbox import packet_bounds

    receiver = load_design("examples/designs/mx_gemmini/spec")
    high = [[0x3620B07B, 1 << 32, 16]]
    assert packet_bounds(system, [receiver], high)["plane_transfers"]["payload_bytes"] == 16
    narrow = replace(system, fabric=replace(system.fabric, receiver_address_bits=32))
    assert packet_bounds(narrow, [receiver], high)["unresolved"]
    assert packet_bounds(system, [receiver], [[0x3620B07B, (1 << 33) - 8, 16]])["unresolved"]


def test_instance_exclusions_do_not_change_the_parent_isa(system):
    from merlin.contracts.hardware.mailbox import CommandPort

    box = system.fabric.mailbox
    design = load_design("examples/designs/mx_gemmini/spec")
    instance = box.port
    base = CommandPort.bind(design, instance.registers, **dict(instance.pins))
    assert len(instance.commands) == 30 and len(base.commands) == 38
    assert instance.headers == base.headers
    assert system.component("matrix").commands == instance.commands
    for name, _ in instance.unavailable:
        header = base.enabled[name]
        assert name not in instance.commands
        frame = tuple(Access(box.store, offset, value)
                      for offset, value in zip(box.writes, (0, 0, 0, 0, header), strict=True))
        with pytest.raises(ValueError, match="unavailable"):
            box.completed(frame)
    for exclusion in ({"unknown": "unsupported"}, {"MVIN": " "}, {"VPU_EXEC": "duplicate"}):
        with pytest.raises(ValueError, match="command exclusions"):
            instance.without(**exclusion)
    alternate = base.without(MX_LOAD_SCALES="no DMA port")
    payload = ((0x3620B07B, 0x1000000200000, 0x2000000000080),)
    assert alternate.inspect(design, payload)[0]["unavailable"] == "no DMA port"
    with pytest.raises(ValueError, match="no DMA port"):
        alternate.decode(design, payload)
    assert "unavailable" not in base.decode(design, payload)[0]


def test_receiver_field_widths_are_instance_local(system):
    from merlin.contracts.hardware.mailbox import CommandPort

    instance = system.fabric.mailbox.port
    design = load_design("examples/designs/mx_gemmini/spec")
    base = CommandPort.bind(design, instance.registers, **dict(instance.pins))
    for name, a, b in (("MVIN", 0, 64 << 32), ("CONFIG", (8192 << 16) | 1, 0),
                       ("CONFIG", (0x40000000 << 32) | 1, 16), ("LOOP_WS", 0, 1 << 12),
                       ("PRELOAD", 1 << 55, 0)):
        payload = ((base.enabled[name], a, b),)
        assert "unavailable" not in base.decode(design, payload)[0]
        with pytest.raises(ValueError, match="instance bits"):
            instance.decode(design, payload)

    views = ("software", "numerics", "isa", "application", "configuration")
    other = replace(design, **{k: getattr(design, k) | {"target": "AnotherReceiver"} for k in views})
    width = {"MVIN": widths(destination_columns=5), "LOOP_WS": widths(lut_per_k_block=None)}
    for wrong in (False, 0, -1):
        with pytest.raises(ValueError, match="positive field width"):
            widths(destination_columns=wrong)
    port = CommandPort.bind(other, instance.registers, field_bits=width, **dict(instance.pins))
    assert ("LOOP_WS", "lut_per_k_block", 0) in port.field_bits
    for cols in (31, 32):
        payload = ((base.enabled["MVIN"], 0, cols << 32),)
        assert instance.decode(design, payload)
        assert ("unavailable" in port.inspect(other, payload)[0]) == (cols == 32)
    for bad in ({"MVIN": {"unknown": 1}}, {"CONFIG": {"block_stride": 8}},
                {"MVIN": {"destination_columns": 8}}, {"MVIN": {"destination_columns": False}}):
        with pytest.raises(ValueError, match="gateway payloads|narrower field"):
            CommandPort.bind(other, instance.registers, field_bits=bad, **dict(instance.pins))
