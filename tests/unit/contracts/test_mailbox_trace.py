"""No completion credit for ordinary memory, other issuers or missing fences."""

from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts.authored import load_systems
from merlin.testgen.qualification.mailbox import sample_frames
from merlin.testgen.qualification.systems import qualify_system
from merlin.verification.mailbox import observe


@pytest.fixture(scope="module")
def trace():
    sources = []
    (system,), _ = load_systems(Path("examples/designs/radiance/spec"), components=sources)
    box = system.fabric.mailbox
    events, forms = sample_frames(box, *sources)
    return system, sources, events, forms


def test_encoded_gateway_transport(trace):
    system, sources, events, forms = trace
    frames = observe(system, *sources, events)
    assert len(forms) == len(frames) == 32
    assert [f"{row['instruction']}.{row['form']}" for row in frames] == forms
    receipt = qualify_system(system, sources)["mailbox"]
    assert receipt["events"] == 164 and receipt["forms"] == forms
    assert set(receipt["unavailable"]) == {
        "VPU_EXEC", "COUNTER_OP", "SPAD_REQUANT", "QUEUE_FREE", "LOOP_WS_CONFIG_LUTS",
        "LOOP_WS_CONFIG_KMIX", "LOOP_WS_CONFIG_KMASK", "LOOP_WS_CONFIG_KMIX_A",
    }
    assert not {row["instruction"] for row in frames}.intersection(receipt["unavailable"])
    assert receipt["physical_base"] == 0x40084000
    assert not receipt["receiver_executed"]
    with pytest.raises(ValueError, match="receiver ISA"):
        qualify_system(system, sources[:1])


@pytest.mark.parametrize("fault", ["base", "status", "lane", "warp", "core", "drain", "flush", "acquire", "extra", "idle", "multi"])
def test_mailbox_false_positive(trace, fault):
    system, sources, sample, _ = trace
    events = list(sample)
    if fault in ("base", "status"):
        for i, event in enumerate(events):
            if event.transfers and (fault == "base" or i == len(events) - 1):
                lane, = event.transfers
                other = replace(lane, address=lane.address - 0x84000 + 0x600)
                events[i] = replace(event, transfers=(other,))
    elif fault == "multi":
        events[0] = replace(events[0], transfers=events[0].transfers * 2)
    elif fault == "idle":
        events.pop()
    elif fault == "drain":
        events[-3] = replace(events[-3], drained=())
    elif fault == "acquire":
        events[-4] = replace(events[-4], acquired=())
    elif fault == "extra":
        events[-3] = replace(events[-3], acquired=("global",))
    elif fault == "flush":
        events[-4] = replace(events[-4], flushed=())
    else:
        events[1] = replace(events[1], **{fault: 1})
    with pytest.raises(ValueError):
        observe(system, *sources, tuple(events))


def test_shared_capacity_is_not_added_to_standalone_storage(trace):
    from merlin.verification.mailbox import packet_bounds

    system, sources, *_ = trace
    stores = system.fabric.receiver_storage()
    assert stores["scratchpad"] == {"bytes": 131072, "standalone_bytes": 262144,
                                    "row_bytes": 16, "rows": 8192, "banks": 4, "shared_with": "smem"}
    assert stores["accumulator"]["bytes"] == 32768
    assert stores["accumulator"]["banks"] == 1
    for change in ({"shared_store": "typo"}, {"private_bytes": (("scratchpad", 256),)},
                   {"private_bytes": (("accumulator", 255),)}, {"private_banks": (("accumulator", 3),)}):
        with pytest.raises(ValueError):
            replace(system, fabric=replace(system.fabric, **change))
    for bad in ([], [True], [[False]], [[1, 0, 0]]):
        with pytest.raises(ValueError):
            packet_bounds(system, sources, bad)


@pytest.mark.parametrize("field,limit", [("core", 2), ("warp", 8), ("lane", 16)])
def test_consistent_but_unavailable_issuer(trace, field, limit):
    system, sources, events, _ = trace
    stream = tuple(replace(e, **{field: limit}) for e in events)
    with pytest.raises(ValueError, match="coordinates"):
        observe(system, *sources, stream)


def test_receiver_geometry_changes_require_rebinding(trace):
    from copy import deepcopy

    from merlin.verification.mailbox import packet_bounds

    system, sources, events, _ = trace
    issuer, receiver = sources
    stale = deepcopy(receiver)
    stale.software["memories"]["scratchpad"].update(row_elements=32, address_unit={"kind": "local_row", "bytes": 32})
    stale.validate()
    assert receiver.isa == stale.isa
    with pytest.raises(ValueError, match="receiver"):
        packet_bounds(system, [issuer, stale], [[1109438587, 5498699059204, 259]])
    with pytest.raises(ValueError, match="receiver"):
        qualify_system(system, [issuer, stale])
    with pytest.raises(ValueError, match="storage geometry"):
        observe(system, issuer, stale, events)


def test_unresolved_settings_and_opaque_commands_cut_dataflow(trace):
    from merlin.verification.mailbox import packet_bounds

    system, sources, *_ = trace

    def check(*rows):
        return packet_bounds(system, sources, list(rows))["status"]

    load = [2142331, 8191 << 16 | 1, 32]
    transfer = [69251195, 4096, (32 << 32) | (4 << 48)]
    launch = [505458811, 0, 1]
    assert check(load) == "no_row_access"
    assert check([2142331, 5, 0]) == "partial"
    assert check([2142331, 513, 0]) == "partial"
    assert check(load, transfer) == "out_of_range"
    assert check(load, launch, transfer) == "partial"
    assert check(launch, load, transfer) == "out_of_range"


@pytest.mark.parametrize("index,field,value", [(4, "rs2", 0), (4, "rs1", 0), (4, "rs2", 1), (-1, "rs1", 0)])
def test_registers_can_explain_the_observed_transfer(trace, index, field, value):
    from merlin.contracts.isa.encoding import decode, encode

    system, sources, events, _ = trace
    modes = sources[0].isa["instructions"]
    name, fields = decode(modes, events[index].word)
    sample = list(events)
    sample[index] = replace(events[index], word=encode(modes, name, fields | {field: value}))
    with pytest.raises(ValueError, match="contradicts"):
        observe(system, *sources, tuple(sample))


def test_port_metadata_cannot_contradict_receiver(trace):
    system, sources, events, _ = trace
    box = system.fabric.mailbox
    port = box.port
    altered = replace(port, stores=tuple((k, n, b // 2, banks) for k, n, b, banks in port.stores))
    assert not altered.matches(sources[1])
    stale = replace(system, fabric=replace(system.fabric, mailbox=replace(box, port=altered)))
    with pytest.raises(ValueError, match="geometry"):
        observe(stale, *sources, events)
    assert not replace(port, headers=tuple((name, 0) for name, _ in port.headers)).matches(sources[1])


def test_one_past_row_is_valid_only_for_an_end(trace):
    from merlin.verification.mailbox import packet_bounds

    system, sources, *_ = trace
    header = 0x7B | 3 << 12 | 1 << 15 | 2 << 20 | 24 << 25
    result = packet_bounds(system, sources, [[header, 8191, 8192], [header, 8192, 8193]])
    assert result["status"] == "out_of_range"
    assert [(e["index"], e["field"], e["maximum"]) for e in result["invalid_row_settings"]] == [
        (1, "a", 8191), (1, "b", 8192)
    ]


def test_idle_poll_alone_cannot_prove_row_visibility(trace):
    from merlin.verification.mailbox import packet_bounds

    system, sources, *_ = trace
    sample = qualify_system(system, sources)["mailbox"]["posted_writes"]
    assert sample["scope"] == "synthetic_bank_trace"
    assert sample["depth"] == sample["covered_depth"] == 2
    assert sample["immediate_use"]["pending_at_use"] == 4
    assert sample["delayed_use"]["pending_at_use"] == 0
    config = [2142331, 1048833, 256]
    transfer = [69251195, 4296015872, 4503668346847232]
    partial = [*transfer[:2], transfer[2] - (1 << 32)]
    for batch in ([config, partial], [config, transfer, transfer]):
        assessment = packet_bounds(system, sources, batch)
        assert assessment["status"] == "within_declared_rows"
        assert assessment["visibility"]["status"] == "unsupported_batch"
        with pytest.raises(ValueError, match="full row moves"):
            packet_bounds(system, sources, batch, write_trace={})
    unknown = replace(system, fabric=replace(system.fabric, posted_writes=None))
    assert packet_bounds(unknown, sources, [config, transfer])["visibility"]["status"] == "unmodeled"
