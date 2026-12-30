"""Controller streams depend on the declared wires and decoded roles."""

from types import SimpleNamespace

import pytest

from merlin.contracts.isa.command_binding import Layout
from merlin.tools.circt.controller import _harness, _inputs, decode

PINS = dict(input="send", output="receive", clock="tick", reset="clear", busy="active",
            selector=["op", 8, 3], payload={"left": "x", "right": "y"})


def test_renamed_stream_and_unresolved_refusals():
    assert "m.send_op" in _harness(PINS) and "m.receive_y" in _harness(PINS)
    with pytest.raises(ValueError, match="identifier"):
        _harness(PINS | {"clock": "a b"})
    operands = {"left": {"value": 6}, "right": {"value": 7}}
    record = dict(status=dict(reason="returned from the entry", assumptions=[], truncated=False, commands=1),
                  events=[dict(pc=64, operands=operands)], sites=[dict(pc=64, word="0x0520")])
    assert _inputs(record, PINS) == [[5, 6, 7]]
    with pytest.raises(ValueError, match="complete"):
        _inputs({**record, "status": {**record["status"], "external_calls": {"helper": 1}}}, PINS)
    with pytest.raises(ValueError, match="ambiguous"):
        _inputs({**record, "sites": record["sites"] * 2}, PINS)
    operands["left"]["value"] = None
    with pytest.raises(ValueError, match="payload"):
        _inputs(record, PINS)
    record["status"]["truncated"] = True
    with pytest.raises(ValueError, match="complete"):
        _inputs(record, PINS)


def test_selector_collisions_never_guess_a_form():
    target = SimpleNamespace(patterns=[SimpleNamespace(name="transfer", match=0x0520, mask=0xfff)],
                             layouts={"transfer": Layout()}, constants={}, roles={"transfer": "load"},
                             memory_reads={}, memory_writes={}, effects={})
    event, = decode(target, PINS, [[3, 5, 6, 7]])
    assert event["command"] == "transfer" and "unknown" in event["effects"]
    target.patterns.append(SimpleNamespace(name="other", match=0x0511, mask=0xfff))
    with pytest.raises(ValueError, match="uniquely"):
        decode(target, PINS, [[3, 5, 6, 7]])


def test_missing_word_cannot_select_a_payload_form():
    target = SimpleNamespace(patterns=[SimpleNamespace(name="copy", match=0x0500, mask=0x700)],
                             layouts={"copy": Layout(forms=(("short", ("word", 0, 1, 0)),))})
    with pytest.raises(ValueError, match="instruction fields"):
        decode(target, PINS, [[3, 5, 6, 7]])
    target.layouts["copy"] = Layout(forms=(("short", ("left", 0, 1, 1)),))
    with pytest.raises(ValueError, match="declared form"):
        decode(target, PINS, [[3, 5, 6, 7]])


def test_renamed_backpressure_ports_and_missing_counter():
    service = _harness(PINS | {"completions": {"retired": "inflight"}}, "Walker", 5)
    assert "m.retired" in service and "Walker__DOT__inflight" in service
    with pytest.raises(ValueError, match="occupancy"):
        _harness(PINS, "Walker", 1)
    with pytest.raises(ValueError, match="two completion"):
        _harness(PINS | {"completions": {"a": "used", "b": "used"}}, "Walker", 2)


def test_arbitration_is_separate_from_payloads_and_tick_numbers():
    from merlin.tools.circt.controller import stream_identity

    stream = stream_identity([[4, 1, 2], [5, 3, 4], [6, 1, 2]])
    assert stream == stream_identity([[41, 1, 2], [52, 3, 4], [63, 1, 2]])
    reordered = stream_identity([[4, 3, 4], [5, 1, 2], [6, 1, 2]])
    assert stream["multiset_sha256"] == reordered["multiset_sha256"]
    assert stream["order_sha256"] != reordered["order_sha256"]
    assert stream["multiset_sha256"] != stream_identity([[4, 1, 2], [5, 3, 4]])["multiset_sha256"]
    with pytest.raises(ValueError, match="ready period"):
        _harness(PINS, ready_period=0)


def test_sampled_pressure_verifies_transfers_and_queue_service(tmp_path):
    from merlin.tools.circt.pressure import summarize

    path = tmp_path / "handshakes.txt"
    args = dict(inputs=1, outputs=[[4, 10]], credits=[dict(tick=5, port="return_slot", occupancy=1)],
                ports=["return_slot"], period=2, ready_period=2)
    text = ("3 1 1 1 0 1 0\n4 0 1 1 1 1 0\n5 0 0 0 0 1 1\n"
            "6 0 1 0 1 0 0\n7 0 1 0 0 0 0\n8 0 1 0 1 0 0\n9 0 1 0 0 0 0\n")
    path.write_text(text)
    report = summarize(path, **args)
    assert report["input_blocked_ticks"] == 0 and report["output_blocked_ticks"] == 1
    queue = report["queues"]["return_slot"]
    assert queue["entry_ticks"] == queue["peak"] == queue["after_last_output"] == 1
    with pytest.raises(ValueError, match="completion"):
        summarize(path, **dict(args, credits=[]))
    with pytest.raises(ValueError, match="transfer"):
        summarize(path, **dict(args, outputs=[[3, 10]]))
    path.write_text(text.split("9 0")[0])
    with pytest.raises(ValueError, match="drain"):
        summarize(path, **args)
