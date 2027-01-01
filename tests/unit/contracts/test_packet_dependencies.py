import struct

import pytest

from examples.designs.vta.spec.isa import VtaISA
from examples.designs.vta.spec.isa_encoding import VtaEncoding
from merlin.contracts.hardware.channels import Channel, ChannelTrace, Handshake
from merlin.contracts.isa.encoding import ReservedBitsError
from merlin.contracts.isa.fields import bits, packed
from merlin.contracts.isa.packets import Packet, PacketPort


def test_packet_domain_and_framing() -> None:
    port = PacketPort(16, "big", bits("tag", 15, 12), (Packet("copy", 9, (bits("n", 7, 0, minimum=1),)),))
    assert port.pack("copy", {"n": 4}) == b"\x90\x04"
    with pytest.raises(ReservedBitsError):
        port.unpack(b"\x91\x04")
    with pytest.raises(ValueError, match="bounds"):
        port.unpack(b"\x90\x00")
    for raw in (b"\x90", bytes(3)):
        with pytest.raises(ValueError, match="exactly one"):
            port.unpack(raw)
    with pytest.raises(ValueError, match="ambiguous"):
        PacketPort(8, "little", bits("op", 1, 0), (Packet("a", 0), Packet("b", 0)))


def test_word_packing_moves_only_fields_that_cross_the_boundary() -> None:
    fields = packed(offset=2, word_bits=8, source=3, length=4, count=4)
    port = PacketPort(16, "big", bits("op", 1, 0), (Packet("fill", 2, fields, ignored="padding"),))
    values = {"source": 3, "length": 9, "count": 8}
    assert port.pack("fill", values) == b"\x89\x0e"
    assert port.unpack(b"\x89\xee") == ("fill", values)
    even = bits(width=4, step=2, maximum=10)
    sizes = packed(offset=2, word_bits=8, source=3, length=even, count=even)
    assert sizes[1:] == (bits("length", 11, 8, step=2, maximum=10), bits("count", 15, 12, step=2, maximum=10))
    with pytest.raises(ValueError, match="word size"):
        packed(word_bits=8, length=9)
    with pytest.raises(ValueError, match="packed field"):
        packed(length=bits(11, 8))


def test_vta_memory_packet_and_dependencies() -> None:
    # Independent host layout with nonzero high padding extents.
    raw = struct.pack("<QHHHH", (31337 << 26) | (101 << 10) | (2 << 7) | 64, 17, 23, 37, 0xFEDC)
    assert raw == bytes.fromhex("409501a4e9010000110017002500dcfe")
    name, fields = VtaEncoding.port.unpack(raw)
    assert name == "LOAD"
    assert fields == {"memory": 2, "sram": 101, "dram": 31337, "rows": 17, "columns": 23, "stride": 37,
                          "top": 12, "bottom": 13, "left": 14, "right": 15, "pop_prev": 0, "push_prev": 0, "pop_next": 0, "push_next": 1}
    assert VtaEncoding.port.pack(name, fields) == raw
    trace = VtaISA.trace()
    trace.issue("x", VtaISA.dependencies(raw))
    product = VtaISA.dependencies((2 | 8 | 64 | 1 << 127).to_bytes(16, "little"))
    with pytest.raises(ValueError, match="completion"):
        trace.issue("y", product)
    trace.retire("x")
    assert trace.issue("y", product) == ("x",)
    trace.retire("y")
    assert trace.issue("z", VtaISA.dependencies((1 | 8).to_bytes(16, "little"))) == ("y",)
    trace.retire("z")
    trace.finish()
    assert VtaISA.dependencies((3 << 7).to_bytes(16, "little")).engine == "compute"
    with pytest.raises(ValueError, match="outside pipeline"):
        VtaISA.dependencies((1 | 64).to_bytes(16, "little"))


def test_atomic_multi_channel_issue_and_backpressure() -> None:
    trace = ChannelTrace(Channel("a", "c", 1), Channel("b", "c", 1))
    trace.issue("first", Handshake("a", signals=("c",)))
    trace.retire("first")
    trace.issue("second", Handshake("a", signals=("c",)))
    with pytest.raises(ValueError, match="full"):
        trace.retire("second")
    consume = Handshake("c", waits=("a", "b"))
    with pytest.raises(ValueError, match="waiting"):
        trace.issue("both", consume)
    trace.issue("other", Handshake("b", signals=("c",)))
    trace.retire("other")
    assert trace.issue("both", consume) == ("first", "other")
    trace.retire("both")
    trace.retire("second")
    with pytest.raises(ValueError, match="unconsumed"):
        trace.finish()
    assert trace.issue("last", Handshake("c", waits=("a",))) == ("second",)
    trace.retire("last")
    trace.finish()


def product_rows(packet: bytes, table: bytes):
    from merlin.contracts import load_design
    from merlin.contracts.kernels import kernels
    from merlin.testgen.qualification.writeback import packet_rows

    design = load_design("examples/designs/vta/spec")
    kernel, = (k for k in kernels(design) if k.instruction == "GEMM")
    return packet_rows(design, kernel, packet, table)[1]


def test_pinned_header_bitfields_and_nested_table() -> None:

    # GCC, include/vta/hw_spec.h at apache/tvm-vta d4a15f62, sim config.
    gemm = bytes.fromhex("4a01600010000400645000322880a507")
    alu = bytes.fromhex("0400200008000200000000000080f9ff")
    for raw in (gemm, alu):
        assert VtaEncoding.port.pack(*VtaEncoding.port.unpack(raw)) == raw
    assert VtaEncoding.port.unpack(alu)[1]["immediate_bits"] == (-7 & 0xFFFF)
    table = bytes(4) + bytes.fromhex("0110c000") + bytes(4)
    assert list(product_rows(gemm, table)) == [
        (1, 2, 3), (0, 0, 0), (11, 22, 33), (10, 20, 30),
        (101, 202, 603), (100, 200, 600), (111, 222, 633), (110, 220, 630),
    ]
    with pytest.raises(ValueError, match="range"):
        list(product_rows(gemm, table[:-4]))
    with pytest.raises(ValueError, match="outside"):
        list(product_rows(gemm, bytes.fromhex("ff" * 12)))


def test_table_rejects_excessive_expansion_before_iteration() -> None:
    from merlin.contracts.isa.microcode import AddressTable, Repeat

    table = AddressTable(8, "big", (bits("read", 7, 4), bits("write", 3, 0)))
    assert list(table.walk(b"\x91", 0, 1, Repeat(2, (-1, 2)))) == [(9, 1), (8, 3)]
    with pytest.raises(ValueError, match="budget"):
        next(table.walk(b"\x12", 0, 1, Repeat(1 << 40, (0, 0))))


def _difference():
    from merlin.contracts.indexed import Axis, Tensor
    from merlin.contracts.isa.microcode import AddressTable

    lane = Axis("lane", 3)
    sink, left = (Tensor(name, (3,), "int32") for name in ("sink", "left"))
    equation = Tensor("out", (3,), "int32")[lane].write(sink[lane] - left[lane], "wrap")
    return equation, AddressTable.packed(16, "big", sink=8, left=8)


def _trace(body, table):
    from merlin.contracts.kernels import Kernel, Writeback

    return Kernel.microcoded("difference", "SUB", table, body, Writeback(None, "bytes", 8, False))


def test_traced_loops_visit_the_same_tiles_as_plain_python_loops() -> None:
    from merlin.contracts.isa.microcode import temporal

    equation, table = _difference()

    def nested(first, second):
        def body(packet, uops, sums):
            for i in temporal(getattr(packet, first)):
                for j in temporal(getattr(packet, second)):
                    step = {first: i, second: j}
                    for uop in temporal(uops[packet.start:packet.stop]):
                        sink = uop.sink + step["m"] * packet.sink_m + step["n"] * packet.sink_n
                        y = sums.load(packet.left_n * step["n"] + uop.left + step["m"] * packet.left_m)
                        sums.store(sink, equation(sums.load(sink), y))
        return body

    image = bytes((1, 2, 7, 9, 4, 5))
    fields = {"m": 2, "n": 3, "start": 1, "stop": 3, "sink_m": 10, "sink_n": 1, "left_m": 20, "left_n": 3}
    rows = [(9, 7), (5, 4)]  # big-endian words hold the low field, sink, in their second byte
    expected = {
        ("m", "n"): [(a + 10 * m + n, b + 20 * m + 3 * n) for m in range(2) for n in range(3) for a, b in rows],
        ("n", "m"): [(a + 10 * m + n, b + 20 * m + 3 * n) for n in range(3) for m in range(2) for a, b in rows],
    }
    assert expected["m", "n"] != expected["n", "m"]
    for order, visits in expected.items():
        kernel = _trace(nested(*order), table)
        assert (kernel.inputs, kernel.output, kernel.program.memory) == (("sums", "sums"), "sums", "uops")
        assert list(kernel.program.walk(fields, image)) == visits


@pytest.mark.parametrize(("change", "message"), [
    ("no stride", "one stride for each loop"), ("two columns", "one stride for each loop"), ("constant", "one stride for each loop"),
    ("outside", "one stride for each loop"), ("source written", "writes the first address column"),
    ("other memory", "writes the first address column"), ("operand repeated", "one loaded operand for each"),
    ("unused load", "one loaded operand for each"), ("destination immediate", "writes the first address column"),
    ("operand missing", "expected 2 operands"), ("written twice", "expected one tile update"),
    ("late loop", "enclose one micro-op loop"), ("second uop loop", "enclose one micro-op loop"),
    ("step", "ascending"), ("no end", "a begin to an end"), ("nothing", "expected one tile update"),
])
def test_loops_that_do_not_describe_one_update_are_refused(change: str, message: str) -> None:
    from merlin.contracts.isa.microcode import temporal

    equation, table = _difference()

    def body(packet, uops, sums, other):
        for i in temporal(packet.m):
            for uop in temporal(uops[packet.start:None if change == "no end" else packet.stop:2 if change == "step" else None]):
                if change == "late loop":
                    next(temporal(packet.n))
                sink = uop.sink if change == "no stride" else uop.sink + i * packet.sink_m
                left = uop.left + i * packet.left_m
                x = sums.load(sink)
                y = sums.load(left + {"two columns": uop.sink, "constant": 1}[change]
                              if change in ("two columns", "constant") else left)
                if change == "nothing":
                    continue
                if change == "unused load":
                    other.load(left)
                if change == "destination immediate":
                    x = x.or_immediate(packet.a, when=packet.b, bits=8, signed=True, reads_row=True)
                operands = {"operand missing": (x,), "operand repeated": (x, x)}.get(change, (x, y))
                memory = other if change == "other memory" else sums
                memory.store(left if change == "source written" else sink, equation(*operands))
                if change == "written twice":
                    sums.store(sink, equation(x, y))
            if change == "second uop loop":
                next(temporal(uops[packet.start:packet.stop]))
        if change == "outside":
            sums.load(uop.sink + i * packet.sink_m)

    with pytest.raises(ValueError, match=message):
        _trace(body, table)


def test_loops_run_only_inside_a_packet_body() -> None:
    from merlin.contracts.formulas import Symbols
    from merlin.contracts.isa.microcode import temporal

    with pytest.raises(ValueError, match="of a packet"):
        next(temporal(Symbols().count))


def test_ordered_updates_and_reset_readout() -> None:
    from dataclasses import replace

    import numpy as np

    from merlin.contracts import load_design
    from merlin.contracts.kernels import kernels
    from merlin.testgen.qualification.writeback import replay_updates

    kernel, = (k for k in kernels(load_design("examples/designs/vta/spec")) if k.instruction == "GEMM")
    port = VtaEncoding.port
    _, fields = port.unpack((2).to_bytes(16, "little"))
    fields.update(outer=1, inner=1, end=2)
    # Two micro-ops update the same destination with distinct input rows.
    table = struct.pack("<II", 0, 1 << 11)
    x = np.arange(16, dtype=np.int8).reshape(1, 16)
    w = np.arange(-128, 128, dtype=np.int8).reshape(16, 16)
    seed = np.full((1, 16), 2**31 - 3, np.int32)
    packet = port.pack("GEMM", fields)
    steps = list(product_rows(packet, table))
    assert steps == [(0, 0, 0), (0, 1, 0)]
    state, output = replay_updates(kernel, fields, steps, {0: x, 1: x + 1}, {0: w}, {0: seed})
    expected = seed.astype(np.int64) + (2 * x.astype(np.int64) + 1) @ w.T
    np.testing.assert_array_equal(state[0], expected.astype(np.int32))
    np.testing.assert_array_equal(output[0], expected.astype(np.int8))
    assert np.all(seed == 2**31 - 3)

    fields.update(reset=1, end=1)
    steps = list(product_rows(port.pack("GEMM", fields), table))
    data = ({0: np.ones_like(x)}, {0: np.ones_like(w)}, {0: np.full_like(seed, 5)})
    state, output = replay_updates(kernel, fields, steps, *data)
    assert not state[0].any() and np.all(output[0] == 21)
    other = replace(kernel, writeback=replace(kernel.writeback, before_clear=False))
    assert not replay_updates(other, fields, steps, *data)[1][0].any()
    with pytest.raises(ValueError, match="initial"):
        replay_updates(kernel, fields, steps, *data[:2], {})
    with pytest.raises(ValueError, match="one-bit"):
        replay_updates(kernel, {}, steps, *data)


def test_packet_kernel_rejects_inconsistent_bindings() -> None:
    from merlin.contracts import load_design

    spec = load_design("examples/designs/vta/spec")
    update = spec.software["indexed"]["tile_update"]
    update["program"]["loops"][0][1][0] = "unknown_pitch"
    with pytest.raises(ValueError, match="packet fields"):
        spec.validate()
    with pytest.raises(ValueError, match="does not select"):
        list(product_rows(bytes(16), bytes(4)))
    with pytest.raises(ValueError, match="exceeds local capacity"):
        list(product_rows((2).to_bytes(16, "little"), bytes(32772)))


def test_selector_contracts_are_disjoint_and_visible():
    from merlin.contracts import load_design
    from merlin.contracts.assembly import Assembly
    from merlin.contracts.isa.semantics import describe

    design = load_design("examples/designs/vta/spec")
    variants = Assembly("examples.designs.vta.spec").architecture()["effects"]["ALU"]["variants"]
    candidates = describe(design)["ALU"]["numerical_candidates"]
    expected = {"minimum": 0, "maximum": 1, "add": 2, "signed_shift": 3}
    assert set(variants) == set(expected)
    assert {r["mapping"]: r["select"] for r in candidates} == {
        name: ["function", code] for name, code in expected.items()
    }
    for name, code in expected.items():
        assert variants[name]["program"]["select"] == ["function", code]
        assert variants[name]["writeback"]["clear"] is None

    program = design.software["indexed"]["minimum"]["program"]
    for selector, reason in ((1, "overlapping"), (8, "exceeds")):
        program["select"][1] = selector
        with pytest.raises(ValueError, match=reason):
            design.validate()
    program["select"][1] = 0
    program["broadcast"]["bits"] = 15
    with pytest.raises(ValueError, match="broadcast"):
        design.validate()


def test_aliases_and_literal_source_access():
    from dataclasses import replace

    import numpy as np

    from merlin.contracts import load_design
    from merlin.contracts.kernels import kernels
    from merlin.testgen.qualification.writeback import replay_updates

    kernel, = (k for k in kernels(load_design("examples/designs/vta/spec")) if k.name == "add")
    a = np.ones((1, 16), dtype=np.int32)
    fields = {"function": 2, "use_immediate": 0}
    with pytest.raises(ValueError, match="inconsistent initial"):
        replay_updates(kernel, fields, [(0, 0)], {0: a}, {0: a * 5})
    state, _ = replay_updates(kernel, fields, [(0, 0), (0, 0)], {0: a}, {})
    assert np.all(state[0] == 4)
    fields.update(use_immediate=1, immediate_bits=0x8000)
    with pytest.raises(ValueError, match="missing local tile"):
        replay_updates(kernel, fields, [(0, 1)], {0: a}, {})

    # A port that genuinely bypasses the second read needs no source data.
    literal = replace(kernel.program.broadcast, reads_row=False)
    bypass = replace(kernel, program=replace(kernel.program, broadcast=literal))
    state, _ = replay_updates(bypass, fields, [(0, 1)], {0: a}, {})
    assert np.all(state[0] == 1 - 32768)
    for key, value in (("function", 3), ("use_immediate", 2), ("immediate_bits", 65536)):
        with pytest.raises(ValueError, match="select|broadcast"):
            replay_updates(kernel, {**fields, key: value}, [(0, 1)], {0: a}, {})
