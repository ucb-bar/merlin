"""A two-stage 64-bit packet machine with a 16-bit address table and five arithmetic lanes."""

from pathlib import Path

import pytest

from merlin.contracts.applications import Capture, pending_accuracy, workloads
from merlin.contracts.architecture import Compute, PacketArchitecture, Storage
from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.components import System
from merlin.contracts.hardware.configuration import configuration_record
from merlin.contracts.indexed import Axis, Equation, Tensor
from merlin.contracts.io import load_design, write_design
from merlin.contracts.isa.fields import bits, packed
from merlin.contracts.isa.microcode import AddressProgram, AddressTable, Broadcast
from merlin.contracts.isa.packets import InstructionCatalog, Packet, PacketPort
from merlin.contracts.isa.pipeline import Pipeline, Queue, TileDMA
from merlin.contracts.kernels import Kernel, Writeback
from merlin.contracts.model import Design, assemble
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.programming import Memory
from merlin.testgen.qualification.systems import qualify_component
from merlin.testgen.support.writeback import probe_updates


def subtractor(endianness):
    flags = packed("from_left", "from_right", "to_left", "to_right", width=1, offset=3)
    move = (
        *flags,
        *packed(
            offset=7, kind=2, offset_words=8, buf=8, num=6, height=6, pitch=6, north=2, south=2, west=2, east=2
        ),
    )
    work = (*flags, *packed(offset=7, start=6, stop=6, count=3, aa=3, bb=3, zero_after=1, constant=1, q=8))
    layout = PacketPort(
        64,
        endianness,
        bits("op", 2, 0),
        (
            Packet("COPY_IN", 6, move),
            Packet("DIFFERENCE", 3, work),
            Packet("COPY_OUT", 5, move),
            Packet("SYNC", 7, flags),
        ),
    )
    ingress, calculate = Queue("stage_a"), Queue("stage_b")
    pipe = Pipeline(
        engines=(ingress.name, calculate.name),
        waits=("from_left", "from_right"),
        signals=("to_left", "to_right"),
        dma=TileDMA(
            "offset_words", "buf", "num", "height", "pitch", endianness, ("north", "south", "west", "east")
        ),
        routes=(
            ingress.read("COPY_IN", "pairs", select=("kind", 1), layout="linear"),
            ingress.read("COPY_IN", "vectors", select=("kind", 3)),
            calculate.execute("DIFFERENCE"),
            calculate.write("COPY_OUT", "sink", select=("kind", 2)),
            ingress.complete("SYNC"),
        ),
        token_depth=1,
        queue_depth=1,
    )
    table = AddressTable.packed(16, endianness, x=8, y=8)
    address = AddressProgram(
        "pairs",
        table,
        "start",
        "stop",
        loops=(("count", ("aa", "bb")),),
        operands=("y", "x"),
        broadcast=Broadcast("y", "constant", "q", 8, True, False),
    )
    t = Axis("lane", 5)
    a, b, r = [Tensor(k, (5,), "int32") for k in ("left", "previous", "answer")]
    eq = Equation(r[t], a[t] - b[t], "wrap")
    op = Kernel(
        "difference",
        eq,
        "DIFFERENCE",
        ("vectors", "vectors"),
        "vectors",
        Writeback("zero_after", "sink", 16, False),
        address,
    )
    memories = (
        Memory("pairs", 512, 2, 1, "short", banks=1),
        Memory("vectors", 5120, 20, 5, "wide", banks=1),
        Memory("sink", 2560, 10, 5, "short", banks=1),
    )

    class GaleISA(InstructionCatalog):
        port = layout
        pipeline = pipe

    class GaleSoftware(PacketArchitecture):
        name = "gale"

        def storage(self):
            return Storage(memories)

        def compute(self):
            return Compute(indexed=(op,))

    isa = GaleISA()
    idle = {flag.name: 0 for flag in flags}
    assert isa.dependencies(layout.pack("SYNC", idle)).engine == "stage_a"
    with pytest.raises(ValueError, match="outside pipeline"):
        isa.dependencies(layout.pack("SYNC", {**idle, "from_left": 1}))
    sw = GaleSoftware(None, isa).device
    d = assemble(
        config=configuration_record("gale", parameters={"lanes": 5}, xlen=32, unresolved=()),
        instructions=isa.build(),
        software=sw,
        unresolved=(),
        numerics=numerical_contract("gale", formats={"wide": signed(32), "short": signed(16)}, unresolved=()),
        application=workloads("gale", probes=Capture.standard(), acceptance=pending_accuracy(), unresolved=()),
    )
    return Design(d["sw"], d["nums"], d["isa"], d["app"], {}, d["config"])


@pytest.mark.parametrize("order", ["big", "little"])
def test_independent_packet_system(tmp_path, order):
    design = load_design(write_design(subtractor(order), tmp_path / "spec"))
    unit = System.single(design, "arithmetic").component("arithmetic")
    evidence = qualify_component(unit, [design])
    row = evidence["packets"]["difference"]
    assert row["packet_execution"]["cases"] == 4
    assert row["packet_execution"]["status"] == "checked_cpu"
    assert all(len(r["refusals"]) == 6 for r in row["packet_checks"])
    # The independent machine uses the destination as the second operand.
    # With no clear, two applications of x - state must recover the original state.
    ((saved, archive),) = probe_updates(design)
    assert row == saved
    for i, fields in enumerate(saved["cases"]):
        expected = archive["arg1"] * (1 - fields["zero_after"])
        assert (expected == archive[f"state{i}"]).all()
        assert (expected == archive[f"readout{i}"]).all()
        assert int.from_bytes(archive[f"stream{i}"][-1].tobytes(), order) & 7 == 7
    with pytest.raises(ValueError, match="no matching component"):
        qualify_component(unit, [subtractor("big" if order == "little" else "little")])


def test_system_uses_the_same_packet_probes_as_the_bank():
    sources = []
    (system,), _ = load_systems(Path("examples/designs/vta/spec"), components=sources)
    (unit,) = system.cores[0].components
    report = qualify_component(unit, sources)["packets"]
    assert len(report) == 5
    checks = [check for row in report.values() for check in row["packet_checks"]]
    assert len(checks) == 10 and sum(len(r["parents"]) for r in checks) == 54
    assert all(len(r["refusals"]) == 7 for r in checks)
    assert len({r["stream_sha256"] for r in checks}) == 10
