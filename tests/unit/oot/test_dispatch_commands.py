"""One checker of executed dispatches for every design: the same rules on a unit with numbered registers and slots."""

import pytest
from tests.unit.verification.test_command_stream import DESIGNS, atlas

from merlin.oot.grading import dispatch_commands
from merlin.verification.command_stream import Refuted


def run(stream, io, **contract):
    lhs, weights, output = io
    port = lambda t, element: {"element": element, "shape": t["shape"]}  # noqa: E731
    row = {"inputs": [port(lhs, "i8"), port(weights, "i8")], "outputs": [port(output, "bf16")]}
    contract = {"mapping": "mxu1_matmul", "window": None, "retained_port": None,
                "readouts": [{"scale": None, "relu": False}], **contract}
    return dispatch_commands.check(DESIGNS["atlas"], row, contract, [t["address"] for t in io], [*stream, (0, None, {})])


def test_another_design_needs_no_other_checker():
    stream, io = atlas(64)
    counts = run(stream, io)
    assert (counts["computes"], counts["stores"], counts["fences"]) == (2, 64, 1)
    with pytest.raises(ValueError, match="do not cover"):
        run(stream[:-1], io)
    with pytest.raises(ValueError, match="needs compute"):
        run([c for c in stream if "VMATMUL" not in c[1]][:-64], io)
    with pytest.raises(ValueError, match="served several results"):
        run(stream, io, retained_port=1)
    with pytest.raises(Refuted, match="outside the admitted input buffers"):
        run(stream, (dict(io[0], shape=[32, 32]), *io[1:]))
    with pytest.raises(Refuted, match="load has no input overlap"):
        run(stream, (dict(io[0], address=io[0]["address"] + (1 << 24)), *io[1:]))


def test_a_store_needs_a_computed_result_of_the_right_row():
    stream, io = atlas(32)
    with pytest.raises(Refuted, match="without a computed result"):
        run([c for c in stream if "VMATMUL" not in c[1]], io)
    assert run(stream, io, result_lhs_ports=[0])["stores"] == 64
    swapped = [(at, name, {**f, "host_address_register": f["host_address_register"] ^ 64} if name == "DMA_STORE_ANY" else f)
               for at, name, f in stream]
    with pytest.raises(Refuted, match="wrong input row"):
        run(swapped, io, result_lhs_ports=[0])
