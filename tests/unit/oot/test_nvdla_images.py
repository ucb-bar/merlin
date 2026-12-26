"""The checker of NVDLA's device images without the C model: layouts, the entries of abi.json, and the notes about missing waits."""

from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects.builtin import TensorType, f32, i8, i32

from nvdla_fixture import CHECKER, DESIGN, FLUSH, layer, wait

BASE = 1 << 31
MATRIX = [{"axis": 0, "stride": 8}, {"axis": 1, "divide": 8, "stride": 16}, {"axis": 1, "modulo": 8, "stride": 1}]
LINE = {"layout": "strided", "bytes": 16, "terms": [{"axis": 0, "stride": 1}]}


def tensor(shape, output=False, kind=i8, **row):
    return CHECKER.Tensor({"index": 0, "address": BASE, **row}, "entry", [TensorType(kind, shape)], output=output)


def test_a_matrix_is_a_cube_of_atoms():
    x = np.arange(18, dtype=np.int8).reshape(2, 9)
    buffer = tensor([2, 9], layout="strided", bytes=32, terms=MATRIX, fill=-1)
    memory = buffer.to_memory(x.tobytes())
    assert memory.view(np.int8).reshape(2, 2, 8).tolist() == [[[*range(8)], [*range(9, 17)]], [[8] + [-1] * 7, [17] + [-1] * 7]]
    assert buffer.from_memory(memory) == x.tobytes()


def test_an_operand_can_be_wider_and_repeated():
    buffer = tensor([2], layout="strided", bytes=32, bits=16, terms=[{"axis": 0, "stride": 16}], repeat=[{"count": 8, "stride": 2}])
    assert buffer.to_memory(np.array([-3, 5], np.int8).tobytes()).view("<i2").tolist() == [-3] * 8 + [5] * 8


def test_a_bias_is_stored_in_two_halves():
    bias = np.array([-1, 32767, 32768, -32768, -32769, 2147450879, -(1 << 31)], np.int32)
    row = {"layout": "strided", "bytes": 16, "terms": [{"axis": 0, "stride": 2}]}
    low, high = (tensor([7], kind=i32, half=half, **row).to_memory(bias.tobytes()).view("<i2")[:7].astype(int) for half in ("low", "high"))
    assert (low + 65536 * high).tolist() == bias.tolist() and high.tolist() == [0, 0, 1, 0, -1, 32767, -32768]
    with pytest.raises(ValueError, match="half has to say which one"):
        tensor([7], kind=i32, bits=16, **row)
    with pytest.raises(ValueError, match="Only an INT32 input has it"):
        tensor([7], half="low", **row)


def test_a_bias_and_the_scales_of_kernels_are_stored_as_pairs():
    bias, scales = np.array([100000, -7, -(1 << 31), 9], np.int32), np.array([0.2, 0.001, 3e-8, 0], np.float32)
    types, row = [TensorType(i32, [4]), TensorType(f32, [4])], {"address": BASE, "bytes": 32, "layout": "pairs", "index": 0, "scale": 1}
    stored = [CHECKER.Tensor({**row, "part": part}, "entry", types, output=False).to_memory(bias.tobytes(), scales.tobytes())
              for part in ("low", "high")]
    (low, mantissa), (high, power) = (one.view("<i2").reshape(8, 2)[:4].T.astype(float) for one in stored)
    assert np.allclose(mantissa * power / 2**31, scales, rtol=2**-14, atol=2**-32)
    assert np.allclose((low * mantissa / 2**15 + high * 2**15) * power / 2**16, bias * scales.astype(float), rtol=2**-14, atol=0.75)
    with pytest.raises(ValueError, match="only reads them as pairs"):
        CHECKER.Tensor({"index": 1, "address": BASE, **LINE}, "entry", types, output=False)


def test_kernels_have_no_gaps():
    b = np.arange(81, dtype=np.int8).reshape(9, 9)
    memory = tensor([9, 9], layout="kernels", bytes=88, axes=[None, None, 0, 1]).to_memory(b.tobytes())
    assert memory.tolist() == [*b[:8, :8].T.ravel(), *b[8, :8], *b[:, 8], *[0] * 7]


@pytest.mark.parametrize("change,message", (
    ({"address": BASE + 8}, r"inputs\[0\] and outputs\[0\] overlap at 0x80000008"),
    ({"bytes": 8}, r"outputs\[0\]: its last element ends at byte 16, but it has 8 bytes"),
    ({"terms": [{"axis": 0, "modulo": 8, "stride": 1}]}, r"outputs\[0\]: the elements \[0\] and \[8\] both use byte 0"),
    ({"index": 1}, r"outputs\[0\]: the program has no output 1"),
))
def test_a_bad_entry_is_named(change, message):
    types = SimpleNamespace(data=[TensorType(i8, [16])])
    abi = {"schema": CHECKER.SCHEMA, "inputs": [{"index": 0, "address": BASE, **LINE}],
           "outputs": [{"index": 0, "address": BASE + 16, **LINE} | change]}
    with pytest.raises(ValueError, match=message):
        CHECKER.buffers(abi, SimpleNamespace(inputs=types, outputs=types))


def relu(group, x, y):
    """One line of four atoms."""
    pitch = {name: 32 for name in ("x_line", "x.pitch", "y_line", "y.pitch")}
    return layer("relu", {"x": "int8", "zero": "int8", "y": "int8"}, sdp_group=group, sdp_rdma_group=group, row=1, column=4, channel=8,
                 x=BASE + x, y=BASE + y, **pitch)


@pytest.mark.parametrize("requests,note", (
    ([relu(0, 0, 64), wait(0), relu(1, 64, 128), wait(1), relu(0, 128, 192), wait(0)], None),
    ([relu(0, 0, 64), relu(1, 0, 128), wait(1), wait(0)], None),
    ([relu(0, 0, 64)], "the image ends while the SDP layer launched by word"),
    ([relu(0, 0, 64), relu(1, 64, 128), wait(0), wait(1)], "reads its input at 0x80000040"),
    ([relu(0, 0, 64), relu(1, 0, 128), relu(0, 0, 192), wait(1), wait(0)], "writes to a register group that may still be at work"),
    ([relu(0, 0, 64), wait(0, clear=False), relu(1, 0, 128), wait(1), relu(0, 0, 192), wait(0)], "the bit is still 1"),
))
def test_a_missing_wait_is_noted(requests, note):
    found = CHECKER.follow(DESIGN, [*FLUSH, *sum(requests, [])])
    found.end()
    assert found.notes == [] if note is None else note in found.notes[0]
