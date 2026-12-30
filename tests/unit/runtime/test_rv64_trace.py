from tests.assertions import raises

from merlin.runtime.rv64_trace import Command, Pointer, trace_words


def _code(*words):
    return b"".join(word.to_bytes(4, "little") for word in words)


def _gemmini(word):
    return word & 127 == 0x7B


def test_raw_rv64_trace_tracks_dma_pointer_and_signed_constant():
    addi_a3_a0 = (10 << 15) | (13 << 7) | 0x13
    addi_a4_minus_one = (0xFFF << 20) | (14 << 7) | 0x13
    mvin = (2 << 25) | (14 << 20) | (13 << 15) | (3 << 12) | 0x7B
    code = _code(addi_a3_a0, addi_a4_minus_one, mvin, 0x0FF0000F, 0x8067)
    assert trace_words(code, 1, is_command=_gemmini) == [
        Command((2 << 25) | (3 << 12) | 0x7B, Pointer(0), (1 << 64) - 1), None,
    ]
    with raises(ValueError, contains="pointer"):
        trace_words(_code(addi_a3_a0 | (1 << 20), 0x8067), 1, is_command=_gemmini)
    with raises(ValueError, contains="protected ABI register"):
        trace_words(_code(0x00000113, 0x8067), 1, is_command=_gemmini)
    with raises(ValueError, contains="return precedes"):
        trace_words(_code(0x8067, 0x8067), 1, is_command=_gemmini)
