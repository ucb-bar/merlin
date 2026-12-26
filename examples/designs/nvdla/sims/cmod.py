"""What programs for the C model of nv_small share: the trace that cmod_player.cpp plays, and the layouts of weights, biases and scales."""

import struct

import numpy as np

ATOM = 8


def kernels(values):
    """Weights [lines, columns, channels, kernels] in groups of eight kernels, without gaps."""
    parts = [values[:, :, c:c + ATOM, first:first + ATOM].transpose(0, 1, 3, 2).tobytes()
             for first in range(0, values.shape[3], ATOM) for c in range(0, values.shape[2], ATOM)]
    return b"".join(parts).ljust(-(-values.size // ATOM) * ATOM, b"\0")


def pairs(bias, scale):
    """The bias and the scale of each kernel as the two arrays of INT16 that a layer with a scale for each kernel reads: (low, mantissa) and
    (high, power). isa_operations.py says what they are."""
    bias, scale = np.asarray(bias, np.int64), np.asarray(scale, float)
    mantissas = np.rint(scale[:, None] * 2.0 ** (31 - np.arange(15)))
    if not (np.all(scale >= 0) and np.all(mantissas[:, -1] <= 32767)):
        raise ValueError(f"a scale for each kernel is from 0 to {32767 / 2**17}, but there are scales from {scale.min()} to {scale.max()}")
    place = (mantissas <= 32767).argmax(1)
    mantissa = mantissas[np.arange(len(scale)), place]
    high = np.clip(np.rint(bias * mantissa / 2**30), -32768, 32767)
    low = np.clip(np.rint(bias - high * 2**30 / np.maximum(mantissa, 1)), -32768, 32767)
    return [np.stack(pair, 1).astype("<i2") for pair in ((low, mantissa), (high, 1 << place))]


class Trace:
    """The trace.bin commands that cmod_player.cpp reads."""

    def __init__(self):
        self.data = bytearray()

    def load(self, address, image):
        self.data += struct.pack("<BII", 5, address, len(image)) + image

    def request(self, word):
        """One CSB request. The host repeats a read until all the bits that it carries are 1."""
        address, bits = word & 0xFFFF, word >> 16 & 0xFFFFFFFF
        self.data += struct.pack("<BII", 2, address, bits) if word >> 48 & 1 else struct.pack("<BIII", 3, address, bits, bits)

    def dump(self, address, size, path, expected=None):
        """Write memory to a file. The player also says how many bytes differ from the expected ones."""
        path = str(path).encode()
        self.data += struct.pack("<BII", 4, address, size) + (expected or bytes(size)) + struct.pack("<I", len(path)) + path

    def end(self):
        return bytes(self.data) + b"\xff"
