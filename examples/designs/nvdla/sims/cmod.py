"""What programs for the C model of nv_small share: the trace that cmod_player.cpp plays, and the layout of the weights."""

import struct

ATOM = 8


def kernels(values):
    """Weights [lines, columns, channels, kernels] in groups of eight kernels, without gaps."""
    parts = [values[:, :, c:c + ATOM, first:first + ATOM].transpose(0, 1, 3, 2).tobytes()
             for first in range(0, values.shape[3], ATOM) for c in range(0, values.shape[2], ATOM)]
    return b"".join(parts).ljust(-(-values.size // ATOM) * ATOM, b"\0")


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
