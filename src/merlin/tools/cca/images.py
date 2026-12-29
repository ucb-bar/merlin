"""Raw word images at the ISA boundary."""
import struct
from pathlib import Path

from merlin.common.digest import sha256_bytes
from .lifting import Program


def load_image(path):
    """Read raw little-endian instructions without a hex-text round trip."""
    path = Path(path)
    return raw_image(path, path.read_bytes())


def raw_image(path, data):
    """Use the same bytes as the simulator when grading a checked image."""
    if not data or len(data) % 4:
        raise ValueError("a raw-le32 image requires nonempty whole instruction words")
    return Program(str(path), sha256_bytes(data), "words", [], {}, [word for word, in struct.iter_unpack("<I", data)])
