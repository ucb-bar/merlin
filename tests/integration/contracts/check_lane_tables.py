"""Run with atlas-torchao eea3fae's src on PYTHONPATH and its reference pins initialized."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from chip.chip_ops import unary_table

from merlin.contracts import load_design
from merlin.contracts.numerics.elementwise import reference_table


# SHA-256 of the little-endian wordwise XOR of Penguin 6184baa and atlas-torchao eea3fae.
# Atlas-torchao differs from the Penguin tables only for VSIN and VCOS, starting at |x| = 65536.
DIFFERENCES = {
    "sin": "edb6d2b32be4f6cc090f813dcf49bde17b9b5130a7f4e503346ae68657eecf1e",
    "cos": "493e9f51b8c7720a53d410f7e90b5e1669e979c3d7d2087c6342479100ed5b4a",
}


def main():
    design = load_design(Path(__file__).parents[3] / "examples/designs/atlas/spec")
    for name, row in design.numerics["elementwise"].items():
        if row["rounding"] == "table":
            op = "rcp" if name == "reciprocal" else name
            actual = np.frombuffer(reference_table(row), dtype="<u2")
            expected = unary_table(op).numpy().astype("<u2")
            delta = np.bitwise_xor(actual, expected).astype("<u2")
            digest = sha256(delta.tobytes()).hexdigest() if delta.any() else None
            if digest != DIFFERENCES.get(name):
                raise ValueError(f"{name} has unexpected differences from atlas-torchao")
            print(name, len(actual), row["sha256"], np.count_nonzero(delta), "differences")


if __name__ == "__main__":
    main()
