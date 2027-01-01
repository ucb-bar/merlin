"""Regenerate the three MX vector lookup tables from the pinned software reference."""

import argparse
import json
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.numerics.elementwise import import_numerics

DESIGN = Path(__file__).resolve().parents[3] / "examples/designs/mx_gemmini"
HEADER = "gemmini-rocc-tests/mx/include/vpu_ref.h"
CAPTURE = b"""
#include <stdio.h>
#include "vpu_ref.h"

int main(void) {
    uint16_t (*functions[])(uint16_t) = {vpu_exp, vpu_rcp, vpu_rsqrt};
    for (unsigned i = 0; i < sizeof(functions) / sizeof(*functions); ++i) {
        for (unsigned word = 0; word <= UINT16_MAX; ++word) {
            uint16_t result = functions[i](word);
            putchar(result & 255);
            putchar(result >> 8);
        }
    }
    return ferror(stdout);
}
"""


def capture(software: Path, dest: Path) -> None:
    pins = json.loads((DESIGN / "provenance/sources.json").read_text())["sources"]["software"]
    header = (software / HEADER).read_bytes()
    if sha256(header).hexdigest() != pins["sha256"][HEADER]:
        raise ValueError("unexpected vector reference header")
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        (scratch / "vpu_ref.h").write_bytes(header)
        subprocess.run(["cc", "-std=c11", "-O2", "-fno-fast-math", "-x", "c", "-", "-o", "capture"],
                       input=CAPTURE, check=True, cwd=scratch)
        raw = subprocess.check_output([scratch / "capture"])
        size = 2 * 65536
        if len(raw) != 3 * size:
            raise ValueError("incomplete BF16 capture")
        for i in range(3):
            (scratch / f"{i}.bin").write_bytes(raw[i * size:(i + 1) * size])
        import_numerics(load_design(DESIGN / "spec"), scratch, bundle=dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("software", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    capture(args.software, args.dest)
