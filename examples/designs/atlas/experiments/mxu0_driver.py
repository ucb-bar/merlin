"""Compile one selected MXU0 operation in the fixed DMA wrapper of this experiment."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path


def main():
    from mapping import select_compute

    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context")
    args = parser.parse_args()
    context = json.loads(Path(os.environ["MERLIN_DISPATCH_CANDIDATES"]).read_text())
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != context["input_sha256"]:
        raise ValueError("stale discovery context")
    transport = Path(__file__).with_name("transport.mlir").read_text()
    virtual = args.out / "virtual.mlir"
    virtual.write_text(transport.replace("COMPUTE", select_compute(context)))
    tools = Path(os.environ["MERLIN_ATLAS_BIN"])
    machine = args.out / "machine.mlir"
    subprocess.run([tools / "atlas-opt", "--atlas-compile", virtual, "-o", machine], check=True)
    lines = subprocess.check_output([tools / "atlas-emit", machine]).splitlines()
    (args.out / "program.bin").write_bytes(b"".join(struct.pack("<I", int(line, 16)) for line in lines))
    record = {"schema": "merlin.oot.compile", "abi": "atlas.mxu0.dram", "artifact": "program.bin"}
    (args.out / "compile.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
