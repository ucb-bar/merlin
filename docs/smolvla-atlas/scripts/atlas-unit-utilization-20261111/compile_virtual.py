"""Compile a virtual Atlas module through the registered pipeline and emit a raw binary.
usage: compile_virtual.py <virtual.mlir> <out-stem> [--no-profile]"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

src, stem = Path(sys.argv[1]), sys.argv[2]
profile = "--no-profile" not in sys.argv
BIN = Path(os.environ["BIN"])
opt = f"--atlas-compile=profile-kernel-cycles={'true' if profile else 'false'} program-size-limit-bytes=65536"
t = time.time()
r = subprocess.run([str(BIN / "atlas-opt"), opt, str(src)], capture_output=True, text=True)
if r.returncode:
    sys.stderr.write(r.stderr[-6000:])
    sys.exit(1)
machine = Path(stem + ".mlir")
machine.write_text(r.stdout)
v = subprocess.run([str(BIN / "atlas-opt"), "--verify-atlas-timing", str(machine)], capture_output=True, text=True)
if v.returncode:
    sys.stderr.write(v.stderr[-4000:])
    sys.exit(2)
e = subprocess.run([str(BIN / "atlas-emit"), "--program-json", str(machine)], capture_output=True, text=True)
if e.returncode:
    sys.stderr.write(e.stderr[-4000:])
    sys.exit(3)
program = json.loads(e.stdout)
Path(stem + "-program.json").write_text(e.stdout)
binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])
Path(stem + ".bin").write_bytes(binary)
import re

spill = re.search(r"atlas\.spill_report = (\{[^}]*\})", r.stdout)
print(
    json.dumps(
        dict(
            binary=stem + ".bin",
            sha256=hashlib.sha256(binary).hexdigest(),
            bytes=len(binary),
            virtual_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            seconds=round(time.time() - t, 1),
            spill_report=spill.group(1) if spill else None,
        ),
        indent=1,
    )
)
