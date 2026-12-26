"""How far a run on Spike is from PyTorch, which computed the block in the same formats: compare.py BUNDLE RUN"""
import json
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

from merlin.verification.numerical import load_program

bundle, run = map(Path, sys.argv[1:])
want = load_program(bundle, "forward", io_only=True).goldens[0].astype(np.float64)
got = np.load(run / "outputs.npz")["result0"]
got = (got.view(ml_dtypes.bfloat16) if got.dtype.kind == "V" else got).astype(np.float64)
session = json.loads((run / "session.json").read_text())
print(f"{int((got == want).sum())} of {want.size} numbers equal, distance {np.linalg.norm(got - want) / np.linalg.norm(want):.2%}, "
      f"cycles {session['cycles']} on {session['engine']}")
