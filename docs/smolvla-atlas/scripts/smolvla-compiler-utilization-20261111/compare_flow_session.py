"""Per-step quality of a lifted flow session against the source TorchAO trajectory (diagnostic)."""

import json
import sys
from pathlib import Path

import numpy as np

run, ref = Path(sys.argv[1]), np.load(sys.argv[2])
rows = []
for step in range(len(ref.files)):
    path = run / f"step{step}" / "actual.npz"
    if not path.exists():
        break
    actual = np.load(path)["output_0"].astype(np.float64)
    source = ref[f"step{step}"].astype(np.float64)
    error = actual - source
    rows.append(
        {
            "step": step,
            "rel_rms": float(np.sqrt(np.mean(error**2) / np.mean(source**2))),
            "mae": float(np.mean(np.abs(error))),
            "max_abs": float(np.max(np.abs(error))),
        }
    )
print(json.dumps(rows, indent=1))
(run / "quality-vs-source.json").write_text(json.dumps(rows, indent=1) + "\n")
