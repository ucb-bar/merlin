"""Source TorchAO F32 10-step flow trajectory from an explicit flow-input archive (quality reference)."""

import hashlib
import json
import sys
from pathlib import Path

import derive_prefix_native_policies as d
import numpy as np
import torch

archive, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
capture, plan, _ = d.pinned_session()
flow = capture.external_runtime_session().programs[1]
mask, cache, x, t = flow.inputs
saved = np.load(archive)
cache = torch.from_numpy(np.ascontiguousarray(saved["in1"]))
x = torch.from_numpy(np.ascontiguousarray(saved["in2"]))
states = []
with torch.no_grad():
    for step in range(int(flow.session["steps"])):
        x, cache, t = flow.module(mask, cache, x, t)
        states.append(x.detach().numpy().copy())
np.savez(out / "trajectory.npz", **{f"step{i}": s for i, s in enumerate(states)})
receipt = {
    "inputs": str(archive),
    "kv_sha256": hashlib.sha256(saved["in1"].tobytes()).hexdigest(),
    "x0_sha256": hashlib.sha256(saved["in2"].tobytes()).hexdigest(),
    "state_sha256": [hashlib.sha256(s.tobytes()).hexdigest() for s in states],
    "scope": "original TorchAO eager flow module; flow inputs replaced by the archive",
}
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt)[:400])
