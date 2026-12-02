"""10-step trajectory of the exact native-view flow source the compiler consumed (FP8 Linear + FP8 attention,
split bias), evaluated eagerly in F32, from an explicit flow-input archive. Isolates target arithmetic error."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import smolvla_native_attention_bias_split_bf16_flow_loader as loader
import torch

archive, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
program, inputs = loader.get_model_and_inputs()
module = program.module()
saved = np.load(archive)
mask, cache, x, t = (torch.from_numpy(np.ascontiguousarray(saved[f"in{i}"])) for i in range(4))
states, times = [], []
with torch.no_grad():
    for step in range(10):
        times.append(t.numpy().tobytes().hex())
        x, cache, t = module(mask, cache, x, t)
        states.append(x.detach().numpy().copy())
np.savez(out / "trajectory.npz", **{f"step{i}": s for i, s in enumerate(states)})
(out / "receipt.json").write_text(
    json.dumps(
        {
            "timesteps_hex": times,
            "state_sha256": [hashlib.sha256(s.tobytes()).hexdigest() for s in states],
            "scope": "compiled native-view source, eager F32",
        },
        indent=2,
    )
    + "\n"
)
print("done", times)
