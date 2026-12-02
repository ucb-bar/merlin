"""Source TorchAO 10-step flow trajectory on the pinned session (quality reference only)."""

import hashlib
import json
import sys

import derive_prefix_native_policies as d
import numpy as np
import torch

out = d.TASK / ".tmp/flow-source-trajectory-v1"
out.mkdir(exist_ok=True)
capture, plan, _ = d.pinned_session()
session = capture.external_runtime_session()
flow = session.programs[1]
mask, cache, x, t = flow.inputs
pinned = np.load(d.TASK / ".tmp/worker-flow-native-v7/inputs.npz")
same = {
    k: bool(np.array_equal(pinned[k], v.detach().numpy())) for k, v in (("in1", cache), ("in2", x)) if k in pinned.files
}
states, times = [], []
with torch.no_grad():
    for step in range(int(flow.session["steps"])):
        times.append(t.detach().numpy().tobytes().hex())
        x, cache, t = flow.module(mask, cache, x, t)
        states.append(x.detach().numpy().copy())
np.savez(out / "trajectory.npz", **{f"step{i}": s for i, s in enumerate(states)})
np.save(out / "actions.npy", states[-1])
receipt = {
    "schema": "smolvla.source_flow_trajectory.v1",
    "pinned_input_match": same,
    "timesteps_hex": times,
    "final_timestep_hex": t.detach().numpy().tobytes().hex(),
    "state_sha256": [hashlib.sha256(s.tobytes()).hexdigest() for s in states],
    "scope": "original TorchAO eager flow module, 302-site plan; quality reference only",
}
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt)[:1500])
