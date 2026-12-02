import json
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.environ["M2M_SMOLVLA_WORKLOAD"])
from loader import get_model_and_inputs

torch.manual_seed(0)
torch.set_num_threads(8)
capture, _ = get_model_and_inputs()
linears = {name: module for name, module in capture.model.named_modules() if isinstance(module, nn.Linear)}
observed = {}
handles = []
for name, module in linears.items():

    def observe(_module, inputs, name=name):
        value = inputs[0].detach().float()
        finite = bool(torch.isfinite(value).all().item())
        maximum = float(value.abs().max().item())
        row = observed.setdefault(name, {"calls": 0, "max_abs": 0, "finite": True})
        row["calls"] += 1
        row["max_abs"] = max(row["max_abs"], maximum)
        row["finite"] &= finite

    handles.append(module.register_forward_pre_hook(observe))

with torch.inference_mode():
    session = capture.external_runtime_session()
    for program in session.programs[:2]:
        program.module(*program.inputs)
for handle in handles:
    handle.remove()
summary = {
    "linear_count": len(linears),
    "observed_count": len(observed),
    "unobserved": sorted(set(linears) - set(observed)),
    "nonfinite": sorted(name for name, row in observed.items() if not row["finite"]),
    "observed": observed,
}
print(json.dumps({key: value for key, value in summary.items() if key != "observed"}, indent=2))
with open(os.environ["CENSUS_OUT"], "w") as out:
    json.dump(summary, out, indent=2)
