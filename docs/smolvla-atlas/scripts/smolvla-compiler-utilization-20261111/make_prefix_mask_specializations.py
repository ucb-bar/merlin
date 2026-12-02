"""Bind the pinned prefix Boolean mask inputs as source-value specializations (step 0 of 1)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from merlin.frontends.compile_inputs import load_compile_inputs

stage, worker, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
staged = load_compile_inputs(stage)
inputs = np.load(worker / "inputs.npz")
written = []
for index, binding in enumerate(staged.argument_bindings):
    if binding["kind"] != "input" or binding["dtype"] != "i1":
        continue
    value = np.ascontiguousarray(inputs[f"in{binding['input_index']}"])
    if value.dtype != np.bool_ or list(value.shape) != binding["shape"]:
        raise ValueError(f"pinned input differs from staged ABI: {binding}")
    raw = value.astype(np.uint8).tobytes()
    policy = {
        "schema": "merlin.application_input_specialization.v1",
        "program_sha256": staged.program_sha256,
        "source_sha256": staged.original_source_sha256,
        "argument_index": index,
        "input_name": binding["name"],
        "input_dtype": "i1",
        "input_shape": binding["shape"],
        "step_index": 0,
        "values_hex": [raw.hex()],
        "schedule_sha256": hashlib.sha256(raw).hexdigest(),
    }
    path = out.with_name(f"{out.name}-{binding['name']}.json")
    path.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n")
    written.append((str(path), binding["name"], binding["shape"], int(value.sum())))
print(json.dumps(written))
