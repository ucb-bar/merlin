"""Run one lifted flow application for every scheduled step with real recurrent state.

Step k feeds: the immutable prefix KV cache, flow state x_k (x_0 from the
pinned source input, x_{k+1} = generated output 0 of step k), and the lifted
per-step inputs published in the artifact's source-preparation receipt. Each
step runs the SHA-checking single-invocation runner in a fresh process.
The final state is the action chunk (decode is an exact full-extent slice).
"""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

DTYPES = {"f32": "<f4", "bf16": "<u2", "i1": "|b1", "i32": "<i4", "i64": "<i8"}


def schedules(record):
    """Yield every lifted-schedule receipt, whatever preparation wrappers enclose it."""
    if not isinstance(record, dict):
        return
    if record.get("schema") == "merlin.input_schedule_lifting.v1":
        yield record
    for value in record.values():
        if isinstance(value, dict):
            yield from schedules(value)
        elif isinstance(value, list):
            for item in value:
                yield from schedules(item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--application", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="pinned flow inputs NPZ")
    parser.add_argument("--kv-key", default="in1")
    parser.add_argument("--state-key", default="in2")
    parser.add_argument(
        "--fixed-inputs",
        type=Path,
        help="NPZ of per-inference runtime inputs keyed by node id (session preamble outputs)",
    )
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--runner-args", nargs=argparse.REMAINDER, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.application / "manifest.json").read_text())
    interface = manifest["application_interface"]
    receipt = json.loads((args.application / "source-preparation.json").read_text())
    lifted = {row["node_id"]: row["values_hex"] for item in schedules(receipt) for row in item["lifted_inputs"]}
    steps = {len(values) for values in lifted.values()}
    if not lifted or len(steps) != 1:
        raise ValueError("application has no single lifted input schedule")
    steps = steps.pop()
    with np.load(args.inputs, allow_pickle=False) as archive:
        kv, state = np.ascontiguousarray(archive[args.kv_key]), np.ascontiguousarray(archive[args.state_key])
    fixed = {}
    if args.fixed_inputs:
        with np.load(args.fixed_inputs, allow_pickle=False) as archive:
            fixed = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
    dynamic = [key for key in interface["inputs"] if key not in lifted and key not in fixed]
    if len(dynamic) != 2:
        raise ValueError(f"expected KV and flow-state runtime inputs, found {dynamic}")
    args.output.mkdir(parents=True, exist_ok=True)
    trace = []
    for step in range(steps):
        values = {}
        for key, spec in zip(interface["inputs"], interface["input_types"], strict=True):
            if key in fixed:
                values[key] = fixed[key]
            elif key in lifted:
                raw = bytes.fromhex(lifted[key][step])
                values[key] = np.frombuffer(raw, dtype=DTYPES[spec["dtype"]]).reshape(spec["shape"])
            else:
                values[key] = kv if key == dynamic[0] else state
        archive = args.output / f"step{step}-inputs.npz"
        np.savez(archive, **values)
        run = args.output / f"step{step}"
        command = [
            sys.executable,
            str(args.runner),
            "--application",
            str(args.application),
            "--inputs",
            str(archive),
            "--input-keys",
            ",".join(interface["inputs"]),
            "--output",
            str(run),
            *args.runner_args,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        (args.output / f"step{step}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise SystemExit(f"step {step} failed; see {run}")
        with np.load(run / "actual.npz", allow_pickle=False) as actual:
            state = np.ascontiguousarray(actual["output_0"])
        trace.append({"step": step, "state_sha256": sha256(state.tobytes()).hexdigest()})
    np.save(args.output / "actions.npy", state)
    (args.output / "session.json").write_text(
        json.dumps(
            {
                "schema": "smolvla.lifted_flow_session.v1",
                "steps": steps,
                "trace": trace,
                "actions_sha256": sha256(state.tobytes()).hexdigest(),
                "decode": "exact full-extent slice flow_state[:, :50, :32]; identity on [1,50,32]",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
