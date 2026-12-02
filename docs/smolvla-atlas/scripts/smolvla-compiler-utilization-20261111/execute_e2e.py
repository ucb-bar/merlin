"""End-to-end SmolVLA on npu_model: prefix -> 10 recurrent flow steps -> decode, all Atlas applications.

Every stage runs the SHA-checking single-invocation runner in a fresh process. Stage
boundaries move only the published dense outputs of the previous stage:
prefix output_0 (pad masks) / output_1 (KV cache) -> flow, final flow state -> decode.
Compile-time input specializations (prefix image/lang masks, flow prefix pad masks) are
checked against the actual runtime values by schedule SHA before they are relied on.
Quality is measured against the source FP32 session goldens (decoded action chunk
and the [1,50,32] final flow state).
"""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np


def run(command, log):
    result = subprocess.run(command, capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise SystemExit(f"stage failed; see {log}")


def receipt(directory):
    return json.loads((Path(directory) / "receipt.json").read_text())


def quality(actual, reference):
    actual, reference = actual.astype(np.float64), reference.astype(np.float64)
    error = actual - reference
    return {
        "relative_rms_percent": float(100 * np.sqrt(np.mean(error**2) / np.mean(reference**2))),
        "mae": float(np.mean(np.abs(error))),
        "max_abs": float(np.max(np.abs(error))),
        "reference_sha256": sha256(np.ascontiguousarray(reference.astype(np.float32)).tobytes()).hexdigest(),
    }


def check_specializations(files, values, label):
    checked = []
    for path in files:
        spec = json.loads(Path(path).read_text())
        value = values[spec["argument_index"]]
        actual = sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        if actual != spec["schedule_sha256"]:
            raise SystemExit(f"{label}: runtime {spec['input_name']} differs from compile-time specialization {path}")
        checked.append({"file": str(path), "input": spec["input_name"], "sha256": actual})
    return checked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--flow", type=Path, required=True)
    p.add_argument("--decode", type=Path, required=True)
    p.add_argument("--flow-preamble", type=Path, help="once-per-inference session preamble application")
    p.add_argument(
        "--prefix-inputs", type=Path, required=True, help="NPZ in0..in4 = image, image_mask, tokens, lang_mask, state"
    )
    p.add_argument("--prefix-specializations", type=Path, nargs="+", required=True)
    p.add_argument("--flow-specializations", type=Path, nargs="+", required=True)
    p.add_argument("--flow-inputs", type=Path, required=True, help="NPZ with noise in2 and initial timestep in3")
    p.add_argument("--golden", type=Path, required=True, help="session goldens NPZ (actions [10,1,50,32])")
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--flow-session", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runner-args", nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    runner = [sys.executable, str(a.runner)]
    record = {
        "schema": "smolvla.atlas_e2e_session.v1",
        "packages": {
            k: json.loads((getattr(a, k) / "manifest.json").read_text())["request_digest"]
            for k in ("prefix", "flow", "decode")
        },
    }

    # Prefix: dynamic inputs image (arg809), tokens (arg811), state (arg813); masks are specialized.
    with np.load(a.prefix_inputs, allow_pickle=False) as source:
        image, image_mask, tokens, lang_mask, state = (np.ascontiguousarray(source[f"in{i}"]) for i in range(5))
    record["prefix_specializations"] = check_specializations(
        a.prefix_specializations, {810: image_mask, 812: lang_mask}, "prefix"
    )
    interface = json.loads((a.prefix / "manifest.json").read_text())["application_interface"]
    if interface["inputs"] != ["arg809", "arg811", "arg813"]:
        raise SystemExit(f"unexpected prefix ABI {interface['inputs']}")
    np.savez(out / "prefix-inputs.npz", arg809=image, arg811=tokens, arg813=state)
    run(
        [
            *runner,
            "--application",
            str(a.prefix),
            "--inputs",
            str(out / "prefix-inputs.npz"),
            "--input-keys",
            "arg809,arg811,arg813",
            "--output",
            str(out / "prefix"),
            *a.runner_args,
        ],
        out / "prefix.log",
    )
    with np.load(out / "prefix/actual.npz", allow_pickle=False) as actual:
        masks, kv = np.ascontiguousarray(actual["output_0"]), np.ascontiguousarray(actual["output_1"])

    # Flow: the prefix pad masks were specialized at compile time; prove they match the device output.
    record["flow_specializations"] = check_specializations(a.flow_specializations, {807: masks}, "flow")
    with np.load(a.flow_inputs, allow_pickle=False) as source:
        noise, timestep = np.ascontiguousarray(source["in2"]), np.ascontiguousarray(source["in3"])
    np.savez(out / "flow-inputs.npz", in0=masks, in1=kv, in2=noise, in3=timestep)
    fixed = []
    if a.flow_preamble:
        pre = json.loads((a.flow_preamble / "manifest.json").read_text())["application_interface"]
        if pre["inputs"] != ["arg808"]:
            raise SystemExit(f"unexpected preamble ABI {pre['inputs']}")
        np.savez(out / "preamble-inputs.npz", arg808=kv)
        run(
            [
                *runner,
                "--application",
                str(a.flow_preamble),
                "--inputs",
                str(out / "preamble-inputs.npz"),
                "--input-keys",
                "arg808",
                "--output",
                str(out / "preamble"),
                *a.runner_args,
            ],
            out / "preamble.log",
        )
        with np.load(out / "preamble/actual.npz", allow_pickle=False) as actual:
            frontier = {key: np.ascontiguousarray(actual[f"output_{i}"]) for i, key in enumerate(pre["outputs"])}
        np.savez(out / "session-frontier.npz", **frontier)
        fixed = ["--fixed-inputs", str(out / "session-frontier.npz")]
    run(
        [
            sys.executable,
            str(a.flow_session),
            "--application",
            str(a.flow),
            "--inputs",
            str(out / "flow-inputs.npz"),
            *fixed,
            "--runner",
            str(a.runner),
            "--output",
            str(out / "flow"),
            "--runner-args",
            *a.runner_args,
        ],
        out / "flow.log",
    )
    final = np.ascontiguousarray(np.load(out / "flow/actions.npy"))
    np.savez(out / "decode-inputs.npz", in0=final)
    run(
        [
            *runner,
            "--application",
            str(a.decode),
            "--inputs",
            str(out / "decode-inputs.npz"),
            "--input-keys",
            "in0",
            "--output",
            str(out / "decode"),
            *a.runner_args,
        ],
        out / "decode.log",
    )
    with np.load(out / "decode/actual.npz", allow_pickle=False) as actual:
        actions = np.ascontiguousarray(actual["output_0"])

    # Receipt: launches, instructions and transfers per stage and in total.
    stages = {"prefix": receipt(out / "prefix")}
    if a.flow_preamble:
        stages["flow_preamble"] = receipt(out / "preamble")
    session = json.loads((out / "flow/session.json").read_text())
    for step in range(session["steps"]):
        stages[f"flow_step{step}"] = receipt(out / f"flow/step{step}")
    stages["decode"] = receipt(out / "decode")
    keys = ("device_launches", "functional_instructions", "host_to_device_bytes", "device_to_host_bytes")
    record["stages"] = {name: {k: r.get(k) for k in keys} for name, r in stages.items()}
    record["totals"] = {k: sum(r.get(k) or 0 for r in stages.values()) for k in keys}
    golden = np.load(a.golden, allow_pickle=False)["actions"]
    states = [np.load(out / f"flow/step{s}/actual.npz")["output_0"] for s in range(session["steps"])]
    record["outputs"] = {
        "prefix_masks_sha256": sha256(masks.tobytes()).hexdigest(),
        "prefix_kv_sha256": sha256(kv.tobytes()).hexdigest(),
        "final_flow_state": {
            "shape": list(final.shape),
            "sha256": sha256(final.tobytes()).hexdigest(),
            "vs_source_fp32": quality(final, golden[-1]),
        },
        "actions": {
            "shape": list(actions.shape),
            "sha256": sha256(actions.tobytes()).hexdigest(),
            "decode_exact": bool(np.array_equal(actions, final[:, : actions.shape[1], : actions.shape[2]])),
            "vs_source_fp32": quality(actions, golden[-1][:, : actions.shape[1], : actions.shape[2]]),
        },
        "per_step_state_vs_source_fp32_rel_rms_percent": [
            quality(s, g)["relative_rms_percent"] for s, g in zip(states, golden)
        ],
    }
    np.save(out / "actions.npy", actions)
    (out / "e2e-receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"totals": record["totals"], "actions": record["outputs"]["actions"]}, indent=2))


if __name__ == "__main__":
    main()
