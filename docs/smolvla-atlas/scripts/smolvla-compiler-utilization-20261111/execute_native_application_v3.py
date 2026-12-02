"""Execute a SHA-checked Merlin native application with the pinned Atlas model.

This is a task-local integration gate. Functional execution proves decoded
instruction behavior but does not provide target-cycle timing.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import mmap
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checked_member(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe application member: {name}")
    return root / relative


def make_library(root: Path, manifest: dict, output: Path, has_parameters: bool = True) -> Path:
    interface = manifest["application_interface"]
    name = manifest["application_name"]
    if not name.isidentifier() or interface.get("host_linkage"):
        raise ValueError("application name or host linkage not eligible for model shim")
    source = checked_member(root / "c-package", interface["source"])
    header = checked_member(root / "c-package", interface["header"])
    if not source.is_file() or not header.is_file():
        raise ValueError("generated combined C pair is missing")
    output.mkdir(parents=True, exist_ok=True)
    shim = output / "shim.c"
    bind_parameters = (
        f"int bind_parameters(const void *data, size_t bytes) {{\n  return {name}_bind_parameters(&context, data, bytes);\n}}"
        if has_parameters
        else ""
    )
    bind_session = (
        f"int bind_session(const void *const *inputs) {{ return {name}_bind_session(&context, inputs); }}"
        if interface.get("platform_binding", {}).get("bind_session")
        else ""
    )
    shim.write_text(f'''#include "{header.name}"
static atlas_host host;
static {name}_context context;
int bind(atlas_host_read32 read, atlas_host_write32 write,
         atlas_tile_write put, atlas_tile_read get) {{
  if (atlas_host_init(&host, (atlas_host_map){{0x20000u,0x40000u,131072u}},
      (atlas_host_mmio){{read,write,0}}, (atlas_host_memory){{1,0,0}})) return -1;
  return {name}_bind(&context, &host, (atlas_tile_memory_io){{put,get,0}}, 20u);
}}
{bind_parameters}
int run(const void *const *inputs, void *const *outputs) {{
  return {name}_run(&context, inputs, outputs);
}}
size_t completed_regions(void) {{ return context.state.completed; }}
{bind_session}
int kernel_status(void) {{ return context.state.kernel_status; }}
''')
    library = output / f"{name}.so"
    command = [
        "cc",
        "-std=c11",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-frounding-math",
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
        "-I",
        str(header.parent),
        str(source),
        str(shim),
        "-lm",
        "-o",
        str(library),
    ]
    subprocess.run(
        command, check=True, stdout=(output / "cc.stdout").open("wb"), stderr=(output / "cc.stderr").open("wb")
    )
    return library


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--application", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--input-keys", required=True, help="comma-separated NPZ keys in generated ABI order")
    parser.add_argument("--reference", type=Path, help="source TorchAO F32 output-0 NPY, quality comparison only")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--atlas-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("functional", "cycle"), default="functional")
    parser.add_argument("--max-instructions", type=int, default=5_000_000)
    parser.add_argument("--max-cycles", type=int, default=20_000_000)
    args = parser.parse_args()
    application = args.application.resolve()
    output = args.output.resolve()
    if application == output or application in output.parents:
        raise ValueError("execution output must be separate from immutable compiler publication")
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = application / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    interface = manifest["application_interface"]
    if manifest.get("schema") is None or interface.get("pointer_abi") not in ("opaque_native_dense_buffers", None):
        raise ValueError("unknown native application ABI")
    if interface.get("pointer_abi") is None:
        # Uniform-f32 ABI: dense buffers typed by the published source request.
        source = json.loads((application / "source-request.json").read_text())
        types = {node["id"]: node["type"] for node in source["nodes"]}
        if any(types[key]["dtype"] != "f32" for key in (*interface["inputs"], *interface["outputs"])):
            raise ValueError("uniform ABI with non-f32 buffers")
        interface = {
            **interface,
            "input_types": [types[key] for key in interface["inputs"]],
            "output_types": [types[key] for key in interface["outputs"]],
        }
    library = make_library(application, manifest, output / "host-library", bool(interface.get("model_parameters")))

    tools = Path(__file__).resolve().parents[1] / "merlin/examples/atlas/whole-model/unchanged_fx"
    sys.path.insert(0, str(tools))
    from functional_runtime import FunctionalModelRuntime
    from model_runtime import ModelRuntime

    images, plans, image_records = [], {}, []
    for segment in manifest["segments"]:
        directory = checked_member(application, segment["path"])
        binary = directory / "program.bin"
        raw = binary.read_bytes()
        image_sha = sha256(raw).hexdigest()
        if image_sha != segment["binary_sha256"]:
            raise ValueError(f"program SHA mismatch: {binary}")
        plan_file = directory / "execution_plan.json"
        plan = json.loads(plan_file.read_text())
        if image_sha in plans:
            prior, current = plans[image_sha], plan
            footprint = (
                "schema",
                "input_addresses",
                "input_payload_bytes",
                "output_addresses",
                "output_bytes",
                "readonly_base",
                "readonly_stride_bytes",
                "groups",
                "output_base",
                "output_stride_bytes",
                "scratch_address",
                "scratch_stride_bytes",
                "scratch_bytes",
                "status_address",
                "status_bytes",
            )
            if any(prior.get(key) != current.get(key) for key in footprint):
                raise ValueError("identical program has different memory footprint")
        plans[image_sha] = plan
        images.append(raw)
        image_records.append({"path": segment["path"], "sha256": image_sha, "execution_plan_sha256": digest(plan_file)})

    keys = args.input_keys.split(",")
    if len(keys) != len(interface["inputs"]) or len(set(keys)) != len(keys):
        raise ValueError("input key count or uniqueness differs from generated ABI")
    with np.load(args.inputs, allow_pickle=False) as archive:
        inputs = [np.ascontiguousarray(archive[key]) for key in keys]
    output_dtypes = {
        "f32": np.float32,
        "bf16": np.uint16,
        "i8": np.uint8,
        "i32": np.int32,
        "i1": np.bool_,
        "i64": np.int64,
    }
    for value, expected in zip(inputs, interface["input_types"], strict=True):
        if list(value.shape) != expected["shape"] or value.dtype != np.dtype(output_dtypes[expected["dtype"]]):
            raise ValueError("dynamic input shape or dtype differs from generated ABI")
    before_inputs = [sha256(value.tobytes()).hexdigest() for value in inputs]
    outputs = [np.full(spec["shape"], 0xA5, dtype=output_dtypes[spec["dtype"]]) for spec in interface["output_types"]]

    # Device memory covers the selected 64 MiB I/O window and every declared footprint
    # beyond it (for example the resident embedding table range).
    memory_bytes = 64 * 1024 * 1024
    for plan in plans.values():
        spans = list(zip(plan.get("input_addresses", []), plan.get("input_payload_bytes", [])))
        spans += [(address, plan.get("output_bytes", 0)) for address in plan.get("output_addresses", [])]
        for address, size in spans:
            if type(address) is int and type(size) is int:
                memory_bytes = max(memory_bytes, address - 0x90000000 + size)
    memory_bytes = (memory_bytes + 4095) // 4096 * 4096
    model_class = FunctionalModelRuntime if args.backend == "functional" else ModelRuntime
    options = (
        {"max_instructions": args.max_instructions, "trace_payloads": False, "compact_dram_prefix": True}
        if args.backend == "functional"
        else {"max_cycles": args.max_cycles}
    )
    runtime = model_class(
        args.atlas_root.resolve(),
        args.model_root.resolve(),
        images,
        output / "execution",
        image_plans=plans,
        memory_bytes=memory_bytes,
        **options,
    )
    host = ct.CDLL(str(library))
    host.bind.argtypes = [type(callback) for callback in runtime.callbacks]
    if host.bind(*runtime.callbacks):
        raise AssertionError("generated application platform bind failed")
    parameters = interface.get("model_parameters")
    import contextlib

    with contextlib.ExitStack() as stack:
        if parameters:
            parameter_file = checked_member(application, parameters["path"])
            if digest(parameter_file) != parameters["payload_sha256"]:
                raise ValueError("external parameter payload SHA mismatch")
            stream = stack.enter_context(parameter_file.open("rb"))
            mapped = stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY))
            backing = (ct.c_char * len(mapped)).from_buffer(mapped)
            host.bind_parameters.argtypes = [ct.c_void_p, ct.c_size_t]
            if host.bind_parameters(ct.addressof(backing), len(mapped)):
                raise AssertionError("generated application parameter bind failed")
        else:
            backing = None
        host.run.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
        in_ptrs = (ct.c_void_p * len(inputs))(*(value.ctypes.data for value in inputs))
        out_ptrs = (ct.c_void_p * len(outputs))(*(value.ctypes.data for value in outputs))
        try:
            if hasattr(host, "bind_session"):
                # Session inputs are uploaded once per session (here: once per runner process), before run.
                host.bind_session.argtypes = [ct.POINTER(ct.c_void_p)]
                if host.bind_session(in_ptrs):
                    raise AssertionError("generated application session binding failed")
            status = host.run(in_ptrs, out_ptrs)
            host.completed_regions.restype = ct.c_size_t
            completed = int(host.completed_regions())
            host.kernel_status.restype = ct.c_int
            kernel_status = int(host.kernel_status())
            execution = runtime.finish()
        finally:
            del backing
    if status:
        failure = {
            "status": status,
            "completed_regions": completed,
            "kernel_status": kernel_status,
            "device_launches": len(execution["launches"]),
            "transfers": len(execution["transfers"]),
            "next_region": (manifest["regions"][completed]["id"] if completed < len(manifest["regions"]) else None),
        }
        (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise AssertionError(f"generated application failed: {failure}")
    if [sha256(value.tobytes()).hexdigest() for value in inputs] != before_inputs:
        raise AssertionError("generated application mutated source input")
    np.savez(output / "actual.npz", **{f"output_{i}": value for i, value in enumerate(outputs)})
    result = {
        "schema": "merlin.native_application_model_gate.v1",
        "backend": args.backend,
        "status": "EXECUTED_UNCOMPARED",
        "manifest_sha256": digest(manifest_file),
        "library_sha256": digest(library),
        "input_archive_sha256": digest(args.inputs),
        "dynamic_input_keys": keys,
        "dynamic_input_sha256": before_inputs,
        "parameter_payload_sha256": parameters["payload_sha256"] if parameters else None,
        "segments": len(image_records),
        "distinct_programs": len(plans),
        "device_launches": len(execution["launches"]),
        "host_to_device_bytes": sum(row["bytes"] for row in execution["transfers"] if row["operation"] == "write"),
        "device_to_host_bytes": sum(row["bytes"] for row in execution["transfers"] if row["operation"] == "read"),
        "runtime": str(output / "execution/runtime.json"),
        "outputs": [
            {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha256(value.tobytes()).hexdigest()}
            for value in outputs
        ],
    }
    if args.backend == "functional":
        result["functional_instructions"] = execution["total_instructions"]
    else:
        result["device_cycles"] = execution["total_cycles"]
    if args.reference:
        reference = np.load(args.reference, allow_pickle=False)
        actual = outputs[0]
        if reference.shape != actual.shape or reference.dtype != actual.dtype:
            raise ValueError("reference shape or dtype differs from generated output 0")
        error = actual.astype(np.float64) - reference.astype(np.float64)
        result["source_quality"] = {
            "reference_sha256": digest(args.reference),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error * error))),
            "max_abs": float(np.max(np.abs(error))),
            "relative_rms": float(np.sqrt(np.mean(error * error) / np.mean(reference.astype(np.float64) ** 2))),
        }
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
