"""Recover checked source contraction operands from a captured phase."""

import json

import numpy as np

from merlin.common.digest import sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import prepare_program
from merlin.testgen.workload.source_exports import saved_export
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, load_program


def source_operands(bundle, name, *, fqn=None, region=None, operation=None, integer=False, batch_index=None):
    """Recheck the parent and recover logical left[M,K] and right[K,N]."""
    program = bundle.program(name)
    selected = prepare_program(program, bundle.format, dialects=bundle.dialects)
    data = load_program(bundle.path, name, io_only=True)
    match = []

    def inspect(op, index, results, env):
        expected_op = "linalg.generic" if integer or batch_index is not None else "linalg.matmul"
        if op.name != expected_op or operation is not None and index != operation:
            return
        metadata = {key: getattr(op.attributes.get(f"prov.{key}"), "data", None)
                    for key in ("fqn", "region_id", "aten", "conv_path")}
        if (fqn is not None and metadata["fqn"] != fqn or region is not None and metadata["region_id"] != region):
            return
        if integer:
            if metadata["aten"] != "aten._int_mm.default":
                return
            if not ir.integer_contraction(op) or any(len(v.type.get_shape()) != 2 for v in op.inputs):
                raise ValueError("source must implement the rank-two signed i8 to i32 contraction")
        elif not (ir.fp32_batched_matmul(op) if batch_index is not None else ir.fp32_matmul(op)):
            raise ValueError("source is outside the zero-initialized FP32 matmul contract")
        if any(getattr(scalar.properties.get("fastmath"), "data", ()) for scalar in op.body.block.ops):
            raise ValueError("source matmul allows floating reassociation")
        left, right = (np.asarray(env[id(value)]) for value in op.inputs)
        dtype = np.int8 if integer else np.float32
        if any(array.dtype != dtype or not np.isfinite(array).all() for array in (left, right)):
            raise ValueError(f"source matmul needs finite {dtype.__name__} operands")
        batch = left.shape[:-2]
        if (batch != right.shape[:-2] or left.shape[-1] != right.shape[-2]
                or results[0].shape != (*batch, left.shape[-2], right.shape[-1])):
            raise ValueError("source operands or output differ from the verified matmul maps")
        if batch_index is not None:
            if not 0 <= batch_index < batch[0]:
                raise ValueError(f"batch index {batch_index} is outside the source batch of {batch[0]}")
            normalized = left[batch_index].copy(), right[batch_index].copy()
            metadata["batch"] = {"index": batch_index, "extent": batch[0]}
            order = ["left[B,M,K]", "right[B,K,N]"]
        elif metadata["aten"] == "aten.convolution.default":
            if metadata["conv_path"] != "im2col_matmul":
                raise ValueError("source convolution must identify its im2col matmul")
            normalized = right.T.copy(), left.T.copy()
            order = ["weight[N,K]", "patches[K,M]"]
        elif integer or metadata["aten"] in (
                "aten.mm.default", "aten.matmul.default", "aten.addmm.default", "aten.linear.default"):
            normalized = left.copy(), right.copy()
            order = ["activation[M,K]", "weight[K,N]"]
        else:
            raise ValueError(f"source matmul has unsupported PyTorch origin {metadata['aten']!r}")
        match.append((index, metadata, order, normalized))

    observed = reference.evaluate(selected.module, data.arguments, substitute=inspect)
    if len(match) != 1:
        raise ValueError(f"{name} must contain exactly one source matmul matching the requested provenance, found {len(match)}")
    checks = [compare(actual, expected, FloatPolicy()) for actual, expected in zip(observed, data.goldens, strict=True)]
    if not all(check["ok"] for check in checks):
        raise ValueError("source section failed independent execution against its stored host golden")
    index, metadata, input_order, (activation, weight) = match[0]
    files = {filename: program.file_sha256(filename) for filename in sorted(program.record["files"])}
    export_name = saved_export(program).name
    coverage = bundle.path.parent / "coverage.json"
    origin = {}
    if coverage.is_file():
        inventory = json.loads(coverage.read_text())
        section, = [row for row in inventory["sections"] if row.get("program") == name]
        parent_export = bundle.path.parent / section["torch_export"]
        if sha256_file(parent_export) != files[export_name]:
            raise ValueError("the outlined export differs from the program in the captured section bundle")
        origin = {"parent_bundle_sha256": inventory["parent_bundle_sha256"],
                  "parent_phase_export_sha256": inventory["phase_sources"],
                  "section_signature": section["signature"], "section_origin": section["origin"],
                  "section_coverage_sha256": sha256_file(coverage)}
    return activation, weight, {
        "bundle": str(bundle.path), "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
        "program": name, "source_section_export_sha256": files[export_name], "files": files, **origin,
        "prepared_sha256": selected.prepared_sha256, "prepared_operation": index, "fqn": metadata["fqn"],
        "region": metadata["region_id"], "aten": metadata["aten"], "input_order": input_order,
        "source_matmul_mkn": [activation.shape[0], activation.shape[1], weight.shape[1]],
        "host_output_check": checks,
        **({"batch": metadata["batch"]} if batch_index is not None else {}),
    }
