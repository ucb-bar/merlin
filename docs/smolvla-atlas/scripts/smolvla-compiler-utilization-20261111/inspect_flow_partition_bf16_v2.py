import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from atlas_mlir_native.binding import AtlasNativeBinding

from merlin.compile.application_plan import application_plan
from merlin.frontends.compile_inputs import load_compile_inputs
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.targetgen.native_application import _source

root = Path("/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111")
staged = root / ".tmp/staged-flow-attention-bias-split-bf16-consttrig-v3"
args = SimpleNamespace(
    compile_inputs=str(staged),
    mode="diagnostic",
    linalg_entry=None,
    physical_layouts=None,
    diagnostic_region=None,
    diagnostic_graph_policy=None,
    diagnostic_tile_index=None,
    whole_contraction=False,
    row_softmax_tile_index=None,
    ordered_k_tile=None,
    ordered_m_tile=None,
    ordered_n_tile=None,
    outer_tile_index=None,
    already_quantized=True,
    application_state=None,
    application_parameters="external",
    application_input_specialization=[
        str(root / ".tmp/flow-timestep-specialization-bf16-v2.json"),
        str(root / ".tmp/flow-prefix-mask-specialization-bf16-v2.json"),
    ],
)
target = load_compile_inputs(staged).precision_policy["target_identity"]
with codegen_options(CodegenOptions(io_memory_bytes=67108864)):
    _, source, adapter, _, folding, _ = _source(args, AtlasNativeBinding, target)
    plan = application_plan(source, adapter)
    from merlin.compile.semantic_regions import outline_semantic_regions

    outlined = outline_semantic_regions(source, entry="application", plan=plan)
    selected_by_id = {r.id: r for r in plan.selected}
    from atlas_mlir_native import layout_device

    slow = []
    for ix in (342, 343, 344):
        key, reg = outlined.regions[ix]
        p = layout_device.prepare_source(reg)
        v = layout_device.virtual_program(p)
        (root / f".tmp/flow-region-{ix}-layout-virtual.mlir").write_text(v)
        slow.append(
            {
                "index": ix,
                "kind": dict(selected_by_id[key].metadata).get("kind"),
                "virtual_bytes": len(v),
                "virtual_lines": v.count("\n") + 1,
                "segments": p.segments,
                "workspace_bytes": p.workspace_bytes,
            }
        )
    rows = [
        {"id": r.id, "placement": r.placement, "kind": dict(r.metadata).get("kind"), "nodes": len(r.nodes)}
        for r in plan.selected
    ]
    count = Counter((r["placement"], r["kind"]) for r in rows)
    host_ops = Counter()
    pure = [node for node in source.nodes if node.effect == "pure"]
    for region in plan.selected:
        if region.placement == "host":
            host_ops.update(pure[key].op for key in region.nodes)
    from math import prod

    widths = {"f32": 4, "f64": 8, "bf16": 2, "fp8": 1, "i1": 1, "i8": 1, "ui8": 1, "i32": 4, "i64": 8}

    def nbytes(node):
        return prod(node.type.shape) * widths.get(node.type.dtype, 0)

    placement = {pure[k].id: r.placement for r in plan.selected for k in r.nodes}
    edge_values = {}
    for node in pure:
        dst = placement[node.id]
        for value in node.inputs:
            src = placement.get(value, "source")
            if src != dst:
                edge_values.setdefault((src, dst), {})[value] = nbytes(source.node(value))
    boundaries = {f"{a}->{b}": {"values": len(v), "bytes": sum(v.values())} for (a, b), v in edge_values.items()}
    from atlas_mlir_native.layout_device import prepare_source as prepare_device_layout

    from merlin.compile.semantic_regions import extract_semantic_region

    rejections = Counter()
    rejection_examples = {}
    host_op_bytes = Counter()
    for region in plan.selected:
        if region.placement == "host" and dict(region.metadata).get("kind") == "layout":
            for key in region.nodes:
                node = pure[key]
                host_op_bytes[node.op] += nbytes(node)
                try:
                    prepare_device_layout(extract_semantic_region(source, (node.id,)))
                except ValueError as exc:
                    rejections[str(exc)] += 1
                    samples = rejection_examples.setdefault(str(exc), [])
                    if len(samples) < 8:
                        samples.append(
                            {
                                "op": node.op,
                                "input_shapes": [list(source.node(key).type.shape) for key in node.inputs],
                                "output_shape": list(node.type.shape),
                                "dtype": node.type.dtype,
                                "id": node.id,
                            }
                        )
                else:
                    rejections["admitted but selected host"] += 1
    host_kind_output_bytes = {}
    for r in plan.selected:
        if r.placement == "host":
            k = dict(r.metadata).get("kind")
            host_kind_output_bytes[k] = host_kind_output_bytes.get(k, 0) + sum(nbytes(pure[i]) for i in r.nodes)
    print(
        json.dumps(
            {
                "source_digest": source.digest(),
                "source_nodes": len(source.nodes),
                "regions": len(rows),
                "counts": {f"{a}/{b}": n for (a, b), n in count.items()},
                "folding_counts": folding.get("counts"),
                "host_regions": [r for r in rows if r["placement"] == "host"],
                "host_ops": dict(host_ops),
                "boundary_values": boundaries,
                "host_kind_output_bytes": host_kind_output_bytes,
                "host_op_bytes": dict(host_op_bytes),
                "layout_rejection_reasons": dict(rejections),
                "layout_rejection_examples": rejection_examples,
                "slow_layout_virtual": slow,
                "region_330_350": [
                    {
                        "index": i,
                        "key": key,
                        "kind": dict(selected_by_id[key].metadata).get("kind"),
                        "ops": [node.op for node in region.nodes if node.effect == "pure"],
                        "shapes": [list(node.type.shape) for node in region.nodes if node.effect == "pure"],
                        "inputs": [list(node.type.shape) for node in region.nodes if node.effect == "input"],
                    }
                    for i, (key, region) in enumerate(outlined.regions)
                    if 330 <= i <= 350
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
