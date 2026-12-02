import hashlib

import torch
from m2m.capture.constant_masks import simplify_all_true_mask_roundtrips
from m2m.capture.trace import snapshot_exported_program
from smolvla_native_prefix_loader import get_model_and_inputs

program, inputs = get_model_and_inputs()
before = program.module()(*inputs)
print("BEFORE", len(list(program.graph.nodes)), flush=True)
print("CHANGE", simplify_all_true_mask_roundtrips(program), flush=True)
after = program.module()(*inputs)
print("EQUAL", all(torch.equal(a, b) for a, b in zip(before, after)), flush=True)
print("GRAPH", snapshot_exported_program(program, stage="original")["sha256"], flush=True)
print(
    "INDEX",
    sum(node.target == torch.ops.aten.index.Tensor for node in program.graph.nodes if node.op == "call_function"),
    flush=True,
)
for node in program.graph.nodes:
    if node.op == "call_function" and node.target == torch.ops.aten.index.Tensor:
        print("REMAINING_INDEX", node.name, [(n.name, str(n.target), n.args) for n in node.users], flush=True)
module = program.module()
for node in module.graph.nodes:
    node.meta.pop("_m2m_node_id", None)
    node.meta.pop("_m2m_origin_ids", None)
    custom = dict(node.meta.get("custom") or {})
    custom.pop("m2m_node_id", None)
    custom.pop("m2m_lineage", None)
    if custom:
        node.meta["custom"] = custom
    else:
        node.meta.pop("custom", None)
again = torch.export.export(module, inputs)
print(
    "REEXPORT", len(list(again.graph.nodes)), snapshot_exported_program(again, stage="original")["sha256"], flush=True
)
print(
    "INDEX2",
    sum(node.target == torch.ops.aten.index.Tensor for node in again.graph.nodes if node.op == "call_function"),
    flush=True,
)
print("EQUAL2", all(torch.equal(a, b) for a, b in zip(before, again.module()(*inputs))), flush=True)
