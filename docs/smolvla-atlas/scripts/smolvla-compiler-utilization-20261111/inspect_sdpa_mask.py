import json
import sys

import derive_prefix_native_policies as d
import torch
from m2m.capture.constant_masks import reexport_static_mask_view

capture, plan, _ = d.pinned_session()
stage, inputs = d.prefix_stage(capture)
ep = torch.export.export(stage.module.eval(), inputs)
ep, _ = reexport_static_mask_view(ep, inputs, expected_rewrites=1)
sd = [n for n in ep.graph.nodes if n.op == "call_function" and n.target == d.SDPA]
print("sdpa", len(sd), "masks distinct", len({n.args[3] for n in sd}))


def show(node, depth=0, seen=set()):
    if depth > 14 or not isinstance(node, torch.fx.Node) or node in seen:
        return
    seen.add(node)
    val = node.meta.get("val")
    print(
        "  " * depth,
        node.name,
        node.op,
        node.target,
        [a.name if isinstance(a, torch.fx.Node) else a for a in node.args][:5],
        getattr(val, "shape", None),
        getattr(val, "dtype", None),
    )
    for a in node.args:
        if isinstance(a, (list, tuple)):
            for b in a:
                show(b, depth + 1, seen)
        else:
            show(a, depth + 1, seen)


show(sd[0].args[3])
