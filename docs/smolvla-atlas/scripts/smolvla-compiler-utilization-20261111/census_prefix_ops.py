import collections
import sys

sys.argv = ["x", "--out-attention", "/dev/null", "--out-patch", "/dev/null"]
import derive_prefix_native_policies as d
import torch

capture, plan, _ = d.pinned_session()
stage, inputs = d.prefix_stage(capture)
ep = torch.export.export(stage.module.eval(), inputs)
c = collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")
for k, v in sorted(c.items()):
    if any(s in k for s in ("conv", "matmul", "bmm", "attention", "softmax", "mm", "linear", "einsum", "baddbmm")):
        print(v, k)
for n in ep.graph.nodes:
    if n.op == "call_function" and ("attention" in str(n.target) or "conv" in str(n.target)):
        print(
            n.name,
            n.target,
            [getattr(a, "meta", {}).get("val").shape if hasattr(a, "meta") else a for a in n.args][:4],
            n.kwargs,
            list((n.meta.get("nn_module_stack") or {}).values())[-1:],
        )
        break
