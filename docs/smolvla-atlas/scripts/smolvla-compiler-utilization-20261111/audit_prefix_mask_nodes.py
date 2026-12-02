from smolvla_native_prefix_loader import get_model_and_inputs

program, _ = get_model_and_inputs()
nodes = list(program.graph.nodes)
for index, node in enumerate(nodes):
    if node.op == "call_function" and node.target in (
        __import__("torch").ops.aten.index.Tensor,
        __import__("torch").ops.aten.index_put.default,
    ):
        print("MATCH", index, node.name, node.target, flush=True)
        for adjacent in nodes[max(index - 8, 0) : index + 18]:
            print(
                adjacent.name,
                adjacent.target,
                adjacent.args,
                adjacent.kwargs,
                "shape",
                getattr(adjacent.meta.get("val"), "shape", None),
                flush=True,
            )
