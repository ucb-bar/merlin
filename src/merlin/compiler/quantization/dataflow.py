"""Identify candidate inter-layer quantization sites in an exported PyTorch graph."""

import math
import operator

from merlin.common.digest import sha256_text
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


def _op(node):
    return str(node.target) if getattr(node, "op", None) == "call_function" else ""


def _float_shape(node):
    value = getattr(node, "meta", {}).get("val")
    if not getattr(value, "is_floating_point", lambda: False)():
        return ()
    return (
        tuple(value.shape) if all(type(d) is int and d > 0 for d in value.shape) else ()
    )


def _single_reader(node):
    return next(iter(node.users)) if len(node.users) == 1 else None


def attention_products(graph, *, admit=None, include_softmax=False):
    """Identify an explicit QK, softmax, PV pair, keeping the original mask and scale."""
    from m2m.quantize.attention import softmax_produced

    def one_consumer(value):
        # Export can insert a shape/dtype assertion before the cast to the PV dtype.
        return sum(_op(user) != "aten._assert_tensor_metadata.default" for user in value.users) == 1

    products = {"aten.matmul.default", "aten.bmm.default"}
    roles = {}
    for node in graph.nodes:
        if _op(node) not in products or not softmax_produced(node.args[0]):
            continue
        score = node.args[0]
        private = include_softmax and one_consumer(score)
        while _op(score) not in ("aten.softmax.int", "aten._softmax.default"):
            score = score.args[2 if _op(score) == "aten.where.ScalarSelf" else 0]
            private = private and one_consumer(score)
        shape = _float_shape(score)
        if len(shape) < 2 or score.args[1] not in (-1, len(shape) - 1):
            continue
        normalizer = score
        score = score.args[0]
        # Follow only the score path. Do not infer attention from two nearby
        # products, or cross into another product supplying the mask.
        while _op(score) in {
            "aten.to.dtype", "aten._to_copy.default", "aten.mul.Tensor", "aten.mul_.Tensor", "aten.div.Tensor",
            "aten.add.Tensor", "aten.where.ScalarOther", "aten.where.self", "aten.masked_fill.Scalar",
        }:
            score = score.args[1 if _op(score).startswith("aten.where.") else 0]
        if (_op(score) in products and _float_shape(score) == shape and _float_shape(node.args[0]) == shape
                and (admit is None or (admit(score) and admit(node)))):
            roles[score], roles[node] = "qk", "pv"
            if private:
                roles[normalizer] = "softmax"
    return roles


def _conv_output(node, constants):
    """Recognize a foldable inference batch norm's value result and optional ReLU."""
    nxt = _single_reader(node)
    if (
        _op(nxt) == "aten._native_batch_norm_legit_no_training.default"
        and nxt.args[0] is node
    ):
        if any(arg not in constants for arg in nxt.all_input_nodes if arg is not node):
            return None
        extract = _single_reader(nxt)
        if not extract or extract.target != operator.getitem or extract.args[1] != 0:
            return None
        node = extract
    nxt = _single_reader(node)
    return nxt if _op(nxt) == "aten.relu.default" else node


def analyze_graph(design, mapping, program, base):
    graph = program.graph
    signature = program.graph_signature
    immutable = set(signature.inputs_to_parameters) | set(
        signature.inputs_to_lifted_tensor_constants
    )
    immutable.update(
        k
        for k, v in signature.inputs_to_buffers.items()
        if v not in signature.buffers_to_mutate.values()
    )
    constants = {
        n for n in graph.nodes if n.op == "placeholder" and n.name in immutable
    }
    contractions = set()
    for node in graph.nodes:
        kind = _op(node)
        if (
            kind not in ("aten.conv2d.default", "aten.linear.default")
            or node.args[1] not in constants
        ):
            continue
        weight = _float_shape(node.args[1])
        activation = _float_shape(node.args[0])
        if not activation or len(weight) != (4 if kind == "aten.conv2d.default" else 2):
            continue
        if kind == "aten.conv2d.default" and (
            len(activation) != 4 or weight[1] != activation[1]
        ):
            continue
        if kind == "aten.linear.default" and weight[1] != activation[-1]:
            continue
        if bounded_signed_dot(design, mapping, math.prod(weight[1:])):
            contractions.add(node)
    sites = {
        "shared_grid_add": [],
        "integer_global_mean": [],
        "narrow_before_max_pool": [],
    }
    report = {
        "graph_sha256": sha256_text(str(graph)),
        "sites": sites,
        "contraction_exits": {},
    }
    if not base.get("epilogue", {}).get("exits", {}).get("requant"):
        return report
    # Resolve residual-to-residual edges from consumers back to producers.
    # A wide graph output or an unknown reader breaks shared-grid closure.
    closed = set()
    means = set()

    def grid_reader(user, value):
        if user in closed:
            return value in user.args[:2]
        return (user in means or user in contractions) and user.args[0] is value

    for node in reversed(list(graph.nodes)):
        op = _op(node)
        if op == "aten.add.Tensor":
            lhs, rhs = node.args[:2]
            shape = _float_shape(lhs)
            if (
                shape
                and shape == _float_shape(rhs) == _float_shape(node)
                and node.kwargs.get("alpha", 1) == 1
                and lhs.meta["val"].dtype == rhs.meta["val"].dtype
                and bounded_signed_dot(design, mapping, 2)
            ):
                # A new shared scale makes integer addition possible. Keep externally
                # observed wide values intact; closure is checked again at annotation.
                out = _single_reader(node)
                last = out if _op(out) == "aten.relu.default" else node
                if last.users and all(grid_reader(u, last) for u in last.users):
                    closed.add(node)
                    sites["shared_grid_add"].append(
                        {
                            "site": node.name,
                            "shape": list(shape),
                            "relu": last is not node,
                        }
                    )
        elif op == "aten.adaptive_avg_pool2d.default":
            shape = _float_shape(node.args[0])
            if len(shape) == 4 and tuple(node.args[1]) == (1, 1):
                window = math.prod(shape[-2:])
                if bounded_signed_dot(design, mapping, window):
                    means.add(node)
                    sites["integer_global_mean"].append(
                        {
                            "site": node.name,
                            "shape": list(shape),
                            "window_elements": window,
                            "weight_elements": window,
                            "macs": math.prod(shape),
                        }
                    )
        elif node in contractions:
            last = _conv_output(node, constants)
            pool = _single_reader(last) if last is not None else None
            if _op(pool) != "aten.max_pool2d.default" or pool.args[0] is not last:
                continue
            padding = (
                pool.args[3]
                if len(pool.args) > 3
                else pool.kwargs.get("padding", (0, 0))
            )
            # Framework max pooling pads with -infinity. Zero is equivalent on a
            # ReLU output. All other padded cases need a separate numerical proof.
            if any(padding) and _op(last) != "aten.relu.default":
                continue
            if (
                not _float_shape(pool)
                or not pool.users
                or not all(grid_reader(u, pool) for u in pool.users)
            ):
                continue
            sites["narrow_before_max_pool"].append(
                {
                    "producer": node.name,
                    "operator": op.split(".")[1],
                    "pool": pool.name,
                    "padding": list(padding),
                    "nonnegative_input": _op(last) == "aten.relu.default",
                }
            )
    for rows in sites.values():
        rows.reverse()
    pooled = {r["producer"] for r in sites["narrow_before_max_pool"]}
    for node in graph.nodes:
        if node not in contractions:
            continue
        last = _conv_output(node, constants)
        if node.name in pooled or (
            last is not None
            and last.users
            and all(grid_reader(u, last) for u in last.users)
        ):
            report["contraction_exits"][node.name] = "requant"
        else:
            report["contraction_exits"][node.name] = "accumulator"
    return report
