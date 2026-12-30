"""Tensor expressions for matching exported PyTorch graphs.

These are source patterns. Expanded nodes from a single ATen site retain that
identity: their presence does not authorize splitting a fused numerical operation.
"""

from dataclasses import dataclass
from math import isfinite

import torch
from torch.fx import Node
from torch.fx.operator_schemas import normalize_function

Attr = int | float | str | bool | tuple[int, ...]


@dataclass(frozen=True)
class Expression:
    id: str
    op: str
    inputs: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    attrs: dict[str, Attr]
    source: str
    site: str


@dataclass(frozen=True)
class Refusal:
    id: str
    op: str
    reason: str


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Expression, ...]
    outputs: tuple[str, ...]
    refusals: tuple[Refusal, ...]

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(n.id for n in self.nodes if n.op == "input")


def _tensor(node: Node) -> torch.Tensor:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError("expected a single strided tensor")
    if any(type(d) is not int or d <= 0 for d in value.shape):
        raise ValueError("expected static positive dimensions")
    return value


def _axes(values: list[int], rank: int) -> tuple[int, ...]:
    if any(type(i) is not int or not -rank <= i < rank for i in values):
        raise ValueError("invalid or dynamic dimension")
    result = tuple(i % rank for i in values)
    if len(set(result)) != len(result):
        raise ValueError("repeated dimension")
    return result


def _pair(values: list[int], minimum: int = 1) -> tuple[int, int]:
    if len(values) != 2 or any(type(x) is not int or x < minimum for x in values):
        raise ValueError("expected two static spatial dimensions")
    return values[0], values[1]


def _window(image: Node, weight: Node, *, stride: list[int], padding: str | list[int],
            dilation: list[int], groups: int, transposed: bool = False,
            output_padding: tuple[int, ...] = ()) -> dict[str, Attr]:
    kernel = _tensor(weight).shape
    if transposed or any(output_padding) or len(kernel) != 4 or _tensor(image).ndim != 4:
        raise ValueError("expected batched forward 2D convolution")
    if type(groups) is not int or groups <= 0:
        raise ValueError("expected a positive static group count")
    step, spacing = _pair(stride), _pair(dilation)
    # NCHW / OIHW source tensors. Padding follows Window2D (top, left, bottom, right).
    if padding == "same":
        if step != (1, 1):
            raise ValueError("same padding requires unit stride")
        h, w = ((k - 1) * d for k, d in zip(kernel[2:], spacing, strict=True))
        edges = (h // 2, w // 2, h - h // 2, w - w // 2)
    elif padding == "valid":
        edges = (0, 0, 0, 0)
    elif isinstance(padding, str):
        raise ValueError("unsupported padding mode")
    else:
        edges = _pair(padding, 0) * 2
    return {"stride": step, "padding": edges, "dilation": spacing, "groups": groups}


def _site(node: Node, values: dict[str, Expression]) -> tuple[Expression, ...]:
    if node.op == "placeholder":
        t = _tensor(node)
        return (Expression(node.name, "input", (), tuple(t.shape), str(t.dtype).removeprefix("torch."),
                           {}, "placeholder", node.name),)
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        raise ValueError("expected functional ATen")
    source = str(node.target)
    bound = normalize_function(node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True)
    if not bound or bound.args:
        raise ValueError("cannot bind operator schema")
    args = dict(bound.kwargs)
    if source == "aten._assert_tensor_metadata.default":
        t = _tensor(args.pop("a"))
        actual = {"size": list(t.shape), "stride": list(t.stride()), "dtype": t.dtype, "layout": t.layout, "device": t.device}
        if any(k not in actual or (v is not None and actual[k] != v) for k, v in args.items()):
            raise ValueError("unproved metadata assertion")
        return ()

    t = _tensor(node)
    shape, dtype = tuple(t.shape), str(t.dtype).removeprefix("torch.")
    if "input" not in args:
        raise ValueError("unsupported ATen overload")
    x = args.pop("input")
    if source == "aten.where.ScalarSelf":
        condition, other = args.pop("condition"), args.pop("other")
        if args or type(x) not in (int, float) or not isfinite(x):
            raise ValueError("unsupported scalar selection")
        return (Expression(node.name, "where", (condition.name, other.name), shape, dtype,
                           {"scalar": x}, source, node.name),)
    lhs = values[x.name]
    rank = len(lhs.shape)
    emitted: list[Expression] = []

    def emit(op: str, *operands: str, suffix: str = "", dims: tuple[int, ...] = shape,
             element: str = dtype, attrs: dict[str, Attr] | None = None) -> str:
        key = str(node.name) + suffix
        emitted.append(Expression(key, op, operands, dims, element, attrs or {}, source, node.name))
        return key

    match source:
        case "aten.mm.default" | "aten.bmm.default" | "aten._int_mm.default":
            emit("matmul", x.name, args.pop("mat2").name)
        case "aten.matmul.default":
            emit("matmul", x.name, args.pop("other").name)
        case "aten.linear.default" | "aten.addmm.default":
            if source == "aten.linear.default":
                weight, bias = args.pop("weight"), args.pop("bias")
                w = values[weight.name]
                if len(w.shape) != 2:
                    raise ValueError("expected a matrix weight")
                a = x.name
                b = emit("permute", w.id, suffix=".transpose", dims=w.shape[::-1],
                         element=w.dtype, attrs={"axes": (1, 0)})
            else:
                if args.pop("alpha") != 1 or args.pop("beta") != 1:
                    raise ValueError("scaled addmm")
                a, b, bias = args.pop("mat1").name, args.pop("mat2").name, x
            product = emit("matmul", a, b, suffix=".product" if bias is not None else "")
            if bias is not None:
                emit("add", product, bias.name)
        case "aten.conv2d.default" | "aten.conv2d.padding" | "aten.convolution.default":
            weight, bias = args.pop("weight"), args.pop("bias")
            attrs = _window(x, weight, **args)
            args.clear()
            operands = (x.name, weight.name) + (() if bias is None else (bias.name,))
            emit("conv2d", *operands, attrs=attrs)
        case "aten.zeros_like.default":
            if any(v is not None and v is not False for v in args.values()):
                raise ValueError("expected default zeros_like options")
            args.clear()
            emit("zeros_like", x.name)
        case "aten.maximum.default" | "aten.minimum.default":
            emit(source.split(".")[1], x.name, args.pop("other").name)
        case "aten.relu.default":
            emit("relu", x.name)
        case "aten.add.Tensor" | "aten.sub.Tensor" | "aten.mul.Tensor" | "aten.add.Scalar" | "aten.mul.Scalar":
            if args.pop("alpha", 1) != 1:
                raise ValueError("scaled addition or subtraction")
            other, op = args.pop("other"), source.split(".")[1]
            if isinstance(other, Node):
                emit(op, x.name, other.name)
            elif type(other) in (int, float) and isfinite(other):
                emit(op, x.name, attrs={"scalar": other})
            else:
                raise ValueError("expected tensor or finite scalar")
        case ("aten.sum.dim_IntList" | "aten.sum.default" | "aten.mean.dim" | "aten.mean.default"
              | "aten.amax.default" | "aten.amin.default"):
            axes = _axes(args.pop("dim", None) or list(range(rank)), rank)
            if (explicit := args.pop("dtype", None)) is not None and explicit != t.dtype:
                raise ValueError("inconsistent reduction dtype")
            emit(source.split(".")[1], x.name, attrs={"axes": axes, "keepdim": args.pop("keepdim", False)})
        case "aten.permute.default" | "aten.transpose.int" | "aten.t.default":
            if "dims" in args:
                axes = _axes(args.pop("dims"), rank)
            else:
                order = list(range(rank))
                if "dim0" in args:
                    i, j = args.pop("dim0"), args.pop("dim1")
                    order[i], order[j] = order[j], order[i]
                else:
                    order.reverse()
                axes = tuple(order)
            if len(axes) != rank or tuple(lhs.shape[i] for i in axes) != shape:
                raise ValueError("inconsistent permutation")
            emit("permute", x.name, attrs={"axes": axes})
        case "aten.view.default" | "aten.reshape.default" | "aten._unsafe_view.default":
            dims = args.pop("size" if "size" in args else "shape")
            if any(type(d) is not int for d in dims):
                raise ValueError("dynamic reshape")
            emit("reshape", x.name)
        case "aten.to.dtype" | "aten._to_copy.default":
            options = {"layout", "device", "pin_memory", "memory_format", "copy", "non_blocking"}
            if (args.pop("dtype") != t.dtype or args.keys() - options
                    or any(v is not None and v is not False for v in args.values())):
                raise ValueError("expected a dtype-only conversion")
            args.clear()
            emit("cast", x.name)
        case _ if lhs.dtype == "bfloat16" and not args and torch.Tag.pointwise in node.target.tags:
            emit("unary", x.name)
        case _:
            raise ValueError("unsupported ATen overload")
    if args:
        raise ValueError(f"unsupported arguments {sorted(args)}")
    return tuple(emitted)


def normalize(exported: torch.export.ExportedProgram) -> Graph:
    """Keep independently understood subgraphs and explain every unavailable output."""
    values: dict[str, Expression] = {}
    outputs: list[str] = []
    refusals: list[Refusal] = []
    for node in exported.graph.nodes:
        if isinstance(node.target, torch._ops.OpOverload) and node.target._schema.is_mutable:
            # An apparently independent branch can read an alias of the mutated input.
            return Graph((), (), (Refusal(node.name, str(node.target), "mutable ATen graph"),))
    for node in exported.graph.nodes:
        try:
            if node.op == "output":
                for item, spec in zip(node.args[0], exported.graph_signature.output_specs, strict=True):
                    if spec.kind.name != "USER_OUTPUT" or not isinstance(item, Node):
                        refusals.append(Refusal(node.name, "output", f"unsupported {spec.kind.name} or constant"))
                    elif item.name in values:
                        outputs.append(item.name)
                continue
            if missing := [x.name for x in node.all_input_nodes if x.name not in values]:
                raise ValueError(f"unavailable inputs {missing}")
            for expression in _site(node, values):
                values[expression.id] = expression
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
            refusals.append(Refusal(node.name, str(node.target), str(error)))
    return Graph(tuple(values.values()), tuple(outputs), tuple(refusals))
