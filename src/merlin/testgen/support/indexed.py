"""Propose small PyTorch witnesses from static ports. Verify their maps independently."""

import numpy as np
import torch

from merlin.contracts.dataflow import handoffs
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.kernels import kernels
from merlin.testgen.qualification.indexed import check_domain, evaluate


class _Product(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a.int(), b.int())


class _Pointwise(torch.nn.Module):
    def __init__(self, kind: str, widen: bool) -> None:
        super().__init__()
        self.kind = kind
        self.widen = widen

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.widen:
            x, y = x.int(), y.int()
        if self.kind == "add":
            return x + y
        if self.kind == "sub":
            return x - y
        if self.kind == "minimum":
            return torch.minimum(x, y)
        if self.kind == "maximum":
            return torch.maximum(x, y)
        return x * y


class _Permute(torch.nn.Module):
    def __init__(self, eq):
        super().__init__()
        axes = eq.value.projection()
        self.order = tuple(axes.index(a) for a in eq.axes)

    def forward(self, x):
        return x.permute(self.order)


class _Reduction(torch.nn.Module):
    def __init__(self, eq):
        super().__init__()
        axes = eq.value.arguments[0].projection()
        if axes is None or len(axes) != len(set(axes)):
            raise ValueError("requires full, distinct reduction input axes")
        self.dims = tuple(axes.index(a) for a in eq.value.reductions)
        if tuple(a for a in axes if a not in eq.value.reductions) != eq.output.projection():
            raise ValueError("requires an explicit permutation after reduction")
        self.operation = eq.op
        types = eq.inputs[0].dtype, eq.output.tensor.dtype
        if self.operation != "sum" and types[0] != types[1]:
            raise ValueError("extremum must preserve its input type")
        if self.operation == "sum" and types != ("int8", "int32"):
            raise ValueError("requires a signed byte sum widened to int32")

    def forward(self, x):
        if self.operation == "min":
            return torch.amin(x, dim=self.dims)
        if self.operation == "max":
            return torch.amax(x, dim=self.dims)
        return torch.sum(x.int(), dim=self.dims, dtype=torch.int32)


class _Window(torch.nn.Module):
    def __init__(self, image):
        super().__init__()
        self.stride = (image[2][2], image[3][3])
        self.dilation = (image[2][5], image[3][6])
        if min(*self.stride, *self.dilation) < 1:
            raise ValueError("expected positive spatial steps")

    def forward(self, image, weight):
        return torch.nn.functional.conv2d(image.int(), weight.int(), stride=self.stride, dilation=self.dilation)


class _Repeat(torch.nn.Module):
    """A repeated tensor is one graph input, even when it supplies two ports."""

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, x):
        return self.operation(x, x)


class _Chain(torch.nn.Module):
    def __init__(self, first, second):
        super().__init__()
        self.first = first
        self.second = second

    def forward(self, *args):
        result = self.first(*args)
        return result, self.second(result)


def _probe(eq):
    check_domain(eq)
    if eq.op == "transpose":
        return "aten.permute.default", _Permute(eq)
    if eq.op in ("minimum", "maximum"):
        if {eq.numerical_policy, *eq.input_policies} != {"wrap"} or any(t.dtype != eq.output.tensor.dtype for t in eq.inputs):
            raise ValueError("expected same-width signed extrema")
        return f"aten.{eq.op}.default", _Pointwise(eq.op, widen=False)
    if eq.op in ("add", "sub", "mul"):
        result = eq.output.tensor.dtype, eq.numerical_policy
        widen = result == ("int32", "exact") and all(t.dtype == "int8" for t in eq.inputs)
        direct = result == ("float32", "fp32_rne") or (
            result[0] in ("int8", "int16", "int32", "int64") and result[1] == "wrap")
        if not widen and not (direct and all(t.dtype == result[0] for t in eq.inputs)):
            raise ValueError("requires exact byte widening, wrapping int8/16/32/64, or FP32 RNE")
        return f"aten.{eq.op}.Tensor", _Pointwise(eq.op, widen=widen)
    if eq.op in ("min", "max", "sum"):
        overload = "aten.sum.dim_IntList" if eq.op == "sum" else f"aten.a{eq.op}.default"
        return overload, _Reduction(eq)
    if eq.op == "max_zero":
        return "aten.relu.default", torch.nn.ReLU()
    if eq.op == "sum_product" and all(t.dtype == "int8" for t in eq.inputs):
        ranks = tuple(len(t.shape) for t in eq.inputs)
        if ranks in ((2, 2), (3, 3)):
            return "aten.matmul.default", _Product()
        if ranks == (4, 4) and len(eq.axes) == 7:
            return "aten.conv2d.default", _Window(eq.index_maps[0].coefficients)
    raise ValueError("no PyTorch witness for this indexed operation and port signature")


def _sample(kernel):
    rng = np.random.default_rng(0)
    values = {}
    for t in kernel.equation.inputs:
        if t.name not in values:
            if t.dtype == "float32":
                values[t.name] = rng.uniform(-3, 3, size=t.shape).astype(np.float32)
            else:
                values[t.name] = rng.integers(-3, 4, size=t.shape, dtype=t.dtype)
    eq = kernel.equation
    if eq.numerical_policy == "wrap" and eq.op in ("add", "sub", "mul"):
        # Distinguish modular arithmetic from saturation on the first element.
        for array, value in zip(values.values(), (np.iinfo(eq.output.tensor.dtype).max, -2 if eq.op == "sub" else 2), strict=False):
            array.flat[0] = value
    if eq.op in ("minimum", "maximum") and len(values) == 2:
        left, right = values.values()
        limits = np.iinfo(left.dtype)
        left.flat[0], right.flat[0] = limits.min, limits.max
        if min(left.size, right.size) >= 2:
            left.flat[1], right.flat[1] = limits.max, limits.min
    if eq.op in ("min", "max", "sum"):
        # The first reduction slice exposes zero-seeded extrema or accumulation in a byte.
        array, = values.values()
        axes = eq.value.arguments[0].projection()
        first = tuple(slice(None) if axis in eq.value.reductions else 0 for axis in axes)
        limits = np.iinfo(array.dtype)
        array[first] = limits.min if eq.op == "max" else limits.max
    return tuple(values.values())


def equation_outputs(kernel, arrays):
    """Evaluate all reads of one indexed kernel, reusing the argument for each repeated input."""
    names = [t.name for t in kernel.equation.inputs]
    by_name = dict(zip(dict.fromkeys(names), arrays, strict=True))
    return evaluate(kernel.equation, tuple(by_name[name] for name in names))


def generate_indexed(root, design, rows):
    from ..qualification.active_lanes import check_sample
    from .generate import capture_operator

    blocked = set(forbidden(design))
    tested = []
    for k in kernels(design):
        if k.writeback is not None:
            continue  # Stateful probes require both the updated accumulator and its projected readout.
        if k.equation.op == "fma":
            continue  # Checked in generate_fused, with no claim about a PyTorch lowering.
        row = {"source": "indexed", "mapping": k.name, "form": "single", "overload": "unresolved"}
        try:
            if k.instruction.partition(".")[0] in blocked:
                raise ValueError("instruction forbidden by experiment policy")
            row["overload"], module = _probe(k.equation)
            arrays = _sample(k)
            if k.registers:
                row["register_sample"] = check_sample(design, k, arrays)
            if len(arrays) != len(k.inputs):
                module = _Repeat(module)
        except ValueError as error:
            rows.append(dict(row, status="probe_refused", reason=str(error)))
            continue
        args = tuple(map(torch.from_numpy, arrays))
        case = capture_operator(root, design, row, module, args, arrays, len(rows),
                                expected=lambda kernel=k, inputs=arrays: [equation_outputs(kernel, inputs)])
        rows.append(case)
        if case["status"] == "checked":
            tested.append((k, module, case["overload"]))

    flow = design.software.get("dataflow")
    if not flow:
        return
    for first, producer, lhs in tested:
        for second, consumer, rhs in tested:
            if (set(second.inputs) != {first.output}
                    or len(set(second.equation.inputs)) != 1
                    or first.equation.output.tensor.shape != second.equation.inputs[0].shape
                    or first.equation.output.tensor.dtype != second.equation.inputs[0].dtype
                    or not handoffs(flow, {first.name}, {second.name})):
                continue
            row = {"source": "indexed", "mapping": first.name, "consumer": second.name,
                   "form": "connected", "overload": f"{lhs} + {rhs}"}
            arrays = _sample(first)
            if first.registers:
                row["register_sample"] = check_sample(design, first, arrays)
            args = tuple(map(torch.from_numpy, arrays))

            def expected(first=first, second=second, arrays=arrays):
                value = equation_outputs(first, arrays)
                return [value, equation_outputs(second, (value,))]

            rows.append(capture_operator(root, design, row, _Chain(producer, consumer), args, arrays,
                                         len(rows), expected=expected))
