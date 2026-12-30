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


class _Window(torch.nn.Module):
    def __init__(self, image):
        super().__init__()
        self.stride = (image[2][2], image[3][3])
        self.dilation = (image[2][5], image[3][6])
        if min(*self.stride, *self.dilation) < 1:
            raise ValueError("expected positive spatial steps")

    def forward(self, image, weight):
        return torch.nn.functional.conv2d(image.int(), weight.int(), stride=self.stride, dilation=self.dilation)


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
            values[t.name] = rng.integers(-3, 4, size=t.shape, dtype=t.dtype)
    return tuple(values[t.name] for t in kernel.equation.inputs)


def generate_indexed(root, design, rows):
    from .generate import capture_operator

    blocked = set(forbidden(design))
    tested = []
    for k in kernels(design):
        row = {"source": "indexed", "mapping": k.name, "form": "single", "overload": "unresolved"}
        try:
            if k.instruction.partition(".")[0] in blocked:
                raise ValueError("instruction forbidden by experiment policy")
            row["overload"], module = _probe(k.equation)
            arrays = _sample(k)
        except ValueError as error:
            rows.append(dict(row, status="probe_refused", reason=str(error)))
            continue
        args = tuple(map(torch.from_numpy, arrays))
        case = capture_operator(root, design, row, module, args, arrays, len(rows),
                                expected=lambda kernel=k, inputs=arrays: [evaluate(kernel.equation, inputs)])
        rows.append(case)
        if case["status"] == "checked":
            tested.append((k, module, case["overload"]))

    flow = design.software.get("dataflow")
    if not flow:
        return
    for first, producer, lhs in tested:
        for second, consumer, rhs in tested:
            if (second.inputs != (first.output,)
                    or first.equation.output.tensor.shape != second.equation.inputs[0].shape
                    or first.equation.output.tensor.dtype != second.equation.inputs[0].dtype
                    or not handoffs(flow, {first.name}, {second.name})):
                continue
            row = {"source": "indexed", "mapping": first.name, "consumer": second.name,
                   "form": "connected", "overload": f"{lhs} + {rhs}"}
            arrays = _sample(first)
            args = tuple(map(torch.from_numpy, arrays))

            def expected(first=first, second=second, arrays=arrays):
                value = evaluate(first.equation, arrays)
                return [value, evaluate(second.equation, (value,))]

            rows.append(capture_operator(root, design, row, _Chain(producer, consumer), args, arrays,
                                         len(rows), expected=expected))
