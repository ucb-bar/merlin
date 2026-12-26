"""Find the computations inside each ATen operator, by lowering it.

An operator such as ``aten.var`` is larger than one hardware operation. ``operator_table`` calls every operator with the
inputs of PyTorch's own tests, lowers the call with model2MLIR and takes the program apart
(:mod:`merlin.compiler.discovery.steps`)::

    {"aten.var.dim": {"whole": ["reduce_variance"], "decomposed": True,
                      "lowerings": [[{"computation": "reduce_sum", "mlir": "linalg.reduce"}, ...]]}, ...}

``whole`` lists the computations that equal the operator, from :mod:`merlin.testgen.support.aten`. ``lowerings`` has one
list of steps for each way that the sample calls are lowered, since a flag may change the computation. An empty list means
that nothing is computed while the program runs.

model2MLIR has no rule for every operator. ``decomposed`` marks one that it can only lower after PyTorch has split it into
smaller operators. An operator that is still left is a step of its own, with ``aten`` in place of ``mlir``. It is a named
computation if the table links it to one. An operator without ``lowerings`` has a ``reason``.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import islice
import logging
import re

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from merlin.contracts.isa.computations import COMPUTATIONS

from .aten import ERRORS, aten_table, in_children, operators
from merlin.compiler.discovery.steps import steps

SAMPLES, SPARE, LARGEST = 3, 3, 4096      # lowered calls of each operator, more in case some fail, elements of a tensor


class _Recorder(TorchDispatchMode):
    """Keep a few calls of each operator, with different ranks and options."""

    def __init__(self, names):
        super().__init__()
        self.names, self.calls = names, defaultdict(dict)

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if str(function) in self.names:
            self.keep(str(function), (tuple(args), dict(kwargs or {})))
        return function(*args, **(kwargs or {}))

    def try_out(self, name, args, kwargs):
        """An operator that PyTorch splits before it gets here: does it take the arguments of the tested function?"""
        if len(self.calls[name]) < SAMPLES + SPARE:
            reductions = {"none": 0, "mean": 1, "sum": 2}
            kwargs = {key: reductions.get(value, value) if key == "reduction" else value for key, value in kwargs.items()}
            try:
                function = _overload(name)
                if any(isinstance(value, torch.Tensor) and "Tensor" not in str(argument.type)
                       for argument, value in zip(function._schema.arguments, args, strict=False)):
                    return
                function(*args, **kwargs)
            except ERRORS:
                return
            self.keep(name, (args, kwargs))

    def keep(self, name, call):
        kept = self.calls[name]
        if len(kept) < SAMPLES + SPARE:
            tensors = [value for value in tree_flatten(call)[0] if isinstance(value, torch.Tensor)]
            key = repr(tree_map(lambda v: (v.dim(), v.dtype) if isinstance(v, torch.Tensor) else v, call))
            if all(t.layout == torch.strided and not t.is_complex() and 0 < t.numel() <= LARGEST for t in tensors):
                kept.setdefault(key, tree_map(lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, call))


def _overload(name):
    _, function, overload = name.split(".")
    return getattr(getattr(torch.ops.aten, function), overload)


def sample_calls(names):
    """{operator: [(args, kwargs), ...]}, from PyTorch's list of tested functions and its samples: every operator that such a
    function calls, and operators of the same name that take the same arguments."""
    try:
        from torch.testing._internal.common_methods_invocations import op_db
    except ModuleNotFoundError as error:
        raise ValueError(f"PyTorch's sample inputs need the package {error.name}; install model2mlir[coverage]") from error
    recorder, functions = _Recorder(names), defaultdict(list)
    for name in sorted(names):
        functions[name.split(".")[1]].append(name)
    for tested in op_db:
        same = {tested.aten_name, *(name.replace(".", "_").removeprefix("nn_functional_") for name in (
            tested.name, *(alias.name for alias in tested.aliases)))}
        for dtype in (torch.float32, torch.int32):
            if dtype not in tested.supported_dtypes("cpu"):
                continue
            torch.manual_seed(0)
            try:
                for sample in islice(tested.sample_inputs("cpu", dtype, requires_grad=False), 2 * SAMPLES):
                    with torch.no_grad(), recorder:
                        tested.op(sample.input, *sample.args, **sample.kwargs)
                    for name in (name for function in sorted(filter(None, same)) for name in functions[function]):
                        recorder.try_out(name, (sample.input, *sample.args), sample.kwargs)
            except Exception:       # a sample that this build of PyTorch cannot run
                continue
    return {name: list(calls.values()) for name, calls in recorder.calls.items() if calls}


class _Call(torch.nn.Module):
    """One call as a model. Its tensors are the inputs, everything else is fixed."""

    def __init__(self, function, call):
        super().__init__()
        self.function, (self.leaves, self.tree) = function, tree_flatten(call)
        self.inputs = tuple(leaf.contiguous().clone() for leaf in self.leaves if isinstance(leaf, torch.Tensor))

    def forward(self, *tensors):
        given = iter(tensors)
        args, kwargs = tree_unflatten(
            [next(given) if isinstance(leaf, torch.Tensor) else leaf for leaf in self.leaves], self.tree)
        return self.function(*args, **kwargs)


def _lowered(function, call, rules):
    from m2m.api import convert

    model = _Call(function, call)
    exported = torch.export.export(model, model.inputs)
    return steps(convert(exported.run_decompositions(rules) if rules else exported, model.inputs).module)


def _open(found):
    """Does the program still call an operator, or do something without a name?"""
    return any(step["computation"] is None for step in found)


def _tensors(call):
    """The arguments that the search has used, in the precision that models use."""
    return tree_map(lambda v: torch.from_numpy(v.astype(np.float32) if v.dtype == np.float64 else v)
                    if isinstance(v, np.ndarray) else v, call)


def operator_table(table, calls, names=None, processes=4):
    """The steps of every operator that has a sample call. ``table`` and ``calls`` come from ``aten_table``."""
    from m2m.ir.decompositions import DECOMPOSITION_TABLE
    from torch._decomp import decomposition_table

    by_name = {operator.name: operator for operator in operators() if names is None or operator.name in names}
    whole = defaultdict(list)
    for computation, entries in table.items():
        for entry in entries:
            whole[entry["op"]].append(computation)
    samples = sample_calls(set(by_name))
    for name in calls.keys() - samples.keys():
        samples[name] = [((), _tensors(calls[name]))]
    # An operator that the table or model2MLIR knows stays as it is.
    rules = {operator: rule for operator, rule in decomposition_table.items()
             if isinstance(operator, torch._ops.OpOverload) and operator.namespace == "aten"
             and str(operator) not in whole and _full_name(operator) not in {*whole, *DECOMPOSITION_TABLE}}

    def work(name):
        logging.disable(logging.CRITICAL)
        row, ways, lowered = {"lowerings": []}, (None, rules), 0
        for call in samples[name]:
            if lowered == SAMPLES:
                break
            for extra in ways:
                try:
                    found = _lowered(by_name[name].call, call, extra)
                except Exception as error:      # both may refuse an operator, each in its own way
                    row["reason"] = f"{type(error).__name__}: {error}"[:200]
                    continue
                if not _open(found) or extra:
                    if extra:
                        row["decomposed"], ways = True, (rules,)
                    row["lowerings"] += [found] if found not in row["lowerings"] else []
                    lowered += 1
                    break
        return row

    found = in_children([name for name in by_name if samples.get(name)], work, processes, 180)
    rows = {name: found.get(name) or {"lowerings": [], "reason": "PyTorch or model2MLIR did not return" if name in found
                                      else "no sample call"} for name in by_name}
    return {name: _finished(name, rows, whole) for name in by_name}


def _full_name(operator):
    return f"aten.{operator._schema.name.partition('::')[2]}.{operator._overloadname}"


def _called(target, name, rows, whole, called):
    """What a call that model2MLIR has left in the program computes."""
    if target.startswith("prims_"):         # PyTorch's own building blocks, which mostly have the name of an operator
        plain = target.removeprefix("prims_").removesuffix("_default")
        if plain in COMPUTATIONS:
            return [{"computation": plain, "aten": target}]
        target = f"aten_{plain}_default"
    plain = re.sub(r"_\d+$", "", target)        # the second call of an operator has a number behind its name
    other = called.get(target) or called.get(f"{target}_default") or called.get(plain) or target
    if whole.get(other):
        return [{"computation": whole[other][0], "aten": other}]
    inside = rows[other]["lowerings"] if other in rows and other != name else []
    return inside[0] if inside and not _open(inside[0]) else [{"computation": None, "aten": other}]


def _finished(name, rows, whole):
    """The row of an operator, with every call of another operator replaced by what that one computes."""
    called = {row.replace(".", "_"): row for row in rows}
    lowerings = []
    for found in rows[name]["lowerings"]:
        parts = []
        for step in found:
            if step["computation"] is None and step["mlir"].startswith("@"):
                parts += _called(step["mlir"][1:], name, rows, whole, called)
            else:
                parts.append(step)
        parts = [step for i, step in enumerate(parts) if step not in parts[:i]]
        lowerings += [parts] if parts not in lowerings else []
    row = {"whole": whole.get(name, []), "lowerings": lowerings}
    if rows[name].get("decomposed"):
        row["decomposed"] = True
    if not lowerings:
        row["reason"] = rows[name].get("reason", "")
    return row


def _every(found):
    """A step, everything inside it, and the other names that fit it: (computation, step)."""
    for step in found:
        for name in (step["computation"], *step.get("also", ())):
            if name:
                yield name, step
        yield from _every(step.get("made_of", ()))


def computation_table(processes=4):
    """Both directions: what each computation is linked to, and what each operator consists of::

        {"computations": {"exp": {"mlir": ["math.exp"], "whole": [the entries of aten_table], "part_of": ["aten.softmax.int",
                                  ...]}, ...}, "operators": {...}, "crashed": [...]}
    """
    table, crashed, calls = aten_table(processes=processes)
    rows = operator_table(table, calls, processes=processes)
    mlir, part_of = defaultdict(set), defaultdict(set)
    for operator, row in rows.items():
        for name, step in _every(step for found in row["lowerings"] for step in found):
            if name not in row["whole"]:
                part_of[name].add(operator)
            if step.get("mlir") and name == step["computation"]:
                mlir[name].add(step["mlir"])
    return {"computations": {name: {"mlir": sorted(mlir[name]), "whole": entries, "part_of": sorted(part_of[name])}
                             for name, entries in table.items()}, "operators": rows, "crashed": crashed}
