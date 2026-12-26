"""The steps of an operation (:mod:`.operations`) with what a row leaves out: what each one takes and what its value is called.

``flow`` lists them, and everything that reads steps starts from there. ``check`` refuses steps that do not fit together.
``SHOWN`` has the attributes that the index lists and the formats of a row say already, ``NAMED`` those that name indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import re

from .computations import (
    COMPUTATIONS, CONTRACTION, CONVERSION, CONVOLUTION, ELEMENTWISE, MOVEMENT, POOLING, REDUCTION, TRUTH,
)
from .effect_expression import EffectError, Expr

FIELDS = {"kind", "inputs", "attributes", "result"}
LOOKUPS = {"take", "gather", "embedding"}
RESIZED = {"slice", "repeat", "pad", "pad_reflect", "pad_edge"}
KEPT = {"copy", "transpose", "broadcast", "expand_dims", "fill", "reverse", "roll", "tril", "triu", "sort", "argsort", "softmax",
        "log_softmax"}
SHOWN = {("transpose", "axes"), ("expand_dims", "axis"), ("broadcast", "shape"), ("fill", "shape"), ("reshape", "shape"),
         ("cast", "dtype"), ("bitcast", "dtype")}
NAMED = {"axis", "axes"}

_parse = lru_cache(maxsize=1024)(Expr)


@dataclass(frozen=True)
class Step:
    """``inputs`` are operands of the row and values of earlier steps, ``result`` is a result of the row or a name for the value.
    ``axes`` has {index: size} of the value, or None if the index lists do not tell. ``changed`` has {index of the first input:
    index of the axis with the new size, or None if it is gone}."""
    kind: str
    inputs: tuple[str, ...]
    attributes: dict
    result: str
    axes: dict | None = None
    changed: dict = field(default_factory=dict)


def kinds(operation):
    """The kinds of computation an operation does, in order."""
    return [step.get("kind") if isinstance(step, dict) else step for step in _listed(operation)]


def _listed(operation):
    return operation.get("steps") or [operation["kind"]]


def flow(operation):
    """The steps of an operation, each with its inputs and the name of its value. Of two results that no step names, the last step
    gives the second one and the step before it the first."""
    rows = [step if isinstance(step, dict) else {"kind": step} for step in _listed(operation)]
    operands, results = operation["operands"], operation["results"]
    named, numbers = {row.get("result") for row in rows}, set().union(*(_operands_in(row, operands) for row in rows))
    free = [name for name in operands if name not in (*results, operation.get("init"))]
    axes = {name: {index: index for index in operands[name]} if all(map(str.isidentifier, operands[name])) else None
            for name in free}
    free, found, last = [name for name in free if name not in numbers], [], ()
    for place, row in enumerate(rows):
        function, inputs = COMPUTATIONS[row["kind"]], row.get("inputs")
        if inputs is None:
            inputs = [*last, *free[:max(len(function.operands) - function.optional - len(last), 0)]]
            if function.group == CONVERSION and "scale" in free and "scale" not in inputs:
                inputs.append("scale")
        free = [name for name in free if name not in inputs]
        later = len(rows) - 1 - place
        target = results[-1 - later] if later < len(results) and results[-1 - later] not in named else None
        result, attributes = row.get("result") or target or f"#{place}", row.get("attributes", {})
        goal = operands[result if result in results else results[-1]]
        shape, changed = _shape(row["kind"], [axes.get(name) for name in inputs], attributes, goal)
        found.append(Step(row["kind"], tuple(inputs), attributes, result, shape, changed))
        axes[result], last = shape, (result,)
    return found


def plain(operation):
    """Do the steps follow each other as in a row of bare names, on numbers only? A compiler is only offered such rows: a placed
    operation lists what it computes, but not which step takes which operand, an attribute or a mask."""
    def order(row):
        read = [name for name in row["operands"] if name not in row["results"]]
        places = {name: place for place, name in enumerate([*read, *(step.result for step in flow(row))])}
        return [([places[name] for name in step.inputs], step.axes) for step in flow(row)]

    return not any(
        set(step.attributes) - {"axes"} or any(":bool" in role for _, role in zip(step.inputs, COMPUTATIONS[step.kind].operands))
        for step in flow(operation)) and order(operation) == order({**operation, "steps": kinds(operation)})


def steady(operation):
    """The steps of an operation without a pad that its arguments can turn off."""
    return [step for step in flow(operation) if step.kind != "pad" or any(
        type(leaf) is int and leaf for name, leaf in _leaves(step.attributes) if name == "amounts")]


def _leaves(attributes):
    """Every value in the attributes of a step, except the names of indices."""
    for name, value in attributes.items():
        if name not in NAMED:
            groups = value.values() if isinstance(value, dict) else [value]
            yield from ((name, leaf) for group in groups for leaf in (group if isinstance(group, (list, tuple)) else [group]))


def _operands_in(row, operands):
    return {leaf for _, leaf in _leaves(row.get("attributes", {})) if leaf in operands}


def _shape(kind, inputs, attributes, goal):
    """({index: size} of a value, ``Step.changed``). ``goal`` has the indices of the result."""
    group, given = COMPUTATIONS[kind].group, attributes.get("axes", attributes.get("axis"))
    if group in (CONTRACTION, CONVOLUTION):
        return {index: index for index in goal}, {}
    if None in inputs or not inputs:
        return None, {}
    whole = {index: size for shape in reversed(inputs) for index, size in shape.items()}
    if group in (ELEMENTWISE, CONVERSION) or kind in KEPT or kind.startswith("cumulative"):
        return whole, {}
    if group == REDUCTION or kind == "extract":
        gone = set(whole) - set(goal) if given is None else {given} if isinstance(given, str) else {*given}
        return {index: size for index, size in whole.items() if index not in gone}, {}
    if kind in LOOKUPS and len(inputs) == 2:
        gone = given or next(iter(inputs[0]), None)
        return {index: size for index, size in inputs[0].items() if index != gone} | inputs[1], {gone: None}
    if kind in RESIZED or group == POOLING:
        sizes = _resized(kind, inputs[0], attributes)
        fresh = iter([index for index in goal if index not in whole])
        changed = {index: index if index in goal else next(fresh, index) for index in sizes}
        return {changed.get(index, index): sizes.get(index, size) for index, size in whole.items()}, changed
    return None, {}


def _resized(kind, axes, attributes):
    """The new size of each axis that a step makes longer or shorter."""
    axis = attributes.get("axis")
    if kind == "slice":
        start, stop, step = (attributes.get(name, other) for name, other in (("start", 0), ("stop", axes.get(axis)), ("step", 1)))
        return {axis: f"(({stop}) - ({start}) + ({step}) - 1) // ({step})"}
    if kind == "repeat":
        return {axis: f"({axes.get(axis)}) * ({attributes['repeats']})"}
    if kind in RESIZED:
        return {index: f"({low}) + ({axes.get(index)}) + ({high})" for index, (low, high) in attributes["amounts"].items()}
    window = attributes["window"]
    strides, dilations = (attributes.get(name) or [1] * len(window) for name in ("strides", "dilations"))
    return {index: f"(({axes[index]}) - (({size}) - 1) * ({dilation}) - 1) // ({stride}) + 1" for index, size, stride, dilation in zip(
        [*axes][-1 - len(window):-1], window, strides, dilations)}


def tied(operation):
    """The sizes of a result that follow from its step, such as those of a padded operand: {index: expression}"""
    found = {}
    if any(isinstance(step, dict) for step in _listed(operation)):
        for step in flow(operation):
            if step.result in operation["results"]:
                found |= {index: size for index, size in (step.axes or {}).items()
                          if size and not re.search(rf"\b{index}\b", size)}
    return found


def with_tied(operation, given):
    """The sizes and other arguments of a use, with the sizes that follow from its steps. Refuses a slice beyond its operand."""
    known = dict(given)
    for index, size in tied(operation).items():
        if (value := evaluate(size, known)) is not None:
            known[index] = value
            if value < 1:
                raise ValueError(f"nothing is left of {index}")
    held = {}
    for step in flow(operation) if "slice" in kinds(operation) else ():
        if step.kind == "slice":
            axis = step.attributes["axis"]
            size, stop = (evaluate(text, known) for text in (
                held.get(step.inputs[0], {}).get(axis, axis), step.attributes.get("stop")))
            if None not in (size, stop) and stop > size:
                raise ValueError(f"a slice up to {stop} of the {size} elements along {axis}")
        held[step.result] = step.axes or {}
    return known


def evaluate(value, given):
    """A size or an attribute as an integer. None if it depends on something that is not known."""
    if not isinstance(value, str):
        return value
    return _parse(value, frozenset(re.findall(r"[A-Za-z_][\w.]*", value)))(given)


def attributes_of(step, given, numbers=()):
    """The attributes of a step in one use. ``given`` has its integer arguments, ``numbers`` its operands without indices."""
    def leaf(value):
        return numbers[value] if value in numbers else evaluate(value, given)

    def each(value):
        return {key: each(part) for key, part in value.items()} if isinstance(value, dict) else [
            leaf(part) for part in value] if isinstance(value, (list, tuple)) else leaf(value)

    return {name: value if name in NAMED else each(value) for name, value in step.attributes.items()}


def options(operation):
    """The arguments that attributes depend on, each with values to try: {argument: [values]}"""
    known, found = {*operation.get("arguments", {})}, {}
    for step in flow(operation) if any(isinstance(step, dict) for step in _listed(operation)) else ():
        trials = COMPUTATIONS[step.kind].attributes
        for name, leaf in _leaves(step.attributes):
            if isinstance(leaf, str):
                values = {value for trial in trials[name] for value in (trial if isinstance(trial, (list, tuple)) else [trial])
                          if type(value) is int} or {0, 1}
                for argument in known & set(re.findall(r"[A-Za-z_]\w*", leaf)):
                    found[argument] = sorted(values & {*found.get(argument, values)} or values)
    return found


def check(operation, rows, names):
    """Raise ValueError for steps that do not fit together. ``rows`` has the element classes of the operands in each format
    row (f, i, b, or "" for any), ``names`` what an expression may use."""
    operands, results = operation["operands"], operation["results"]
    listed = [step if isinstance(step, dict) else {"kind": step} for step in _listed(operation)]
    for row in listed:
        if not set(row) <= FIELDS:
            raise ValueError(f"a step has no {sorted(set(row) - FIELDS)}")
        _check_attributes(row["kind"], row.get("attributes", {}), operands, names)
    held = {name: {index: index for index in operands[name]} for name in operands if name not in (*results, operation.get("init"))}
    classes, unread, given = [dict(row) for row in rows], {*held}, []
    unread -= set().union(*(_operands_in(row, operands) for row in listed))
    for step in flow(operation):
        function, count = COMPUTATIONS[step.kind], len(step.inputs)
        if unknown := [name for name in step.inputs if name not in held]:
            raise ValueError(f"{step.kind} takes {unknown[0]}, which is no operand and no result of an earlier step")
        if not len(function.operands) - function.optional <= count <= len(function.operands):
            raise ValueError(f"{step.kind} takes {len(function.operands)} operands, not {count}")
        if step.result in held or step.result in operands and step.result not in results:
            raise ValueError(f"{step.result} has a value before {step.kind} gives it")
        axis = step.attributes.get("axes", step.attributes.get("axis"))
        for index in [axis] if isinstance(axis, str) else [*(axis or ()), *step.attributes.get("amounts", ())]:
            if index not in held[step.inputs[0]]:
                raise ValueError(f"{index} is no index of what {step.kind} takes")
        if step.result in results and (left := set(step.axes or ()) - set(operands[step.result])):
            raise ValueError(f"{step.result} has no index {sorted(left)}, which the value of {step.kind} has")
        for known in classes:
            _check_classes(step, function, known)
        held[step.result] = step.axes or {}
        unread = unread - set(step.inputs) | ({step.result} - set(results))
        given.append(step.result)
    if missing := [name for name in results if name not in given]:
        raise ValueError(f"no step gives {missing[0]}")
    if unread:
        raise ValueError(f"no step takes {sorted(unread)[0]}")


def _check_attributes(kind, attributes, operands, names):
    trials = COMPUTATIONS[kind].attributes
    if shown := [name for name in attributes if (kind, name) in SHOWN]:
        raise ValueError(f"the index lists and formats say the {shown[0]} of {kind}")
    if unknown := sorted(set(attributes) - set(trials)):
        raise ValueError(f"{kind} has no {unknown[0]}")
    for name, values in trials.items():
        needed = not callable(values) and values[0] is not None and (kind, name) not in SHOWN
        if needed and name not in attributes:
            raise ValueError(f"{kind} needs its {name}")
        if name in NAMED and name in attributes and isinstance(attributes[name], list) != isinstance(values[-1], list):
            raise ValueError(f"the {name} of {kind} is {'a list of indices' if isinstance(values[-1], list) else 'one index'}")
    if (amounts := attributes.get("amounts")) is not None and (not isinstance(amounts, dict) or any(
            not isinstance(ends, (list, tuple)) or len(ends) != 2 for ends in amounts.values())):
        raise ValueError(f"the amounts of {kind} are {{index: [before, after]}}")
    for name, leaf in _leaves(attributes):
        real = any(isinstance(value, float) for trial in trials[name] for value in (trial if isinstance(trial, list) else [trial]))
        if isinstance(leaf, str):
            if leaf in operands:
                if not real or operands[leaf]:
                    raise ValueError(f"the {name} of {kind} cannot be the operand {leaf}")
                continue
            try:
                _parse(leaf, names)
            except EffectError as error:
                raise ValueError(str(error)) from None
        elif type(leaf) is not int and not (real and type(leaf) is float):
            raise ValueError(f"the {name} of {kind} cannot be {leaf!r}")


def _check_classes(step, function, known):
    """``known`` has the class of each value and gets the one of this step."""
    wanted = "fib" if function.group in (CONVERSION, MOVEMENT) else "bi" if function.elements == "b" else function.elements
    for name, role in zip(step.inputs, function.operands):
        have, needs = known[name], {"bool": "bi", "index": "i"}.get(role.partition(":")[2].partition(" ")[0], wanted)
        if have and have not in needs:
            raise ValueError(f"{step.kind} cannot take {name}, which holds "
                             f"{dict(f='numbers with a fraction', i='integers', b='truth values')[have]}")
    values = [known[name] for name, role in zip(step.inputs, function.operands) if ":" not in role or ":number" in role]
    known[step.result] = "b" if step.kind in TRUTH else "i" if step.kind in ("argmax", "argmin", "argsort") else (
        "" if function.group == CONVERSION or not values else values[0])
