"""Which matrix products of the software view the operations of the ISA view do.

``mappings`` in ``sw.py`` says how a compiler uses an array for one tile, and ``readout_bindings`` how a sum gets to the host.
Whether the device does that is up to the rows of ``operations`` that compilers may use: one for the product of the tile, copies
that bring the operands to it, and one that stores the sum in the way of the readout::

    product(design, "matmul")       the operation that computes the tile, or None
    is_tile(design, "matmul")       whether the host can also have the sums of the tile as they are
    readouts(design, "matmul")      the readout bindings that operations do

``STORES`` gives the computations of the operation that does the steps of a readout in ``nums.py``.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

from ..numerics.data_format import BYTES
from ..numerics.readout import SCALED
from .csr import forms
from .operations import Use, csr_values, fields, format_rows, layouts, operations, refusal, steps
from .policy import forbidden

HOST = "host"
STORES = {(): ("copy",), tuple(SCALED): ("mul", "quantize")}


def product(design, name):
    """The operation that computes one tile of a mapping from operands that copies bring there, or None."""
    mapping, rows = design.software["mappings"][name], _rows(design)
    if not _issued(design, rows, (stage for stage in mapping["stages"] if stage["role"] != "readout")):
        return None
    reduction = design.numerics["reductions"][mapping["reduction"]]
    kinds = [reduction[role] for role in ("operand", "operand", "result")]
    issued = {stage["instruction"] for stage in mapping["stages"]}
    for operation, record, used, row in rows:
        if steps(record) != ["matmul"] or not issued >= {*record["instructions"], *row.get("instructions", ())}:
            continue
        a, b = [*record["operands"]][:2]
        c, = record["results"]
        m, n = record["operands"][c]
        k, = {*record["operands"][a]} - {m}
        if ([used[a], used[b], used[c]] == kinds
                and _outermost(record, row, a) in (None, m)
                and _outermost(record, row, b) in (None, n if mapping["transpose_weights"] else k)
                and all(_place(record, key) == HOST or _moved(rows, used[key], HOST, mapping["operand_storage"], _place(record, key))
                        for key in (a, b))
                and (_place(record, c) == HOST or _moved(rows, used[c], _place(record, c), mapping["result_storage"]))
                and _takes(design, record, Use(operation, used, dict(zip((m, n, k), mapping["tile"]))))):
            return operation
    return None


def is_tile(design, name):
    """Does the device compute one tile of a mapping and give its sums to the host as they are?"""
    if (operation := product(design, name)) is None:
        return False
    record, mapping, rows = operations(design.isa)[operation], design.software["mappings"][name], _rows(design)
    return _issued(design, rows, mapping["stages"]) and (_place(record, record["results"][0]) == HOST or _moved(
        rows, design.numerics["reductions"][mapping["reduction"]]["result"], mapping["result_storage"], HOST))


def readouts(design, name):
    """The readout bindings of a mapping that operations do. A bias and a relu are left out of one if no operation does them.
    There are none without an operation that adds to earlier sums, because a longer sum goes on in the next tile."""
    bindings = design.software.get("readout_bindings", {}).get(name, {})
    operation = product(design, name) if bindings else None
    if operation is None or "init" not in operations(design.isa)[operation]:
        return {}
    rows, found, sums = _rows(design), {}, design.software["mappings"][name]["result_storage"]
    for key, binding in bindings.items():
        path = design.numerics["readouts"][key]
        kinds, computed = (path["input"], path["output"]), STORES.get(tuple(path["steps"]), ())

        def stores(computed, *constants):
            return _does(design, rows, computed, (sums, HOST), kinds, constants, binding.get("scale"))

        if not stores(computed, binding["control"]):
            continue
        found[key] = dict(binding)
        if "relu_after_narrow" in binding and not stores(("max", *computed), binding["control"], binding["relu_after_narrow"]):
            del found[key]["relu_after_narrow"]
        if "bias_preload" in binding and not _does(design, rows, ("copy",), (HOST, sums), (kinds[0],) * 2, [binding["bias_preload"]]):
            del found[key]["bias_preload"]
    return found


def _rows(design):
    """(name, record, formats, format row) for everything that compilers may use."""
    banned = forbidden(design).keys()
    return [(name, record, used, row) for name, record in operations(design.isa).items() for used, row in format_rows(record)
            if banned.isdisjoint((*record["instructions"], *row.get("instructions", ())))]


def _place(record, operand):
    return next(iter(record.get("storage", {}).get(operand, ())), None)


def _mode(design, instruction):
    return next(mode for mode in design.isa["instructions"] if mode["id"] == instruction)


def _issued(design, rows, stages):
    """Does an operation use the instruction of each stage with the same constants, or does it only set registers?"""
    for stage in stages:
        name = stage["instruction"]
        constants = {f"{name}.{control['field']}": control["constant"] for control in stage["controls"] if "constant" in control}
        if not (any(name in (*record["instructions"], *row.get("instructions", ()))
                    and constants.items() <= fields(record, row).items() for _, record, _, row in rows)
                or name not in forbidden(design) and any(writes for _, _, writes in forms(_mode(design, name)))):
            return False
    return True


def _takes(design, record, use):
    """Is there room for a tile? A smaller one than the operation takes is filled up, unless the operation has one fixed size."""
    sizes = dict(use.arguments)
    if any(sizes[index] != sizes.get(size, size) for index, size in record.get("sizes", {}).items() if index in sizes):
        return False
    if refusal(design, use) is None:
        return True
    for index, size in sizes.items():
        if refusal(design, replace(use, arguments={index: size})) is not None:
            sizes[index] = 1 << size.bit_length()
    return refusal(design, replace(use, arguments=sizes)) is None


def _outermost(record, row, operand):
    """The index that counts the rows of an operand in memory, or None if the operation does not say how it lies there."""
    if entries := layouts(record, row).get(operand):
        return next(entry[0] for entry in entries if not isinstance(entry, int))
    return record["operands"][operand][0] if _place(record, operand) == HOST else None


def _moved(rows, kind, *places):
    """Do copies bring numbers of this format from each place to the next one?"""
    copies = set()
    for _, record, used, _ in rows:
        x, y = next(iter(record["operands"])), record["results"][0]
        if steps(record) == ["copy"] and used[x] == used[y] and used[x] in (kind, BYTES):
            copies.add((_place(record, x), _place(record, y)))
    for start, end in pairwise(places):
        reached, size = {start}, 0
        while len(reached) > size:
            size = len(reached)
            reached |= {after for before, after in copies if before in reached}
        if end not in reached:
            return False
    return True


def _does(design, rows, computed, places, kinds, constants, scale=None):
    """Does an operation compute this from one place to another, with these constants and its scale in these instruction fields?"""
    for _, record, used, row in rows:
        x, y = next(iter(record["operands"])), record["results"][0]
        if (tuple(steps(record)) == computed and (_place(record, x), _place(record, y)) == places and (used[x], used[y]) == kinds
                and [*record.get("constants", {}).values()] == [0] * ("max" in computed)
                and all(_given(design, record, row, field) == field[4] for field in constants)
                and (scale is None or _given(design, record, row, scale) in record["operands"])):
            return True
    return False


def _given(design, record, row, binding):
    """What an operation needs in an instruction field: in one of its own, or in one that sets a register it reads."""
    instruction, form, _, name = binding[:4]
    if instruction in {*record["instructions"], *row.get("instructions", ())}:
        return fields(record, row).get(f"{instruction}.{name}")
    if instruction in forbidden(design):
        return None
    registers = {f"{write['csr']}.{key}" for one, _, writes in forms(_mode(design, instruction)) if one == form
                 for write in writes for key, field in write["fields"].items() if field == name}
    return next((value for register, value in csr_values(record, row).items() if register in registers), None)
