"""``merlin_iface``: the placed, target-agnostic program a target compiler receives.

One module per program, in generic MLIR (upstream ``mlir-opt --allow-unregistered-dialect``
and xDSL parse it without a dialect definition)::

    "builtin.module"() ({
      "func.func"() <{sym_name = "forward", function_type = ...}> ({
      ^bb0(%x: tensor<24x64xi8>, %w: tensor<64x64xi8>, ...):
        ... host operations (linalg, arith, math, tensor) ...
        %y = "merlin_iface.dispatch"(%x, %w) ({
        ^bb0(%a: tensor<24x64xi8>, %b: tensor<64x64xi8>):
          %acc = "merlin_iface.matmul"(%a, %b) : (...) -> tensor<24x64xi32>
          %q = "merlin_iface.commit"(%acc) {epilogue = ["scale"], scale = 0.0123 : f32} : (...) -> tensor<24x64xi8>
          "merlin_iface.yield"(%q) : (tensor<24x64xi8>) -> ()
        }) {unit = "gemmini", mapping = "matmul", sites = ["matmul_0"], resident = array<i64: 1>,
            resident_results = array<i64>} : (...) -> tensor<24x64xi8>
        ... host operations ...
        "func.return"(...) : (...) -> ()
      }) : () -> ()
    }) {merlin_iface.program = "forward",
        merlin_iface.units = {gemmini = "<design sha256>"}} : () -> ()

Everything outside a dispatch runs on the host. The function's signature is the
normalized program's (``merlin.compiler.normalize``: stored weights in their bound layouts).

Operations (only inside a dispatch body, which reads nothing from outside it):

* ``merlin_iface.matmul(lhs, rhs[, bias])``: ``i8 x i8 -> i32``, rank 2 or 3 (equal batch
  dimensions); the exact sum. ``bias`` (``i32``, one per column) is preloaded into the
  accumulator and added with two's-complement wrap.
* ``merlin_iface.commit(acc) {epilogue, scale}``: the accumulator leaving the unit. ``epilogue``
  is an ordered subset of ``["relu", "scale"]``. ``relu`` is ``max(acc, 0)`` in ``i32``;
  ``scale`` is ``fptosi(min(max(roundeven(f32(acc) * scale), -128), 127))`` to ``i8``. Without
  ``scale`` the result is ``i32``. A commit may carry ``prov.int8_conversion``.
* ``merlin_iface.yield``: the body's results, in the dispatch's result order.

Dispatch attributes: ``unit`` (a design in ``merlin_iface.units``), ``mapping`` (that design's
mapping the region was matched to), ``sites`` (the contractions' ``prov.region_id``),
``resident`` (operands stored in the bundle, invariant across invocations: they may be
packed once and kept on the unit) and ``resident_results`` (results read only by later
dispatches on the same unit: they need not return to the host). Residency is intent;
where a value lives is the target compiler's decision.
"""

from __future__ import annotations

from typing import Any

DIALECT = "merlin_iface"
DISPATCH, MATMUL, COMMIT, YIELD = (f"{DIALECT}.{name}" for name in ("dispatch", "matmul", "commit", "yield"))
EPILOGUE = ("relu", "scale")


class InterfaceError(ValueError):
    """A module that breaks the ``merlin_iface`` rules."""


def op_name(op: Any) -> str:
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def _shape(value_type: Any) -> tuple[int, ...]:
    return tuple(value_type.get_shape())


def _element(value_type: Any) -> str:
    return str(value_type.get_element_type())


def _ints(attribute: Any) -> list[int]:
    return [] if attribute is None else list(attribute.get_values())


def _strings(attribute: Any) -> list[str]:
    return [a.data for a in attribute.data]


def _check_matmul(op: Any) -> None:
    if len(op.operands) not in (2, 3) or len(op.results) != 1:
        raise InterfaceError("matmul takes lhs, rhs and an optional bias, and has one result")
    lhs, rhs = (_shape(v.type) for v in op.operands[:2])
    out = op.results[0].type
    if (len(lhs) not in (2, 3) or len(rhs) != len(lhs) or lhs[:-2] != rhs[:-2] or lhs[-1] != rhs[-2]
            or _shape(out) != (*lhs[:-1], rhs[-1])):
        raise InterfaceError(f"matmul shapes {lhs} x {rhs} -> {_shape(out)}")
    if [_element(v.type) for v in op.operands[:2]] != ["i8", "i8"] or _element(out) != "i32":
        raise InterfaceError("matmul is i8 x i8 -> i32")
    if len(op.operands) == 3 and (_element(op.operands[2].type) != "i32" or _shape(op.operands[2].type) != (rhs[-1],)):
        raise InterfaceError("a matmul bias is i32, one per column")


def _check_commit(op: Any) -> None:
    if len(op.operands) != 1 or len(op.results) != 1 or _element(op.operands[0].type) != "i32":
        raise InterfaceError("commit reads one i32 accumulator")
    epilogue = _strings(op.attributes["epilogue"]) if "epilogue" in op.attributes else None
    if epilogue is None or epilogue != [e for e in EPILOGUE if e in epilogue]:
        raise InterfaceError(f"commit epilogue {epilogue} is not an ordered subset of {list(EPILOGUE)}")
    scaled = "scale" in epilogue
    if scaled != ("scale" in op.attributes) or (scaled and str(op.attributes["scale"].type) != "f32"):
        raise InterfaceError("a scaled commit carries an f32 scale, and only a scaled one")
    result = op.results[0].type
    if _shape(result) != _shape(op.operands[0].type) or _element(result) != ("i8" if scaled else "i32"):
        raise InterfaceError(f"commit result {result}")


def _check_dispatch(op: Any, units: dict[str, Any], designs=None) -> dict[str, Any]:
    for key in ("unit", "mapping", "sites", "resident", "resident_results"):
        if key not in op.attributes:
            raise InterfaceError(f"dispatch without {key}")
    unit = op.attributes["unit"].data
    if unit not in units:
        raise InterfaceError(f"dispatch on {unit!r}, which is not one of the module's units {sorted(units)}")
    resident, kept = _ints(op.attributes["resident"]), _ints(op.attributes["resident_results"])
    if not set(resident) <= set(range(len(op.operands))) or not set(kept) <= set(range(len(op.results))):
        raise InterfaceError("resident indices out of range")
    if len(op.regions) != 1 or len(op.regions[0].blocks) != 1:
        raise InterfaceError("a dispatch has one region with one block")
    block = op.regions[0].blocks[0]
    if [a.type for a in block.args] != [v.type for v in op.operands]:
        raise InterfaceError("dispatch block arguments must match its operands")
    inner = list(block.ops)
    if not inner or op_name(inner[-1]) != YIELD:
        raise InterfaceError("a dispatch body ends with merlin_iface.yield")
    if [v.type for v in inner[-1].operands] != [r.type for r in op.results]:
        raise InterfaceError("yield types must match the dispatch results")
    if getattr(op.attributes.get("schedule"), "data", None) == "chain":
        from .tiles import verify_chain

        return verify_chain(op, inner, units[unit].data, designs)
    if schedule := op.attributes.get("schedule"):
        from merlin.compiler.discovery.convolution_window import match

        if (schedule.data != "direct_convolution" or len(op.operands) != 2 or len(op.results) != 1
                or tuple(map(op_name, inner)) != (MATMUL, COMMIT, YIELD)
                or tuple(inner[0].operands) != tuple(block.args)
                or tuple(inner[1].operands) != tuple(inner[0].results)
                or tuple(inner[-1].operands) != tuple(inner[1].results)
                or "epilogue" not in inner[1].attributes or _strings(inner[1].attributes["epilogue"])
                or match(*op.operands, op.results[0]) is None):
            raise InterfaceError("direct convolution requires a verified raw convolution window")
    defined = {id(a) for a in block.args}
    matmuls = 0
    for body_op in inner:
        name = op_name(body_op)
        if any(id(v) not in defined for v in body_op.operands):
            raise InterfaceError(f"{name} reads a value from outside its dispatch")
        if name == MATMUL:
            _check_matmul(body_op)
            matmuls += 1
        elif name == COMMIT:
            _check_commit(body_op)
        elif name != YIELD or body_op is not inner[-1]:
            raise InterfaceError(f"{name} inside a dispatch")
        defined.update(id(r) for r in body_op.results)
    if retain := op.attributes.get("retain"):
        products = [body_op for body_op in inner if op_name(body_op) == MATMUL]
        if retain.data not in ("lhs", "rhs") or len(products) < 2:
            raise InterfaceError("retention requires multiple products and a shared operand role")
        slot = int(retain.data == "rhs")
        if any(product.operands[slot] is not products[0].operands[slot] for product in products):
            raise InterfaceError("retention requires the same operand on every product")
    return {"unit": unit, "matmuls": matmuls}


def verify(module: Any, designs=None) -> dict[str, Any]:
    """Check a parsed module against these rules; returns its census or raises ``InterfaceError``."""
    attributes = module.attributes
    if f"{DIALECT}.program" not in attributes or f"{DIALECT}.units" not in attributes:
        raise InterfaceError(f"a {DIALECT} module names its program and units")
    units = attributes[f"{DIALECT}.units"].data
    functions = [op for op in module.ops if op.name == "func.func" and op.body.blocks]
    if len(functions) != 1:
        raise InterfaceError("one function with a body")
    dispatches: dict[str, int] = {}
    contractions: dict[str, int] = {}
    host = 0
    for op in functions[0].body.blocks[0].ops:
        name = op_name(op)
        if name == "merlin_iface.reduction":
            from .tiles import verify_tile

            unit = getattr(op.attributes.get("unit"), "data", None)
            design = next((d for d in designs or () if d.name == unit), None)
            if (unit not in units or design is None
                    or op.attributes.get("design_sha256") != attributes[f"{DIALECT}.units"].data[unit]):
                raise InterfaceError("bound reduction requires its selected design")
            verify_tile(op, design)
            dispatches[unit] = dispatches.get(unit, 0) + 1
            continue
        if name == "merlin_iface.tile":
            from merlin.common.digest import is_sha256
            from .tiles import PINS, verify_tile

            attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
            unit = attrs["unit"]
            if (unit not in units or not attrs["mapping"] or not is_sha256(attrs["design_sha256"])
                    or attrs["design_sha256"] != attributes[f"{DIALECT}.units"].data[unit].data
                    or not is_sha256(attrs["contract_sha256"]) or op.regions or op.successors
                    or (designs is None and (len(op.operands) not in (2, 3) or len(op.results) != 1))):
                raise InterfaceError("invalid typed tile or unit digest")
            if designs is not None:
                selected = next((d for d in designs if d.name == unit), None)
                if selected is None:
                    raise InterfaceError(f"missing design for {unit}")
                verify_tile(op, selected)
            dispatches[unit] = dispatches.get(unit, 0) + 1
            operations = selected.software.get("tile_operations", {}) if designs is not None else {}
            if attrs["mapping"] not in operations or "product" in operations[attrs["mapping"]]:
                contractions[unit] = contractions.get(unit, 0) + 1
            continue
        if name == DISPATCH:
            row = _check_dispatch(op, units, designs)
            dispatches[row["unit"]] = dispatches.get(row["unit"], 0) + 1
            contractions[row["unit"]] = contractions.get(row["unit"], 0) + row["matmuls"]
            continue
        if any(op_name(inner).startswith(f"{DIALECT}.") for inner in op.walk()):
            raise InterfaceError(f"{name}: {DIALECT} operations other than dispatch belong inside a dispatch")
        host += 1
    from .tiles import verify_reuse

    verify_reuse(module, designs)
    return {"dispatches": dispatches, "contractions": contractions, "host_ops": host - 1}


__all__ = ["COMMIT", "DISPATCH", "EPILOGUE", "MATMUL", "YIELD", "InterfaceError", "op_name", "verify"]
