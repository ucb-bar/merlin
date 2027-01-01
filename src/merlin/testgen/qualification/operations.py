"""Read the operation/format relation from the same contracts used by placement."""

from dataclasses import asdict, dataclass

from merlin.common.digest import canonical_sha256
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.isa.semantics import describe
from merlin.contracts.numerics.identity import lane_contract, product_contract


@dataclass(frozen=True)
class Operation:
    family: str
    operations: tuple[str, ...]
    formats: dict
    semantics: str
    semantics_sha256: str
    instructions: tuple[str, ...]
    geometry: tuple[int, ...]


def operations(design):
    """Mapping names identify implementations. Semantics refer back to the numerical contract."""
    signatures = virtual_tile_signatures(design)
    formats = design.numerics["formats"]
    if design.software.get("indexed"):
        from merlin.contracts.kernels import identity, kernels

        for kernel in kernels(design):
            node = kernel.equation.node()
            ports = [p.type.record() for p in kernel.equation.input_nodes()]
            yield kernel.name, Operation(
                "indexed", (node.op,), {"inputs": ports, "output": node.type.record()},
                node.type.numerical_policy, identity(kernel.equation),
                (kernel.instruction.partition(".")[0],), node.type.shape)
    for name, mapping in design.software["mappings"].items():
        key = mapping["reduction"]
        reduction = design.numerics["reductions"][key]
        shape = ()
        if name in signatures:
            m, n, k = signatures[name].mnk
            shape = (m, k, n)
        yield name, Operation(
            "product", (mapping["operation"],),
            {role: formats[reduction[role]] for role in ("operand", "partial_sum", "accumulator", "result")},
            key, canonical_sha256(product_contract(design, name, signatures.get(name))),
            tuple(s["instruction"] for s in mapping["stages"]), shape)
    for name, mapping in design.software.get("elementwise_mappings", {}).items():
        key = mapping["semantics"]
        rule = design.numerics["elementwise"][key]
        instruction = mapping.get("instruction", {}).get("id")
        yield name, Operation(
            "elementwise", tuple(rule["operations"]), {"lane": formats[rule["format"]]},
            key, canonical_sha256(lane_contract(design, name)), (instruction,) if instruction else (),
            (mapping["max_rows"], mapping["columns"]) if "columns" in mapping else ())
    for name, mapping in design.software.get("move_mappings", {}).items():
        yield name, Operation("move", (name,), {key: formats[key] for key in mapping["formats"]},
                              name, canonical_sha256(mapping), tuple(mapping["instructions"]), tuple(mapping["tile"]))


def catalog(design):
    """Preserve unmapped ISA forms and distinguish missing effects from stateless execution."""
    rows, by_instruction = {}, {}
    for name, op in operations(design):
        if name in rows:
            raise ValueError(f"ambiguous mapping name {name}")
        rows[name] = asdict(op)
        if op.family != "indexed":
            for instruction in set(op.instructions):
                by_instruction.setdefault(instruction, []).append(name)
    forms = describe(design)
    for key, form in forms.items():
        name = key.partition(".")[0]
        indexed = {r["mapping"] for r in form["numerical_candidates"] if "instruction_form" in r}
        form["mappings"] = sorted(indexed.union(by_instruction.get(name, ())))
        form["effects"] = sorted({out["operation"] or out["identity"] or "unknown"
                                  for eq in form["equations"] for out in eq["outputs"]})
        if controller := design.isa.get("controllers", {}).get(name):
            form["controller"] = controller
    return {"design_sha256": design.sha256, "mappings": rows, "forms": forms,
            **({"dataflow": design.software["dataflow"]} if "dataflow" in design.software else {})}
