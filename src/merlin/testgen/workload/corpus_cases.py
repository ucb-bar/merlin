"""Derive corpus cases from application declarations and trusted reference capabilities."""

from dataclasses import dataclass

from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe


@dataclass(frozen=True)
class CorpusCases:
    attention: tuple[dict, ...]
    reference: tuple[dict, ...]
    captures: tuple[str, ...]
    matrix: dict | None
    bounded: tuple[str, ...]
    requires_mxq: bool

    def record(self):
        """Separate generated witnesses from external captures and exact-integer cases."""
        return {
            "attention": [row["id"] for row in self.attention],
            "reference": [row["id"] for row in self.reference],
            "external_captures": list(self.captures),
            "matrix": self.matrix["name"] if self.matrix else None,
            "bounded_integer_cases": list(self.bounded),
            "requires_mxq": self.requires_mxq,
        }


def derive(design):
    """A captured model needs a bundle. Its absence remains visible in the phase inventory."""
    attention, reference, captures = [], [], []
    design.validate()
    for row in design.application["workloads"]:
        name = row["id"]
        if row.get("capture"):
            captures.append(name)
        elif row.get("kind") == "tensor_case" and {"query_shape", "key_shape", "value_shape"} <= row.keys():
            attention.append(row)
        else:
            reference.append(row)

    # Bounded integer products have their own exact generator (merlin design generate).
    products = design.application["matmuls"]
    bounded = tuple(row["name"] for row in products if row["input_bound"] is not None)
    matrices = [row for row in products if row["input_bound"] is None]
    if not matrices and not reference:
        return CorpusCases(tuple(attention), (), tuple(captures), None, bounded, False)
    if not matrices:
        raise ValueError(f"{design.name}: no reference corpus builder for {[r['id'] for r in reference]}")
    if len(matrices) != 1:
        raise ValueError(f"{design.name}: the reference builder needs exactly one unbounded matrix case")
    mapping = matrices[0]["mapping"]
    signature = virtual_tile_signatures(design).get(mapping)
    if not signature or signature.packed_format or not (signature.lane_precision or floating_recipe(design, mapping)):
        raise ValueError(f"no supported reference arithmetic for {mapping}")
    return CorpusCases(tuple(attention), tuple(reference), tuple(captures), matrices[0], bounded,
                       bool(signature.lane_precision))


def build(design, destination, cases, mxq):
    from .applications import export_application
    from .fixtures import attention_application

    result = {"applications": {}}
    if cases.matrix is not None:
        from .floating_cases import block_scaled, ordered

        generate = block_scaled if cases.requires_mxq else ordered
        result = generate(design, destination, matrix=cases.matrix, workloads=cases.reference, mxq=mxq)
        if set(result["applications"]) != {row["id"] for row in cases.reference}:
            raise ValueError(f"{design.name}: reference builder returned different application cases")
    for row in cases.attention:
        phase, = row["phases"]
        elements = frozenset({"bf16"}) if row["operand_dtype"] == "bf16.raw" else frozenset()
        result["applications"][row["id"]] = export_application(
            design, destination / "applications" / row["id"], phase, *attention_application(row), elements=elements,
        )
    return result
