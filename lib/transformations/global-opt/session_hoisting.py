"""Move pure preparation of invariant inputs out of a repeated session step.

Adapted from Merlin 5aea0193e, src/merlin/semantic_compiler/session_hoisting.py.
The caller supplies the session's invariant input identities and selects this
transform before physical layout or target placement.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from merlin.compiler.semantic.model import KernelRequest, SemanticNode


@dataclass(frozen=True)
class HoistedSession:
    preamble: KernelRequest
    step: KernelRequest
    frontier: tuple[str, ...]
    invariant_inputs: tuple[str, ...]
    source_sha256: str

    def verify(self, source: KernelRequest) -> None:
        """Replay the split against the original typed graph and boundary order."""
        if self != split_session(source, self.invariant_inputs):
            raise ValueError("session split differs from the original typed graph")


def split_session(
    source: KernelRequest, invariant_inputs: Iterable[str]
) -> HoistedSession | None:
    """Separate a preamble and return its ordered, typed edges into the step."""
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("session hoisting requires logical boundary values")
    invariant = set(invariant_inputs)
    inputs = dict(source.input_storages)
    if not invariant or not invariant <= inputs.keys():
        raise ValueError("session invariants must be declared runtime inputs")
    if any(
        dict(source.node(key).attrs).get("input_retention") == "reusable"
        for key in invariant
    ):
        raise ValueError("session-invariant inputs must preserve their storage")

    depends_on_invariant = dict.fromkeys(invariant, True)
    varies = dict.fromkeys(inputs.keys() - invariant, True)
    hoisted = set()
    for node in source.nodes:
        if node.effect in {"input", "constant"}:
            continue
        depends_on_invariant[node.id] = any(
            depends_on_invariant.get(key, False) for key in node.inputs
        )
        varies[node.id] = node.effect != "pure" or any(
            varies.get(key, False) for key in node.inputs
        )
        if depends_on_invariant[node.id] and not varies[node.id]:
            hoisted.add(node.id)

    crossing = set(source.outputs)
    crossing.update(
        key for node in source.nodes if node.id not in hoisted for key in node.inputs
    )
    frontier = tuple(node.id for node in source.nodes if node.id in hoisted & crossing)
    if not frontier:
        return None

    keep = set(frontier)
    for node in reversed(source.nodes):
        if node.id in keep:
            keep.update(node.inputs)
    preamble = replace(
        source,
        nodes=tuple(node for node in source.nodes if node.id in keep),
        constants=tuple(
            binding for binding in source.constants if binding.node_id in keep
        ),
        input_storages=tuple(row for row in source.input_storages if row[0] in keep),
        outputs=frontier,
        output_storages=("external",) * len(frontier),
    )
    boundary = set(frontier)
    step = replace(
        source,
        nodes=tuple(
            SemanticNode(node.id, "input", (), node.type, effect="input")
            if node.id in boundary
            else node
            for node in source.nodes
            if node.id not in hoisted or node.id in boundary
        ),
        input_storages=(
            *source.input_storages,
            *((key, "external") for key in frontier),
        ),
    )
    return HoistedSession(
        preamble,
        step,
        frontier,
        tuple(key for key in inputs if key in invariant),
        source.digest(),
    )
