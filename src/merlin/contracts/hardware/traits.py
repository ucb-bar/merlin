"""Architecture traits of a design, derived from its declarations.

A trait names a class of hardware behavior that decides which optimization guidance
and which schedule families apply: how work is computed, where operands live, how the
host reaches the device, how hazards are resolved and which number formats are native.
Prompts in ``lib/prompts`` and families in ``lib/transformations`` state the traits
they require; nothing selects behavior by design name.

Each trait comes from fields of the public design views. A trait the declarations do
not determine is reported in ``unknown`` with the reason, never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The closed vocabulary. A prompt or family may require only these names.
VOCABULARY = {
    "compute": ("systolic", "reduction_tree", "outer_product", "vector", "simt", "scalar"),
    "dataflow": ("weight_stationary", "output_stationary", "input_stationary"),
    "storage": ("scratchpad", "accumulator", "banked", "register_file", "cache"),
    "ingress": ("rocc", "mmio_csr", "kernel_launch", "self_hosted"),
    "movement": ("explicit_dma", "coherent", "noncoherent"),
    "issue": ("in_order", "queued_dependency", "hardware_hazards", "software_hazards"),
    "numerics": ("int8_int32acc", "bf16", "fp8", "block_scaled"),
}
TRAITS = frozenset(name for names in VOCABULARY.values() for name in names)


@dataclass(frozen=True)
class Traits:
    design: str
    present: frozenset[str]
    #: ``{axis: reason}`` for each axis whose value the declarations do not determine.
    unknown: dict[str, str] = field(default_factory=dict)
    #: ``{trait: declaration path}`` naming the field each present trait came from.
    evidence: dict[str, str] = field(default_factory=dict)

    def satisfies(self, requires) -> bool:
        """True when every required trait is present. ``requires`` is an iterable of names."""
        missing = set(requires) - TRAITS
        if missing:
            raise ValueError(f"unknown trait names {sorted(missing)}; vocabulary: {sorted(TRAITS)}")
        return set(requires) <= self.present

    def record(self) -> dict:
        return {"design": self.design, "present": sorted(self.present), "unknown": dict(sorted(self.unknown.items())),
                "evidence": dict(sorted(self.evidence.items()))}


def _token(value) -> str:
    return value if isinstance(value, str) else ""


def derive(design) -> Traits:
    """Traits of ``design`` (a :class:`merlin.contracts.Design`)."""
    sw, nums = design.software, design.numerics
    present: dict[str, str] = {}
    unknown: dict[str, str] = {}

    programming = sw.get("programming") or {}
    ingress = _token(programming.get("ingress"))
    if "rocc" in ingress:
        present["rocc"] = "software.programming.ingress"
    elif "csr" in ingress or "mmio" in ingress:
        present["mmio_csr"] = "software.programming.ingress"
    elif "launch" in ingress:
        present["kernel_launch"] = "software.programming.ingress"
    else:
        unknown["ingress"] = f"software.programming.ingress {ingress or 'is absent'}"

    order = _token(programming.get("issue_order"))
    if order == "in_order":
        present["in_order"] = "software.programming.issue_order"
    elif "queue" in order:
        present["queued_dependency"] = "software.programming.issue_order"
    hazard = _token(programming.get("hazard_policy"))
    if "software" in hazard:
        present["software_hazards"] = "software.programming.hazard_policy"
    elif any(word in hazard for word in ("hardware", "reservation", "interlock")):
        present["hardware_hazards"] = "software.programming.hazard_policy"
    else:
        unknown["hazards"] = f"software.programming.hazard_policy {hazard or 'is absent'}"

    memories = sw.get("memories") or {}
    mappings = sw.get("mappings") or {}
    instructions = {row["id"]: row for row in design.isa["instructions"]}
    for name, memory in memories.items():
        if (memory.get("banks") or 0) > 1:
            present["banked"] = f"software.memories.{name}.banks"
    for key, mapping in mappings.items():
        operand, result = mapping.get("operand_storage"), mapping.get("result_storage")
        unit = (memories.get(operand) or {}).get("address_unit", {}).get("kind")
        if operand in memories and unit and unit != "byte":
            # A local store addressed in its own units is filled by explicit transfers.
            present["scratchpad"] = f"software.mappings.{key}.operand_storage"
            present["explicit_dma"] = f"software.memories.{operand}.address_unit"
        if result in memories and result != operand:
            present["accumulator"] = f"software.mappings.{key}.result_storage"

        stages = mapping.get("stages") or []
        roles = {stage.get("role") for stage in stages}
        native_loop = any(stage.get("role") == "compute" and any(
            payload["name"] == "loop_ws"
            for payload in instructions.get(stage.get("instruction"), {}).get("payloads", ())
        ) for stage in stages)
        retained = mapping.get("retained_inputs") or []
        tile = mapping.get("tile") or []
        if native_loop:
            evidence = f"software.mappings.{key}.stages.compute"
            present["systolic"] = present["weight_stationary"] = evidence
        elif "load_weights" in roles or retained:
            present["systolic"] = f"software.mappings.{key}.stages" if "load_weights" in roles else \
                f"software.mappings.{key}.retained_inputs"
            if "load_weights" in roles or retained == ["rhs"]:
                present["weight_stationary"] = present["systolic"]
        elif len(tile) == 3 and "compute" not in unknown:
            unknown["compute"] = (f"software.mappings.{key} names no stationary operand or weight-load stage; "
                                  "its compute organization needs RTL compute facts or a declaration")
        if any("scale" in (role or "") for role in roles):
            present["block_scaled"] = f"software.mappings.{key}.stages"
    if not any((memory.get("address_unit") or {}).get("kind") not in (None, "byte") for memory in memories.values()):
        unknown.setdefault("storage", "no memory is declared in a local address unit")

    formats = nums.get("formats") or {}
    for key, rule in (nums.get("reductions") or {}).items():
        operand = formats.get(rule.get("operand")) or {}
        accumulator = formats.get(rule.get("accumulator")) or {}
        if (operand.get("kind"), operand.get("bits"), accumulator.get("kind"), accumulator.get("bits")) == (
            "signed_integer", 8, "signed_integer", 32):
            present["int8_int32acc"] = f"numerics.reductions.{key}"
    for key, fmt in formats.items():
        name = _token(fmt.get("name"))
        if fmt.get("kind") == "floating" and name.startswith("bf16"):
            present["bf16"] = f"numerics.formats.{key}"
        if fmt.get("kind") == "floating" and fmt.get("bits") == 8:
            present["fp8"] = f"numerics.formats.{key}"

    return Traits(design.name, frozenset(present), unknown, present)


__all__ = ["TRAITS", "Traits", "VOCABULARY", "derive"]
