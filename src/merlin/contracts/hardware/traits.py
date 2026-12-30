"""Architecture traits of a design, derived from its declarations.

A trait names a class of hardware behavior that decides which optimization guidance
and which schedule families apply: how work is computed, where operands live, how the
host reaches the device, how hazards are resolved and which number formats are native.
Prompts in ``lib/prompts`` and families in ``lib/transformations`` state the traits
they require; nothing selects behavior by design name.

Each trait comes from fields of the public design views. A trait the declarations do
not determine is reported in ``unknown`` with the reason, never assumed. Among them:

- Matrix organization and stationary inputs use the declared engine family.
  Mappings without that information can supply stage or reduction evidence.
- Fixed-width and scalable vectors share lane operations. Only a scalable
  vector with a control layout supports guidance about strip configuration.
- A warp declaration identifies SIMT execution. A hierarchy can also
  express a warp of lanes. Neither implies a particular physical SIMD width.
- ``accumulator``: partial sums live in an addressable store of their own, distinct from
  operand storage. Accumulators a stage selects by register number, as slots inside a
  compute unit, are ``register_file``: an instruction field names them, not a row address.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

#: The closed vocabulary. A prompt or family may require only these names.
VOCABULARY = {
    "compute": ("systolic", "reduction_tree", "outer_product", "vector", "scalable_vector", "simt", "scalar"),
    "dataflow": ("weight_stationary", "output_stationary", "input_stationary"),
    "storage": ("scratchpad", "accumulator", "banked", "register_file", "cache"),
    "ingress": ("rocc", "mmio_csr", "kernel_launch", "self_hosted"),
    "movement": ("explicit_dma", "coherent", "noncoherent"),
    "issue": ("in_order", "queued_dependency", "hardware_hazards", "software_hazards"),
    "numerics": ("int8_int32acc", "bf16", "fp8", "block_scaled"),
}
TRAITS = frozenset(name for names in VOCABULARY.values() for name in names)

#: Stage roles whose instruction computes the products of a mapping.
PRODUCT_ROLES = frozenset({"compute", "first_product", "next_product"})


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


def hazard_resolution(policy: object) -> Literal["explicit", "interlocked"] | None:
    """A description mentioning an interlock is insufficient evidence of one."""
    match policy:
        case "software_scheduled":
            return "explicit"
        case "reservation_station" | "hardware_reservation_station" | "interlocked":
            return "interlocked"
        case _:
            return None


def _families(sw: dict, present: dict[str, str]) -> dict[str, dict]:
    """Consume validated family records without carrying the authoring DSL into an OOT library."""
    flow = sw.get("dataflow", {})
    matrices = {}
    for name, family in flow.get("families", {}).items():
        path = f"software.dataflow.families.{name}"
        match family["family"]:
            case "matrix":
                if kind := family.get("organization"):
                    present["reduction_tree" if kind == "inner_product_tree" else kind] = path + ".organization"
                if operand := family.get("stationary"):
                    trait = {"lhs": "input_stationary", "rhs": "weight_stationary", "out": "output_stationary"}
                    present[trait[operand]] = path + ".stationary"
                for mapping in flow["engines"][name]:
                    matrices[mapping] = family
            case "simt":
                present["simt"] = path + ".family"
            case "vector":
                present["vector"] = path + ".family"
                if family.get("control"):
                    present["scalable_vector"] = path + ".control"
    return matrices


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
    resolution = hazard_resolution(hazard)
    if resolution == "explicit":
        present["software_hazards"] = "software.programming.hazard_policy"
    elif resolution == "interlocked":
        present["hardware_hazards"] = "software.programming.hazard_policy"
    else:
        unknown["hazards"] = f"software.programming.hazard_policy {hazard or 'is absent'}"

    matrices = _families(sw, present)
    if "packet_pipeline" in programming:
        present["queued_dependency"] = "software.programming.packet_pipeline.engines"
        present["explicit_dma"] = "software.programming.packet_pipeline.dma"
    for name, kernel in sw.get("indexed", {}).items():
        if kernel.get("registers"):
            present["register_file"] = f"software.indexed.{name}.registers"
            break
    memories = sw.get("memories") or {}
    mappings = sw.get("mappings") or {}
    instructions = {row["id"]: row for row in design.isa["instructions"]}
    reductions = nums.get("reductions") or {}
    for name, memory in memories.items():
        if (memory.get("banks") or 0) > 1:
            present["banked"] = f"software.memories.{name}.banks"

    def local(name):
        return name in memories and (memories[name].get("address_unit") or {}).get("kind") not in (None, "byte")

    # The memory each register file is loaded from.
    behind = {write["memory"]: read["memory"] for row in instructions.values() for case in row.get("cases", ())
              for read in case["reads"] for write in case["writes"] if isinstance(read, dict) and local(read["memory"])}
    organized, unorganized = set(), {}
    for key, mapping in mappings.items():
        operand, result = mapping.get("operand_storage"), mapping.get("result_storage")
        operand = behind.get(operand, operand)
        if local(operand):
            # A local store addressed in its own units is filled by explicit transfers.
            present["scratchpad"] = f"software.mappings.{key}.operand_storage"
            present["explicit_dma"] = f"software.memories.{operand}.address_unit"
        if local(result) and result != operand:
            # Partial sums live in rows of their own store, which the compiler addresses.
            present["accumulator"] = f"software.mappings.{key}.result_storage"

        stages = mapping.get("stages") or []
        roles = {stage.get("role") for stage in stages}
        for stage in stages:
            registers = {row["field"] for row in instructions.get(stage.get("instruction"), {}).get("register_operands", ())}
            for control in stage.get("controls") or ():
                if not control.get("payload") and control.get("field") in registers:
                    # The stage selects storage by register number, such as an accumulator or weight slot.
                    present["register_file"] = f"software.mappings.{key}.stages.{stage['role']}.controls"

        products = {stage.get("instruction") for stage in stages if stage.get("role") in PRODUCT_ROLES}
        retained = mapping.get("retained_inputs") or []
        reduction = reductions.get(mapping.get("reduction")) or {}
        policy, where = (reduction["policy"], f"numerics.reductions.{mapping.get('reduction')}.policy") \
            if "policy" in reduction else (nums.get("policy") or {}, "numerics.policy")
        engine = matrices.get(key, {})
        if engine.get("organization"):
            organized |= products
        elif policy.get("reduction_cadence") == "per_instruction":
            # One instruction sums its whole K step before rounding once: an adder tree, not a chain of cells.
            present["reduction_tree"] = f"{where}.reduction_cadence"
            organized |= products
        elif "load_weights" in roles or retained:
            present["systolic"] = f"software.mappings.{key}.stages" if "load_weights" in roles else \
                f"software.mappings.{key}.retained_inputs"
            organized |= products
        elif len(mapping.get("tile") or []) == 3:
            unorganized[key] = products
        if not engine.get("stationary") and ("load_weights" in roles or retained == ["rhs"]):
            present["weight_stationary"] = f"software.mappings.{key}.stages" if "load_weights" in roles else \
                f"software.mappings.{key}.retained_inputs"
        if any("scale" in (role or "") for role in roles):
            present["block_scaled"] = f"software.mappings.{key}.stages"
    # A mapping issuing the same product instruction as an organized one runs on that unit.
    unresolved = [key for key, products in unorganized.items() if not products & organized]
    if unresolved:
        unknown["compute"] = (f"software.mappings.{unresolved[0]} names no stationary operand, weight-load stage "
                              "or reduction cadence; its compute organization needs RTL compute facts or a declaration")
    if not any(local(name) for name in memories):
        unknown.setdefault("storage", "no memory is declared in a local address unit")

    for key, mapping in (sw.get("elementwise_mappings") or {}).items():
        if (mapping.get("columns") or 0) > 1:
            # One instruction applies the lane function to every column of a row.
            present.setdefault("vector", f"software.elementwise_mappings.{key}.columns")
    levels = {level.get("name"): level.get("extent") for level in programming.get("hierarchy") or ()}
    if "warp" in levels and (levels.get("lane") or 0) > 1:
        present.setdefault("simt", "software.programming.hierarchy")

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
