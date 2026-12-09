"""Negative controls for reconciling RTL memory banks with the spec."""

from dataclasses import replace

from merlin.compiler.schedule import from_design
from merlin.compiler.schedule.kernel_ir.machine import GeometryDisagreement
from merlin.contracts.hardware.facts import FactDisagreement, derive
from merlin.contracts.model import Design
from merlin.tools.circt.facts import FactSet


def bank_mismatch_example(design: Design, rtl: FactSet, memory: str, fact_id: str) -> dict:
    """Repartition one extracted memory in a copy and prove the join rejects it."""
    return _reject_bank_partition(design, rtl, design.memory(memory)["banks"], fact_id, memory)


def storage_resource_mismatch(design: Design, rtl: FactSet, resource: str) -> dict:
    """Change a named resource's banks and check both compiler consumers."""
    declared = design.software["storage_resources"][resource]
    return _reject_bank_partition(design, rtl, declared["banks"], declared["rtl_fact"], resource, hardware=True)


def _reject_bank_partition(design, rtl, banks, fact_id, name, *, hardware=False):
    original = rtl.get(fact_id)
    if not banks:
        raise ValueError("Choose a memory with an explicit spec bank count")
    observed = original.value
    if observed["depth"] % 2:
        raise ValueError("Choose a physical memory with even bank depth")
    changed = {**observed, "banks": observed["banks"] * 2, "depth": observed["depth"] // 2,
               "bytes_per_bank": observed["bytes_per_bank"] // 2}
    variant = replace(rtl, facts=[
        replace(fact, value=changed) if fact.id == fact_id else fact for fact in rtl.facts
    ])
    hardware_diagnostic = None
    if hardware:
        try:
            derive(design, variant)
        except FactDisagreement as error:
            if fact_id not in str(error):
                raise
            hardware_diagnostic = str(error)
        else:
            raise AssertionError(f"The hardware facts accepted a bank disagreement for {fact_id}")
    try:
        from_design(design, variant)
    except GeometryDisagreement as error:
        if fact_id not in str(error):
            raise
        return {
            "spec_memory": name, "fact": fact_id,
            "declared_banks": banks,
            "observed_banks": observed["instances"] * observed["banks"],
            "negative_control_banks": changed["instances"] * changed["banks"],
            "preserved_capacity_bytes": observed["total_bytes"], "diagnostic": str(error),
            **({"hardware_facts_diagnostic": hardware_diagnostic} if hardware else {}),
        }
    raise AssertionError(f"The schedule machine accepted a bank disagreement for {fact_id}")
