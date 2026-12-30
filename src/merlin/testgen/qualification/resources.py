"""Expose independent hardware limits to test authors without choosing a schedule."""

from merlin.contracts.hardware.completion import obligations
from merlin.contracts.hardware.families import Matrix, describe as family_record, read_family
from merlin.contracts.iteration import MATMUL, Contraction
from merlin.contracts.model import Design
from merlin.contracts.views import Record

from .lanes import probes


def product_shapes(mapping: Record) -> Record:
    """Logical subscripts, independent of issue width, transposition and physical packing."""
    axes = Contraction.read_matmul(mapping["indexing"]) if "indexing" in mapping else MATMUL
    domain = axes.bind(*mapping["tile"])
    return {"lhs": list(domain.shape("lhs")), "rhs": list(domain.shape("rhs")), "out": list(domain.shape("out"))}


def describe(design: Design) -> Record:
    sw = design.software
    timing = sw.get("timing", {})
    products = {}
    for name, mapping in sw.get("mappings", {}).items():
        rule = timing.get("mappings", {}).get(name)
        products[name] = dict(reduction=mapping["reduction"], weight_slots=mapping.get("weight_slots"),
                              timing=rule, timing_status="declared" if rule else "unknown")
    transfers = {name: dict(channels=t.get("channels"), unordered=t.get("unordered", []))
                 for name, t in sw.get("transfers", {}).items()}
    slots = {name: rule["slots"] for name, rule in design.isa.get("controllers", {}).items()
             if rule["kind"] == "launch"}
    flow = sw.get("dataflow", {})
    lanes, matrices = {}, {}
    for engine, declaration in flow.get("families", {}).items():
        family = read_family(declaration)
        if isinstance(family, Matrix):
            modes = {name: product_shapes(sw["mappings"][name]) for name in flow["engines"][engine]}
            matrices[engine] = {"declaration": family_record(family), "logical_shapes": modes}
        else:
            lanes[engine] = probes(family)
    programming = sw.get("programming", {})
    return dict(lane_probes=lanes, matrix_engines=matrices,
                completion=obligations(programming.get("writeback", {})), row_ports=programming.get("row_ports"),
                issue_order=programming.get("issue_order"),
                **({"bank_port": programming["bank_port"]} if "bank_port" in programming else {}),
                register_holds=timing.get("register_holds", {}),
                issue_period=timing.get("issue_period"), products=products, transfers=transfers,
                launch_slots=slots, scope="declared limits only", observed_overlap="unmeasured")
