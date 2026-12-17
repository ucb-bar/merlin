"""Discover legal dispatches and guarded rewrite opportunities in a verified program."""

from merlin.compiler.frontend import ir

from .contraction import dispatch_candidates
from .convolution_window import direct_regions
from .dispatch_proof import dispatch_evidence
from .elementwise import regions as elementwise_regions
from .finite_dot import finite_dot_candidates
from .readout_chain import readout_witness
from .padded_dot import padded_candidates
from .residency import grouped_product_regions, scaled_shared_regions
from .tile_rows import row_candidates


def discover(design, text, *, limit=256, regions_only=False):
    """Inspect the original SSA graph. Only directly dispatchable regions enter partitions."""
    if type(limit) != int or limit < 1:
        raise ValueError("positive enumeration limit required")
    module = ir.parse(text) if isinstance(text, str) else text
    module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    report = dispatch_candidates(design, ops, limit=limit, regions_only=regions_only)
    if elementwise := elementwise_regions(design, ops, limit=limit):
        report["elementwise"] = elementwise
    direct = list(direct_regions(design, ops, report["regions"]))
    if direct:
        report["direct_convolutions"] = direct
    groups = [*grouped_product_regions(ops, report["regions"]),
              *scaled_shared_regions(design, ops, report["regions"])]
    if groups:
        report["grouped_products"] = groups
    rewrites = [*padded_candidates(design, module), *row_candidates(design, module)]
    if rewrites:
        report["rewrite_candidates"] = rewrites
    finite = finite_dot_candidates(design, module)
    if finite:
        report["conditional_candidates"] = finite
    report["proof_obligations"] = {
        "dispatch": dispatch_evidence(design, module, report),
        "readouts": [{"region": i, "witness": witness} for i, region in enumerate(report["regions"])
                     if (witness := readout_witness(design, region)) is not None],
    }
    return report
