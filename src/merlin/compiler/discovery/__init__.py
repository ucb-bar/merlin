"""Discover legal dispatches and guarded rewrite opportunities in a verified program."""

from merlin.compiler.frontend import ir

from .contraction import dispatch_candidates
from .padded_dot import padded_candidates
from .residency import grouped_product_regions
from .tile_rows import row_candidates


def discover(design, text, *, limit=256, regions_only=False):
    """Inspect the original SSA graph. Only directly dispatchable regions enter partitions."""
    if type(limit) != int or limit < 1:
        raise ValueError("positive enumeration limit required")
    module = ir.parse(text) if isinstance(text, str) else text
    module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    report = dispatch_candidates(design, ops, limit=limit, regions_only=regions_only)
    groups = list(grouped_product_regions(ops, report["regions"]))
    if groups:
        report["grouped_products"] = groups
    rewrites = [*padded_candidates(design, module), *row_candidates(design, module)]
    if rewrites:
        report["rewrite_candidates"] = rewrites
    return report
