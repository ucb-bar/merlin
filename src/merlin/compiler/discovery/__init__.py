"""Discover legal dispatches and guarded rewrite opportunities in a verified program."""

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import SOURCE, TILE, reuse_candidates, verify_tile

from .contraction import dispatch_candidates
from .dispatch_proof import dispatch_evidence
from .finite_dot import finite_dot_candidates
from .finite_matrix import finite_matrix_plans
from .finite_projection import finite_slice_plans
from .finite_row_tiles import finite_row_tile_plans
from .finite_rows import finite_row_plans
from .padded_dot import padded_candidates
from .readout_chain import readout_witness
from .residency import grouped_product_regions
from .tile_rows import row_candidates


def discover(design, text, *, limit=256, regions_only=False):
    """Inspect the original SSA graph. Only directly dispatchable regions enter partitions."""
    if type(limit) != int or limit < 1:
        raise ValueError("positive enumeration limit required")
    module = ir.parse(text) if isinstance(text, str) else text
    module.verify()
    function = ir.entry_function(module)
    ops = list(function.body.block.ops)
    report = dispatch_candidates(design, ops, limit=limit, regions_only=regions_only)
    bound = [op for op in ops if ir.op_name(op) in (SOURCE, TILE)
             and getattr(op.attributes.get("unit"), "data", None) in (None, design.name)]
    if bound:
        for tile in bound:
            verify_tile(tile, design)
        report["bound_tiles"] = [{"mapping": op.attributes["mapping"].data, "seeded": len(op.operands) == 3}
                                 for op in bound]
        report["tile_reuse_candidates"] = reuse_candidates(function, [design], tiles=set(bound))
    groups = list(grouped_product_regions(ops, report["regions"]))
    if groups:
        report["grouped_products"] = groups
    rewrites = [*padded_candidates(design, module), *row_candidates(design, module)]
    if rewrites:
        report["rewrite_candidates"] = rewrites
    finite = finite_dot_candidates(design, module)
    if finite:
        report["conditional_candidates"] = finite
        plans = finite_row_plans(design, module, finite)
        if plans:
            report["conditional_row_plans"] = plans
        if slices := finite_slice_plans(module, finite):
            report["conditional_tile_slices"] = slices
    if matrices := finite_matrix_plans(design, module):
        report["conditional_matrices"] = matrices
    if row_tiles := finite_row_tile_plans(design, module):
        report["conditional_row_tiles"] = row_tiles
    report["proof_obligations"] = {
        "dispatch": dispatch_evidence(design, module, report),
        "readouts": [{"region": i, "witness": witness} for i, region in enumerate(report["regions"])
                     if (witness := readout_witness(design, region)) is not None],
    }
    return report
