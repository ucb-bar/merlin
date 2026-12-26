"""Observable obligations for the optimization library.

The executable checker and required hardware traits come from the installed
catalog. These review conditions describe what to look for on the next binary.
They cannot authorize a rewrite or establish a speedup.
"""

# Entry, semantic condition, storage whose ownership matters, observable change, potential cost.
RULES = {
    "layout.propagate": (
        "Consumers agree on the permutation and padding", "tensor strides and packed tiles",
        "fewer materialized transposes", "strided access or repacking",
    ),
    "move.split_rows": (
        "Every piece is legal and covers the original interval once", "transfer rows and bank boundaries",
        "requests fit the mover limits", "more requests and setup",
    ),
    "contract.accumulate": (
        "The reduction and accumulator precision permit continuation", "partial sums",
        "fewer partial-sum round trips", "longer accumulator occupancy",
    ),
    "contract.rotate_slots": (
        "Each prior reader completes before its slot is overwritten", "weight slots and accumulators",
        "alternating owners with completed reuse", "more live slots and waits",
    ),
    "config.elide": (
        "Every written field already has the requested value", "configuration registers",
        "fewer setters", "additional control flow",
    ),
    "config.hoist_loops": (
        "The loop runs and its invariant setters commute with entry effects", "configuration registers",
        "fewer executed setters", "longer configuration lifetime",
    ),
    "config.counted_cleanup": (
        "Every reaching iteration supplies the same state", "configuration registers",
        "fewer setters on counted paths", "specialized prologue",
    ),
    "storage.temporaries": (
        "Private copies agree and overlapping lifetimes have disjoint allocations", "local allocations",
        "fewer copies or lower peak address", "bank contention",
    ),
    "completion.fuse_streams": (
        "Each stream preserves order and observes its required drains", "independent stream buffers",
        "interleaved streams with the same completion edges", "queue pressure",
    ),
    "dense.reuse_operands": (
        "The retained operand is invariant and survives through its last consumer", "scratchpad",
        "fewer input bytes with equal logical coverage", "more live rows",
    ),
    "dense.reuse_array": (
        "Following products use the same weight tile without clobber", "array weights",
        "more products per fresh weight", "loop interchange and setup",
    ),
    "dense.widen_loads": (
        "Joined transfers cover adjacent tiles with compatible strides and limits", "transfer windows",
        "fewer requests for equal bytes", "larger live bands",
    ),
    "dense.overlap_loads": (
        "Moved loads dominate their uses without overwriting live rows", "scratchpad windows",
        "smaller input prefix before compute", "more sites, setup or queue pressure",
    ),
    "dense.stage_weights": (
        "Independent K slots, one M tile, matching producers and readers, no explicit completion edges",
        "two disjoint weight banks with capacity for all reduction slots",
        "more weight bank switches at equal requests, bytes and product order",
        "larger issue prefix, paired loop body and more live rows",
    ),
    "dense.compact": (
        "The chosen block fits all operand and output stores", "scratchpad and accumulator",
        "bounded panel footprint", "more loop iterations",
    ),
    "dense.panel_pipeline": (
        "Panel reuse respects read, write and completion hazards", "two reduction windows",
        "overlapping issue intervals with valid reuse", "additional panel storage",
    ),
    "dense.m_panels": (
        "Every row panel uses the same unmodified right operand", "retained weights",
        "fewer repeated weight requests", "longer weight residency",
    ),
    "dense.panel_epochs": (
        "All reductions retain their original dependencies across the merged epoch", "partial sums and completion queues",
        "fewer drains", "queue backpressure",
    ),
    "dense.readout_overlap": (
        "The finalized output has compatible readout and no pending write", "output accumulator",
        "readouts among later products", "writeback contention",
    ),
    "dense.ready_readout": (
        "The tile is finalized and has a valid store destination", "accumulator owners",
        "earlier readout of finished tiles", "issue fragmentation",
    ),
    "dense.pipeline": (
        "The selected pipeline checks every product, consumer and completion", "operand panels and output tiles",
        "smaller issue gaps", "extra buffers and setup",
    ),
    "dense.segmented_pipeline": (
        "Each segment preserves the K chain and observable stores", "retained operands and segments",
        "fewer repeated transfers", "segment boundaries",
    ),
    "dense.segmented_tile_loads": (
        "Each wide segment projects to the same scalar tiles", "transfer bands",
        "fewer segmented loads", "tail fragmentation",
    ),
    "dense.panel_tile_loads": (
        "Wide panel accesses preserve all dependencies and drains", "panel bands",
        "fewer panel loads", "additional live rows",
    ),
    "dense.row_join": (
        "Rows share compatible reduction and readout contracts", "row tile",
        "fewer repeated column loads", "larger output tile",
    ),
    "dense.shared_lhs_group": (
        "Members use the same unmodified left operand", "shared left panel",
        "fewer left requests", "group storage and longer lifetime",
    ),
    "dense.shared_rhs": (
        "Members use the same unmodified right operand", "shared right panel",
        "fewer weight requests", "group storage and longer lifetime",
    ),
    "dense.shared_rhs_panels": (
        "Full and tail panels preserve each member's output", "shared weight panels",
        "bounded static sites across panels", "tail code",
    ),
    "dense.array_retention": (
        "The preloaded weights remain live across later row iterations", "array weights",
        "fewer fresh preloads", "peeled iteration",
    ),
    "conv.rhs_residency": (
        "Every window uses the same packed weights and readout policy", "filter rows",
        "fewer filter loads", "less space for image rows",
    ),
    "spatial.grouped_rolling_window": (
        "Adjacent windows share rows and every live row fits in the ring", "image ring",
        "fewer transport fences", "more ring storage",
    ),
}


def contract(entry):
    condition, storage, effect, cost = RULES[entry["id"]]
    return {
        "id": entry["id"], "precondition": condition, "storage": storage, "expected_effect": effect,
        "possible_cost": cost, "checker": entry["checker"], "test": entry["test"],
        **{k: entry.get(k, []) for k in ("requires", "any", "needs")},
        "probe": entry.get("cca", {}).get("probe"), "admission": "unchecked",
    }


def catalog():
    from merlin import library

    return {key: contract(entry) for key, entry in library.catalog().items()}
