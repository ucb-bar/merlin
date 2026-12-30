"""Compare spatial and filter grouping under a full resident-weight contract."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class ResidentPanel:
    input_sweeps: int
    spatial_groups: int
    unused_tiles: int
    operand_rows: int
    rows: int
    columns: int


def resident_panels(*, spatial_tiles, filter_tiles, accumulator_tiles, operand_rows,
                    input_rows_per_tile, weight_rows_per_tile, max_spatial_tiles):
    """Enumerate maximal spatial extents for each resident width.

    The caller supplies the actual padded row strides, after reserving other live
    storage. Each width may require several DMA transfers. Admission still needs
    a backend proof for addressing, control and completion.
    """
    if any(type(value) is not int or value < 1 for value in (
        spatial_tiles, filter_tiles, accumulator_tiles, operand_rows,
        input_rows_per_tile, weight_rows_per_tile, max_spatial_tiles,
    )):
        raise ValueError("panel extents, row strides and capacities must be positive integers")
    plans = []
    for width in range(1, min(filter_tiles, accumulator_tiles, operand_rows // weight_rows_per_tile) + 1):
        weight_rows = width * weight_rows_per_tile
        height = min(spatial_tiles, max_spatial_tiles, accumulator_tiles // width,
                     (operand_rows - weight_rows) // input_rows_per_tile)
        if height < 1:
            continue
        sweeps = (filter_tiles + width - 1) // width
        groups = sweeps * ((spatial_tiles + height - 1) // height)
        waste = groups * width * height - spatial_tiles * filter_tiles
        plans.append(ResidentPanel(sweeps, groups, waste, weight_rows + height * input_rows_per_tile,
                                   height, width))
    return sorted(plans)


def reduce_sweeps(plans, incumbent):
    """Return a measured-trial candidate only when fewer sweeps need no extra groups."""
    return min((p for p in plans if p.input_sweeps < incumbent.input_sweeps
                and p.spatial_groups <= incumbent.spatial_groups), default=incumbent)
