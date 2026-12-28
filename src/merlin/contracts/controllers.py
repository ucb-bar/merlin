"""Typed hardware-controller declarations for software specifications.

Expose geometry and effect primitives together so authors do not need to
know which internal projection implements each declaration.
"""

from .isa.block_stream import (
    BlockConversion,
    BlockPort,
    BlockStream,
    ResidentProduct,
    Retained,
)
from .isa.contraction import ElementWidths, Panel, PanelLoads, TiledProduct
from .isa.effects import action, footprint, requires
from .isa.equations import Axis, Bytes, Equations, LoopInputs, walk
from .isa.packing import DualReadout, InterleavedRows, PackedTable, PairAxis, Sideband
from .isa.paired import PairedTiles, PanelFormat
from .isa.raster import FilterSweep, Raster, RasterProduct
from .isa.rocc_binding import axis_fields, settings
from .isa.row_interface import LocalAddress, RowInterface
from .isa.row_port import ScalarPort
from .isa.row_products import ScaledRows
from .isa.sequence import Sequence, invalidates
from .isa.spatial import FilterTile, PoolWindow, SpatialTile
from .isa.stencil import Bias, FilterPlane, ImagePlane, Pooling, Sampling, Stencil
from .isa.traversal import ProductLoop, ProductStages, TileGrid

__all__ = [
    "Axis",
    "Bias",
    "BlockConversion",
    "BlockPort",
    "BlockStream",
    "Bytes",
    "DualReadout",
    "ElementWidths",
    "Equations",
    "FilterPlane",
    "FilterSweep",
    "FilterTile",
    "ImagePlane",
    "InterleavedRows",
    "LocalAddress",
    "LoopInputs",
    "PackedTable",
    "PairAxis",
    "PairedTiles",
    "Panel",
    "PanelFormat",
    "PanelLoads",
    "PoolWindow",
    "Pooling",
    "ProductLoop",
    "ProductStages",
    "Raster",
    "RasterProduct",
    "ResidentProduct",
    "Retained",
    "RowInterface",
    "Sampling",
    "ScalarPort",
    "ScaledRows",
    "Sequence",
    "Sideband",
    "SpatialTile",
    "Stencil",
    "TileGrid",
    "TiledProduct",
    "action",
    "axis_fields",
    "footprint",
    "invalidates",
    "requires",
    "settings",
    "walk",
]
