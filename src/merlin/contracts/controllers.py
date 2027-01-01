"""Typed hardware-controller declarations for software specifications.

Expose geometry and effect primitives together so authors do not need to
know which internal projection implements each declaration.
"""

from .isa.access import WindowCopies
from .isa.block_stream import (
    BlockConversion,
    BlockDrain,
    BlockStream,
    PlaneLayout,
    PlaneMirror,
    ResidentProduct,
)
from .isa.contraction import (
    ElementWidths,
    MatrixLayout,
    Panel,
    PanelLoads,
    PanelPort,
    TiledProduct,
)
from .isa.effects import action, footprint, requires
from .isa.equations import Axis, Bytes, Equations, LoopInputs, Rows, walk
from .isa.host_interface import (
    BlockPort,
    Controls,
    HostInterface,
    InterleavedStore,
    PlaneLoad,
    Retained,
    RowStore,
    TableLoad,
    TileLoad,
)
from .isa.launch_rows import RowUse
from .isa.matrix import Matmul, PackedPanel, PanelRead, ScalePlane, TileDMA, panel_pair
from .isa.packing import (
    DualReadout,
    InterleavedRows,
    PackedTable,
    PairAxis,
    PitchedPlane,
    Sideband,
)
from .isa.paired import PairedTiles, PanelFormat
from .isa.raster import ChannelsLast, FilterSweep, Raster, RasterProduct
from .isa.rocc_binding import axis_fields, register_pair, settings
from .isa.row_interface import LocalAddress, RowInterface
from .isa.row_port import RowBuffer, ScalarPort
from .isa.row_products import ScaledRows
from .isa.sequence import Registers, Schedule, Sequence, Sequencer, Stage, invalidates
from .isa.spatial import FilterTile, PoolWindow, SpatialTile
from .isa.stencil import Bias, FilterPlane, ImagePlane, Pooling, Sampling, Stencil
from .isa.traversal import ProductLoop, ProductStages, TileGrid
from .isa.visits import VisitAxis

__all__ = [
    "Axis",
    "Bias",
    "BlockConversion",
    "BlockDrain",
    "BlockPort",
    "BlockStream",
    "Bytes",
    "ChannelsLast",
    "Controls",
    "DualReadout",
    "ElementWidths",
    "Equations",
    "FilterPlane",
    "FilterSweep",
    "FilterTile",
    "HostInterface",
    "ImagePlane",
    "InterleavedRows",
    "InterleavedStore",
    "LocalAddress",
    "LoopInputs",
    "Matmul",
    "MatrixLayout",
    "PackedPanel",
    "PackedTable",
    "PairAxis",
    "PairedTiles",
    "Panel",
    "PanelFormat",
    "PanelLoads",
    "PanelPort",
    "PanelRead",
    "PitchedPlane",
    "PlaneLayout",
    "PlaneLoad",
    "PlaneMirror",
    "PoolWindow",
    "Pooling",
    "ProductLoop",
    "ProductStages",
    "Raster",
    "RasterProduct",
    "Registers",
    "ResidentProduct",
    "Retained",
    "RowBuffer",
    "RowInterface",
    "RowStore",
    "RowUse",
    "Rows",
    "Sampling",
    "ScalarPort",
    "ScalePlane",
    "ScaledRows",
    "Schedule",
    "Sequence",
    "Sequencer",
    "Sideband",
    "SpatialTile",
    "Stage",
    "Stencil",
    "TableLoad",
    "TileDMA",
    "TileGrid",
    "TileLoad",
    "TiledProduct",
    "VisitAxis",
    "WindowCopies",
    "action",
    "axis_fields",
    "footprint",
    "invalidates",
    "panel_pair",
    "register_pair",
    "requires",
    "settings",
    "walk",
]
