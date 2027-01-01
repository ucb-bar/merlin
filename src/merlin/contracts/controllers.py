"""Typed hardware-controller declarations for software specifications.

Expose geometry and effect primitives together so authors do not need to
know which internal projection implements each declaration.
"""

from .isa.access import WindowCopies
from .isa.block_stream import (
    BlockDrain,
    BlockStream,
    PlaneLayout,
    ResidentProduct,
)
from .isa.contraction import (
    ElementWidths,
    MatrixLayout,
    PanelLoads,
)
from .isa.effects import footprint, requires
from .isa.equations import Bytes, Equations, LoopInputs, Rows
from .isa.host_interface import (
    BlockPort,
    Controls,
    HostInterface,
    InterleavedStore,
    PlaneLoad,
    Retained,
    TableLoad,
    TileLoad,
)
from .isa.launch_rows import RowUse
from .isa.matrix import Matmul, MatrixTransfer, PanelRead, TileDMA, panel_pair
from .isa.packing import (
    InterleavedRows,
    PackedTable,
    PairAxis,
    PitchedPlane,
    Sideband,
)
from .isa.paired import PairedTiles, PanelFormat
from .isa.raster import ChannelsLast
from .isa.rocc import Sequencer
from .isa.rocc_binding import axis_fields, register_pair
from .isa.row_interface import RowInterface
from .isa.row_port import RowBuffer, ScalarPort
from .isa.row_products import ScaledRows
from .isa.sequence import Schedule, Stage, invalidates
from .isa.spatial import PoolWindow
from .isa.stencil import Bias, Conv2D, FilterPlane, ImagePlane, Stencil
from .isa.traversal import Launch, ProductStages, TileGrid
from .isa.visits import VisitAxis

__all__ = [
    "Bias",
    "BlockDrain",
    "BlockPort",
    "BlockStream",
    "Bytes",
    "ChannelsLast",
    "Controls",
    "Conv2D",
    "ElementWidths",
    "Equations",
    "FilterPlane",
    "HostInterface",
    "ImagePlane",
    "InterleavedRows",
    "InterleavedStore",
    "Launch",
    "LoopInputs",
    "Matmul",
    "MatrixLayout",
    "MatrixTransfer",
    "PackedTable",
    "PairAxis",
    "PairedTiles",
    "PanelFormat",
    "PanelLoads",
    "PanelRead",
    "PitchedPlane",
    "PlaneLayout",
    "PlaneLoad",
    "PoolWindow",
    "ProductStages",
    "ResidentProduct",
    "Retained",
    "RowBuffer",
    "RowInterface",
    "RowUse",
    "Rows",
    "ScalarPort",
    "ScaledRows",
    "Schedule",
    "Sequencer",
    "Sideband",
    "Stage",
    "Stencil",
    "TableLoad",
    "TileDMA",
    "TileGrid",
    "TileLoad",
    "VisitAxis",
    "WindowCopies",
    "axis_fields",
    "footprint",
    "invalidates",
    "panel_pair",
    "register_pair",
    "requires",
]
