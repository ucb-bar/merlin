"""Host commands, matrix products and convolution share one row and scale interface."""

from merlin.contracts import architecture as hw
from merlin.contracts import controllers as ctrl
from merlin.contracts.controllers import Bytes, Equations, Rows, Stage
from merlin.contracts.formulas import Symbols, negate
from merlin.contracts.views import Record

from . import config, nums
from .config import VPU_WRITERS, MxGemminiConfig
from .isa import CATALOG, LoopWS, MxGemminiISA, ScaleWindow, Transfers
from .isa_encoding import FULL_PRECISION
from .nums import BF16, FP8_SINGLE, FP32, Packing

v = Symbols()
row = Bytes(v.config.VECTOR_LANES * v.bytes.bf16)
LOCAL = ctrl.RowBuffer("vpu_scratchpad", VPU_WRITERS.memory, Rows(v.config.SCRATCHPAD_ROWS), row)
DMA = ctrl.TileDMA(
    bus=config.HOST_DMA, lanes=v.sw.mesh_dim, element=v.bytes.operand,
    accumulator_bytes=config.ACCUMULATOR_LANE_BYTES, offset_bits=config.OFFSET_BITS,
)
FULL_TABLES, HALF_TABLES = ctrl.PackedTable.banks(
    nums.FP6_TABLE, beat_bytes=config.SCALE_WORD_BYTES, address_bits=config.PHYSICAL_BITS, count_bits=7,
    full=v.config.CODEBOOK_TABLES, half=v.config.CODEBOOKS_PER_HALF,
)
MODE = ctrl.Retained.from_catalog(CATALOG, "CONFIG", "execute")
OUTPUT = ctrl.InterleavedStore(
    dma=DMA, port=Transfers.port, pitch=Transfers.port.byte_stride, requires=Transfers.unpooled,
    formats=Packing.formats(MODE.fields), width=Bytes(v.beat), separate=Packing.separate, paired=negate(v.act_quad),
    window=ScaleWindow.walk, emit=negate(v.bf16),
    sideband=ctrl.Sideband(
        "requantizer scales", v.scale_base, Bytes(v.walk_bytes), config.SCALE_DMA_BYTES,
        address_bits=config.PHYSICAL_BITS, cursor_reset=ScaleWindow.current.counter_reset,
    ),
)


class MxGemminiSoftware(hw.SystolicArchitecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = config.UNRESOLVED
    engine = "array"
    scratchpad_format = "packed_byte", 8
    scratchpad_mapping = "contiguous_rows"
    accumulator_format = "bf16", BF16
    auxiliary = ("scale_memory",)
    dma_unordered = ("load", "store")

    def compute(self) -> hw.Compute:
        isa = self.isa
        return self.sequenced(
            MatrixLoop.command, result=hw.result(BF16, FP32), state={"configure": isa["CONFIG"]},
            settings=isa.scales | isa.panels,
        ).scaled(
            isa.modes, tile=self.cfg.dim, windows=self.cfg.windows, direct_retains=("rhs",),
            names={FP8_SINGLE: "projection", nums.FP4_QUAD: "matmul_fp4", nums.FP6_LUT: "matmul_fp6_lut"},
            table_state={"load_activation_codebooks": isa["MX_LOAD_LUT"]}, table_settings=isa.luts,
        )

    def execution(self) -> hw.Execution:
        isa = self.isa
        return hw.Execution.fenced(
            isa, ingress="rocc_ready_valid", source=config.STORE_ORDER, visibility=config.VISIBILITY,
            selectors=hw.IssueSelectors(("load", "execute", "store", "vector"), source=config.ISSUE),
            ordered=hw.StoreUpdates(output_format=MODE.full_update(isa), scale_output=isa.step("CONFIG_SCALE_MEM")),
            dispatched=hw.StoreUpdates(codebook_enabled=isa.lut_updates) if isa.lut_updates else None,
            row_writers=VPU_WRITERS,
        )

    def interface(self) -> hw.Interface:
        return ctrl.BlockStream(
            bus=self.host(), host=config.HOST, image=config.IMAGE, local=self.isa.local, memories=self.memory.rtl,
            product=RESIDENT, other_controllers=(ConvolutionLoop,), vector=self.vector(),
            conversion=ctrl.BlockConversion(
                instruction=self.isa["SPAD_REQUANT"], group=v.sw.scale_block, width=DMA.lanes, input_bytes=v.bytes.bf16,
                tiled="tiled", resident="resident", drain=ctrl.BlockDrain(read_slots=8, delay=3),
            ),
            profile="mx.e4m3_spad.v1", limits=config.MODEL_LIMITS, sources=config.EFFECT_SOURCES,
        )

    def profile(self, profile: Record) -> hw.Option:
        mapping = self.vector().mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim)
        return hw.Option("mx_vpu_profile", config.select_vpu(self.cfg, profile), (mapping,))

    def vector(self) -> ctrl.ScalarPort:
        return ctrl.ScalarPort.from_catalog(
            self.isa, VPU_WRITERS.command, selector="op", disabled="broadcast", buffer=LOCAL,
            format="bf16", element=BF16, arithmetic=nums.VPU, live_buffers=2,
        )

    def host(self) -> ctrl.HostInterface:
        isa = self.isa
        codes = ctrl.TileLoad.rows(isa["MVIN"], "scratchpad tile", DMA, when=Transfers.load,
                                   context={"pixel_repeats": 1}, copy=("shrunk", "scale"))
        scales = ctrl.PlaneLoad(isa["MX_LOAD_SCALES"], "E8M0 scale DMA", direct=("i", "j", "k", "resident"))
        tables = (ctrl.TableLoad(isa["MX_LOAD_LUT"], "codebooks", FULL_TABLES),) if self.cfg.codebook_tables else ()
        store = OUTPUT.readout(
            isa["MVOUT"], mirror=isa["STORE_SPAD"], selector=v.source_is_accumulator,
            raw="scratchpad rows", converted="accumulator rows", local_when=Transfers.local,
        )
        return ctrl.HostInterface(
            stages=ctrl.ProductStages.resident(isa, "PRELOAD"), buffer=LOCAL, address_limit=DMA.address_limit,
            configuration=MODE.writes("out_format", c_stride=1, **Transfers.direct),
            controls=ctrl.Controls.on_flush(isa, settings=("MX_SCALE_FMT", "MX_LUT_DISABLE"), other=("CLKGATE_EN",)),
            loads=(codes, scales, *tables), stores=(store,),
        )


class MatrixLoop(ctrl.Schedule, command="LOOP_WS", source=config.controller("LoopMatmul")):
    """Each weight tile stays in the array across I."""

    domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
    resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
    blocks = domain.grouped_along(v.K, elements=v.sw.scale_block, step=v.T)
    output = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2, address_limit=DMA.loop_end, fold=Packing.fold)
    scales = blocks.planes(
        ctrl.PlaneLoad.pitched(CATALOG, "MX_LOAD_SCALES"), rows=v.scale_rows, beat_bytes=config.SCALE_WORD_BYTES,
        lhs=ctrl.ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
        rhs=ctrl.ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed),
    )
    constants = Equations(DMA.geometry, blocks.constants)
    when = LoopWS.launch
    product_when = LoopWS.valid
    overwrites = ctrl.invalidates(*LoopWS.updates)
    local_rows = resident.footprint(
        requires=LoopWS.local, complete=Packing.full_groups, sums=("accumulator", Packing.accumulator_rows),
        output=Rows(v.c_spad_row), per_tile=Packing.bf16_rows_per_tile, write=v.stores_spad, direct=Transfers.bypass,
    )
    planes = ctrl.PlaneLayout.resident(
        scales, formats=OUTPUT.formats, tags=(v.act_quad, v.weight_quad), reset=(0, 0),
        window=ScaleWindow.shape, when=LoopWS.reuse, preserves=ScaleWindow.preserves,
        mirror=ScaleWindow.mirror, bank=1 - ScaleWindow.current.act_half,
    )

    def schedule(self, r: ctrl.Registers) -> tuple[ctrl.LoopInputs, tuple[Stage, ...]]:
        inputs = self.resident.bind_panels(
            r.bounds, r.local, operands=(r.operands, r.operand_strides), results=(r.result, r.result_stride),
            scales=(r.bind_scales, r.bind_scale_strides), tables=r.bind_weight_codebooks,
        )
        MVIN, MVIN2, MVIN3 = self.load_ports("MVIN", "MVIN2", "MVIN3")
        A = DMA.input(v.A).via(MVIN, transpose=v.transpose_a)
        B = DMA.input(v.B).via(MVIN2, transpose=v.transpose_b, trim=False)
        D = DMA.input(v.D, narrow=v.low_d).via(MVIN3, requires=v.bias_width_matches)
        layout = Equations(
            Packing.pairing, self.output.geometry(r.bounds.pad_i), Packing.pitches,
            bias_width_matches=v.low_d == MVIN3.flag("shrunk"),
            store_aligned=self.output.aligned(skip=v.skip_store), layernorm=LoopWS.layernorm,
        )
        setup = Stage(equations=Equations(LoopWS.flags, OUTPUT.host, layout, DMA.bursts))
        fetch = self.domain.loads(A @ B + D).fetch(
            limit=self.output.address_limit, requires=LoopWS.active, MX_LOAD_SCALES=self.scales.requests,
            MX_LOAD_LUT=tuple(HALF_TABLES.request(*table) for table in Packing.lookups),
        )
        mux = Equations(LoopWS.issue, Packing.tables(self.blocks.complete), self.scales.equations, ScaleWindow.selected)
        scale = Stage(equations=mux, counts=LoopWS.counts)
        multiply = self.domain.issue(self.products, enabled=v.executes)
        host, local = self.issued("MVOUT", "STORE_SPAD")
        store = OUTPUT.tiles(
            self.output, host, v.C, when=v.stores_C, valid=LoopWS.store, local=(local, v.stores_spad, v.tsplit),
            pitches=(v.C_row_tile, v.C_col_tile), paired=v.tag_paired, split=v.tag_split,
        )
        return inputs, (setup, fetch, scale, multiply, store)


RESIDENT = ctrl.ResidentProduct(
    controller=MatrixLoop, settings=("local", "bounds"), planes=MatrixLoop.planes,
    when=ctrl.requires(skip_stages=LoopWS.skip_loaders, spad_only=1, transpose_a=0, transpose_b=0, full_c=0, resadd=0),
    accumulate="accumulate", destination="c_spad_row", advance="inc_acc_address", tiled="reuse_tiled",
    format=FP8_SINGLE, scale=nums.E8M0_SCALE, dma_alignment=config.SCALE_DMA_BYTES,
    outputs={FP8_SINGLE.config_code: "tiled E4M3", FULL_PRECISION: "BF16"},
    accumulator_group=config.ACCUMULATOR_GROUP, accumulator_bits=8 * config.ACCUMULATOR_LANE_BYTES,
    unused_addresses=("A_lut", "B_lut", "A_scale", "B_scale"), **MatrixLoop.resident.ports,
)


class ConvolutionLoop(ctrl.Schedule, command="LOOP_CONV_WS", source=config.controller("LoopConv")):
    """Reuse each filter group across the pixel raster."""

    constants = DMA.geometry
    sweep = ctrl.ChannelsLast.square(DMA, pitches=(v.in_stride, v.weight_stride, v.out_stride))
    when = sweep.nonempty
    overwrites = ctrl.invalidates((v.CONFIG_CMD.load, sweep.configured))
    product_when = sweep.raster.fits_rows(v.config.ACCUMULATOR_ROWS // config.CONV_SLOTS)

    def schedule(self, r: ctrl.Registers) -> tuple[ctrl.LoopInputs, Stage]:
        image, tile, kernel, layout = r.image, r.tile, r.kernel, r.strides
        inputs = self.sweep.bind(
            image=(image.batch, image.input_rows, kernel.input_cols, image.input_channels),
            result=(image.output_rows, image.output_columns, image.output_channels),
            tile=(tile.batches, layout.output_rows, layout.output_cols, tile.channels),
            reduction=(kernel.kernel_rows, kernel.kernel_cols, kernel.kernel_channels),
            kernel=tile.kernel_size, stride=image.stride, padding=image.padding,
            pitches=(layout.input_stride, layout.weight_stride, layout.output_stride),
            bias_activation=ctrl.register_pair(r.inputs), filter_output=ctrl.register_pair(r.outputs),
        )
        return inputs, self.sweep.filter_stationary(
            self.products, taps=v.pixels_per_row, dilation=layout.kernel_dilation,
            vertical=(kernel.up_pad, kernel.down_pad), horizontal=(kernel.left_pad, kernel.right_pad),
            commands=self.issued("MVIN2", "MVIN3", "MVOUT", "CONFIG"),
            contiguous=negate(v.downsample), depthwise=v.depthwise, use_bias=negate(v.no_bias), output=OUTPUT,
        )
