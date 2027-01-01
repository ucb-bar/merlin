"""Host commands, matrix products and convolution share one row and scale interface."""

from functools import cached_property

from merlin.contracts import architecture as hw
from merlin.contracts import controllers as ctrl
from merlin.contracts.controllers import Bytes, Equations, Rows, Stage
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.matrix import PlaneReads
from merlin.contracts.isa.rocc import InstructionCatalog
from merlin.contracts.views import Record

from . import config, nums
from .config import VPU_WRITERS, MxGemminiConfig
from .isa import LoopWS, MxGemminiISA, ScaleWindow, Transfers
from .isa_encoding import FULL_PRECISION
from .nums import BF16, FP8_SINGLE, FP32, Packing

v, flag = Symbols(), Symbols(flags=True)
vpu_scalar = MxGemminiISA.VPU_EXEC.ADDS, MxGemminiISA.VPU_EXEC.MULS
row = Bytes(v.config.VECTOR_LANES * v.bytes.bf16)
LOCAL = ctrl.RowBuffer("vpu_scratchpad", VPU_WRITERS.memory, Rows(v.config.SCRATCHPAD_ROWS), row)
DMA = ctrl.TileDMA(
    bus=config.HOST_DMA, lanes=v.sw.mesh_dim, element=v.bytes.operand,
    accumulator=config.Accumulator.entry, offset_bits=config.OFFSET_BITS,
)
SCALES = ctrl.PlaneLoad("MX_LOAD_SCALES", "E8M0 scale DMA", direct=("i", "j", "k", "resident"))
FULL_TABLES, HALF_TABLES = ctrl.PackedTable.banks(
    nums.FP6_TABLE, beat_bytes=config.LUT_WORD_BYTES, count_bits=Transfers.lut_words.bit_length(),
    full=v.config.CODEBOOK_TABLES, half=v.config.CODEBOOKS_PER_HALF, address_bits=config.PHYSICAL_BITS,
)


def mode(isa: InstructionCatalog) -> ctrl.Retained:
    return ctrl.Retained(isa, "CONFIG", "execute", output="out_format", c_stride=1, **Transfers.direct)


class MxGemminiSoftware(hw.SystolicArchitecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = config.UNRESOLVED
    scratchpad_format = "packed_byte", 8
    scratchpad_mapping = "contiguous_rows"
    accumulator_format = "bf16", DMA.accumulator.element
    auxiliary = ("scale_memory",)
    dma_unordered = ("load", "store")

    def compute(self) -> hw.Compute:
        isa = self.isa
        return self.scaled(
            isa.matrix, tile=self.cfg.dim, windows=self.cfg.windows, result=hw.result(BF16, FP32),
            state={"configure": mode(isa).instruction}, direct_retains=("rhs",),
            settings=isa.matrix.settings("bind_scales", "bind_scale_strides") | isa.panels,
            table_state={"load_activation_codebooks": isa["MX_LOAD_LUT"]},
            table_settings=isa.matrix.settings("bind_weight_codebooks"),
            projection=nums.fp8_dot, matmul_fp4=nums.fp4_dot, matmul_fp6_lut=nums.fp6_lut_dot,
        )

    def execution(self) -> hw.Execution:
        isa = self.isa
        return hw.Execution.fenced(
            isa, ingress="rocc_ready_valid", source=config.STORE_ORDER, visibility=config.VISIBILITY,
            selectors=hw.IssueSelectors(("load", "execute", "store", "vector"), source=config.ISSUE),
            ordered=hw.StoreUpdates(output_format=mode(isa).full_update, scale_output=isa.step("CONFIG_SCALE_MEM")),
            dispatched=hw.StoreUpdates(codebook_enabled=isa.lut_updates) if isa.lut_updates else None,
            row_writers=VPU_WRITERS,
        )

    def interface(self) -> hw.Interface:
        isa = self.isa
        codes = ctrl.TileLoad(isa["MVIN"], "scratchpad tile", when=Transfers.load,
                              context={"pixel_repeats": 1}, copy=("shrunk", "scale"))
        tables = (ctrl.TableLoad(isa["MX_LOAD_LUT"], "codebooks", FULL_TABLES),) if self.cfg.codebook_tables else ()
        loop = MatrixLoop(isa, products=ctrl.ProductStages.resident(isa, "PRELOAD"))
        store = loop.stores.readout(
            isa["MVOUT"], mirror=isa["STORE_SPAD"], selector=v.source_is_accumulator,
            raw="scratchpad rows", converted="accumulator rows", local_when=Transfers.local,
        )
        return ctrl.BlockStream(
            host=config.HOST, image=config.IMAGE,
            configuration=mode(isa),
            controls=ctrl.Controls.on_flush(isa, settings=("MX_SCALE_FMT", "MX_LUT_DISABLE"), other=("CLKGATE_EN",)),
            buffer=LOCAL, dma=DMA, loads=(codes, SCALES, *tables), stores=(store,),
            product=loop.local_product(), other_controllers=(ConvolutionLoop,), vector=self.vector(),
            convert=isa["SPAD_REQUANT"], group=v.sw.scale_block,
            drain=ctrl.BlockDrain(read_slots=8, delay=3),
            profile="mx.e4m3_spad.v1", limits=config.MODEL_LIMITS, sources=config.EFFECT_SOURCES,
        )

    def profile(self, profile: Record) -> hw.Option:
        mapping = self.vector().mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim)
        return hw.Option("mx_vpu_profile", config.select_vpu(self.cfg, profile), (mapping,))

    def vector(self) -> ctrl.ScalarPort:
        return ctrl.ScalarPort.select(
            self.isa[VPU_WRITERS.command], vpu_scalar, disabled="broadcast", buffer=LOCAL,
            format="bf16", element=nums.VPU.format, arithmetic=nums.VPU.scalar, live_buffers=2,
        )


class ArrayLoop(ctrl.Schedule):
    """Matrix and convolution issue the same interleaved store and scale stream."""

    @cached_property
    def stores(self) -> ctrl.InterleavedStore:
        return ctrl.InterleavedStore(
            port=Transfers.port, pitch=Transfers.port.byte_stride, requires=Transfers.unpooled,
            formats=Packing.formats(mode(self.isa).fields), width=Bytes(v.beat), separate=Packing.separate, paired=~flag.act_quad,
            window=ScaleWindow.walk, emit=~flag.bf16,
            sideband=ctrl.Sideband(
                "requantizer scales", v.scale_base, Bytes(v.walk_bytes), config.SCALE_DMA_BYTES,
                address_bits=config.PHYSICAL_BITS, cursor_reset=ScaleWindow.current.counter_reset,
            ),
        )


class MatrixLoop(LoopWS, ArrayLoop, command="LOOP_WS", source=config.controller("LoopMatmul")):
    """Each weight tile stays in the array across I."""

    domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=DMA.offset_limit)
    resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)
    blocks = domain.grouped_along(v.K, elements=v.sw.scale_block, step=v.T)
    tiles = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2, address_limit=DMA.loop_end, fold=Packing.fold)
    constants = Equations(DMA.geometry, blocks.constants)
    overwrites = ctrl.invalidates(*LoopWS.updates)
    local_rows = resident.footprint(
        requires=LoopWS.local, complete=Packing.full_groups, sums=("accumulator", Packing.accumulator_rows),
        output=Rows(v.c_spad_row), per_tile=Packing.bf16_rows_per_tile, write=v.stores_spad, direct=Transfers.bypass,
    )

    @cached_property
    def scales(self) -> PlaneReads:
        return self.blocks.planes(
            SCALES.pitched(self.isa), rows=v.scale_rows,
            lhs=ctrl.ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
            rhs=ctrl.ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed),
        )

    def local_product(self) -> ctrl.ResidentProduct:
        planes = ctrl.PlaneLayout.resident(
            self.scales, formats=self.stores.formats, tags=(v.act_quad, v.weight_quad), reset=(0, 0),
            window=ScaleWindow.shape, when=LoopWS.reuse, preserves=ScaleWindow.preserves,
            mirror=ScaleWindow.mirror, bank=1 - ScaleWindow.current.act_half,
        )
        launch = self.registers.command
        return ctrl.ResidentProduct(
            controller=self, settings=("local", "bounds"), planes=planes,
            when=ctrl.requires(skip_stages=LoopWS.skip_loaders, spad_only=1, transpose_a=0, transpose_b=0, full_c=0, resadd=0),
            accumulate=launch.accumulate, destination=launch.c_spad_row, advance=launch.inc_acc_address, tiled=launch.reuse_tiled,
            format=FP8_SINGLE, scale=nums.E8M0_SCALE, dma_alignment=config.SCALE_DMA_BYTES,
            outputs={FP8_SINGLE.config_code: "tiled E4M3", FULL_PRECISION: "BF16"},
            endpoints=self.resident.endpoints, unused_addresses=(v.A_lut, v.B_lut, v.A_scale, v.B_scale),
        )

    def schedule(self, r: ctrl.Sequencer) -> tuple[ctrl.LoopInputs, tuple[Stage, ...]]:
        inputs = self.resident.bind_panels(
            r.bounds, r.local, operands=(r.operands, r.operand_strides), results=(r.result, r.result_stride),
            scales=(r.bind_scales, r.bind_scale_strides), tables=r.bind_weight_codebooks,
        )
        MVIN, MVIN2, MVIN3 = DMA.loads(self.load_ports("MVIN"))
        A = MVIN(v.A, transpose=v.transpose_a)
        B = MVIN2(v.B, transpose=v.transpose_b, trim=False)
        D = MVIN3(v.D, narrow=v.low_d, requires=v.bias_width_matches)
        C = self.domain.output(v.C, self.tiles)
        product = C.write(A @ B + D)

        layout = Equations(
            Packing.pairing, self.tiles.geometry(r.bounds.pad_i), Packing.pitches,
            bias_width_matches=v.low_d == D.via.flag("shrunk"),
            store_aligned=self.tiles.aligned(skip=v.skip_store), layernorm=self.layernorm,
        )
        fetch = product.fetch(
            self.flags, self.stores.host, layout, DMA.bursts, requires=self.active,
            MX_LOAD_SCALES=self.scales.requests,
            MX_LOAD_LUT=tuple(HALF_TABLES.request(*table) for table in Packing.lookups),
        )
        multiply = self.domain.issue(
            self.products, self.routing, Packing.tables(self.blocks.complete), self.scales.equations, ScaleWindow.selected,
            enabled=v.executes, CONFIG_SCALE_MEM=v.executes * v.scale_managed,
        )
        host, local = self.isa.issued("MVOUT", "STORE_SPAD")
        writeback = self.stores.tiles(
            product, host, when=v.stores_C, valid=self.store, local=(local, v.stores_spad, v.tsplit),
            pitches=(v.C_row_tile, v.C_col_tile), paired=v.tag_paired, split=v.tag_split,
        )
        return inputs, (fetch, multiply, writeback)


class ConvolutionLoop(ArrayLoop, command="LOOP_CONV_WS", source=config.controller("LoopConv")):
    """Reuse each filter group across the pixel raster."""

    constants = DMA.geometry
    sweep = ctrl.ChannelsLast.square(DMA, pitches=(v.in_stride, v.weight_stride, v.out_stride))
    when = sweep.nonempty
    overwrites = ctrl.invalidates((Transfers.settings.load, sweep.configured))
    product_when = sweep.raster.fits_rows(v.config.ACCUMULATOR_ROWS // config.CONV_SLOTS)

    def schedule(self, r: ctrl.Sequencer) -> tuple[ctrl.LoopInputs, Stage]:
        image, tile, kernel, layout = r.image, r.tile, r.kernel, r.strides
        bias, source = ctrl.register_pair(r.inputs)
        weights, destination = ctrl.register_pair(r.outputs)
        X = ctrl.ImagePlane(source, (image.input_rows, kernel.input_columns), image.input_channels, layout.input_stride)
        W = ctrl.FilterPlane(weights, tile.kernel_dim, layout.weight_stride, channelwise=v.depthwise)
        D = ctrl.Bias(bias, skip=v.no_bias)
        Y = ctrl.ImagePlane(destination, (image.output_rows, image.output_columns), image.output_channels, layout.output_stride)
        convolution = ctrl.Conv2D(
            X, W, stride=image.stride, dilation=layout.kernel_dilation, decimate=v.downsample,
            vertical=(kernel.up_padding, kernel.down_padding), horizontal=(kernel.left_padding, kernel.right_padding),
        )
        product = Y.write(convolution + D)
        return self.sweep.filter_stationary(
            product, self.products, batch=image.batch, padding=image.padding, taps=v.pixels_per_row,
            tile=(tile.batches, layout.output_rows, layout.output_columns, tile.channels),
            reduction=(kernel.kernel_rows, kernel.kernel_columns, kernel.kernel_channels),
            commands=self.isa.issued("MVIN2", "MVIN3", "MVOUT", "CONFIG"), output=self.stores,
        )
