"""MX array, scale memory and BF16 vector operations.

The host chooses commands. Only hardware-imposed traversal belongs here.
MatrixLoop and ConvolutionLoop describe work performed inside the sequencers.
"""

from merlin.contracts.architecture import Architecture, Compute, Execution, Interface, MatrixEngine, Option, Storage, Transfers, result
from merlin.contracts.formulas import (
    UNKNOWN, Formula, Symbols, all_of, any_of, bits, ceil_div, maximum, minimum, negate,
)
from merlin.contracts.isa.block_stream import BlockConversion, BlockPort, BlockStream, ResidentProduct, Retained
from merlin.contracts.isa.contraction import Panel, PanelLoads
from merlin.contracts.isa.effects import action, footprint, requires
from merlin.contracts.isa.equations import (
    Address, Axis, BeatAxis, Bytes, Equations, LoopInputs, PairedRows, Rows, Transfer, Window, walk,
)
from merlin.contracts.isa.packing import PackedTable, PairAxis, TileWrite
from merlin.contracts.isa.raster import FilterSweep, Raster, clipped_span
from merlin.contracts.isa.row_interface import LocalAddress
from merlin.contracts.isa.row_port import ScalarPort
from merlin.contracts.isa.sequence import Sequence, Setup, invalidates
from merlin.contracts.isa.spatial import FilterTile, SpatialTile, WindowAxis
from merlin.contracts.isa.traversal import ProductStages, TileGrid
from merlin.contracts.iteration import MATMUL
from merlin.contracts.programming import MatrixOperands, Memory, Mover, TransferLimit, fenced_queues
from merlin.contracts.views import Record

from . import config, nums
from . import isa_encoding as layouts
from .config import DMA_ALIGNED_TO, DMA_MAX_BYTES, SCALE_BLOCK, MxGemminiConfig
from .isa import MxGemminiISA
from .isa_encoding import FULL_PRECISION, SKIP, MxGemminiEncoding
from .nums import BF16, FP6_LUT, FP8_SINGLE, FP32, SCALAR_VPU_ARITHMETIC, SELECTED


PRODUCT = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
OUTPUT_MODE = Retained("CONFIG_CMD", "execute", MxGemminiEncoding.Config.execute, preserve_when="strides_only")
LOCAL = "vpu_scratchpad"
ROW_BYTES = "config.VECTOR_LANES * bytes.bf16"


def scalar_vpu_binding(isa: MxGemminiISA) -> ScalarPort:
    if SCALAR_VPU_ARITHMETIC.format != BF16:
        raise ValueError("MX scalar VPU arithmetic requires BF16")
    return ScalarPort.from_catalog(
        isa, "VPU_EXEC", selector="op", disabled="broadcast", memory="scratchpad",
        storage=LOCAL, row_bytes=ROW_BYTES, format="bf16", arithmetic=SCALAR_VPU_ARITHMETIC, live_buffers=2,
    )


BF16_RESULT = result(BF16, FP32)
MATRIX_PORTS = Setup(
    bind_scales="LOOP_WS_CONFIG_SCALES", bind_scale_strides="LOOP_WS_CONFIG_SCALE_STRIDES",
    bounds="LOOP_WS_CONFIG_BOUNDS", operands="LOOP_WS_CONFIG_ADDRS_AB", result="LOOP_WS_CONFIG_ADDRS_DC",
    operand_strides="LOOP_WS_CONFIG_STRIDES_AB", result_stride="LOOP_WS_CONFIG_STRIDES_DC",
)
CODEBOOKS = Setup(bind_weight_codebooks="LOOP_WS_CONFIG_LUTS")


class MxGemminiSoftware(Architecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = (
        "The source host profile specifies accumulator row capacity but not its bank partition.",
        "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
        "Native projection uses separate scale and codebook windows per loop half. See "
        "config.py for limits. The physical scale banks do not define the logical window mapping "
        "or arbitration.",
        "The DMA bound covers operand rows. Wider accumulator-type loads require an explicit row width.",
        "Bind the selected MX hardware implementation and memory visibility before claiming device execution.",
    )

    def storage(self) -> Storage:
        cfg = self.cfg
        scratchpad = Memory.view("scratchpad", cfg.scratchpad, format="packed_byte", bits=8)
        accumulator = Memory.view("accumulator", cfg.accumulator, format="bf16", bits=BF16.bits)
        return Storage((scratchpad, accumulator), managed={"scale_memory": config.SCALE_MEMORY})

    def transfers(self) -> Transfers:
        # The reservation station compares local rows only. Overlapping host bytes require a fence.
        limit = TransferLimit(DMA_MAX_BYTES, DMA_ALIGNED_TO, DMA_ALIGNED_TO)
        return Transfers((Mover("dma", limit, limit, unordered=("load", "store")),))

    def compute(self) -> Compute:
        isa, dim = self.isa, self.cfg.dim
        array = MatrixEngine(
            isa=isa, launch=isa[MatrixLoop.command], result=BF16_RESULT,
            operands=MatrixOperands(self.memory["scratchpad"], None, self.memory["accumulator"]),
            state={"configure": isa["CONFIG"]},
            settings=MATRIX_PORTS.instructions(isa),
        )
        packed = (2 * dim, 2 * dim, SCALE_BLOCK)
        return Compute((
            array.bind("projection", (dim,) * 3, math=nums.FP8_PRODUCT, retained=("rhs",)),
            array.bind("matmul_fp4", packed, math=nums.FP4_PRODUCT),
            array.bind("matmul_fp6_lut", packed, math=nums.LUT_PRODUCT,
                       state={"load_activation_codebooks": isa["MX_LOAD_LUT"]},
                       settings=CODEBOOKS.instructions(isa)),
        ))

    def execution(self) -> Execution:
        return Execution(fenced_queues(
            ingress="rocc_ready_valid",
            store_state=(
                "A store reads the output format and CONFIG_SCALE_MEM state last issued before it: the RTL "
                "applies a CONFIG execute or CONFIG_SCALE_MEM from the host after the older stores that read it "
                "and before the younger ones. The codebook flag is outside this order: a host MX_LOAD_LUT or "
                "MX_LUT_DISABLE changes it when it is dispatched."
            ),
            host_visibility="Fence before host observation. Bind the selected MX hardware and platform completion event.",
        ))

    def interface(self) -> Interface:
        """Issue paths and visibility of resident codes, scales and readout."""
        bus = BlockPort(self.isa, PRODUCT)
        configure(bus)
        host_transfers(bus)
        direct = requires(skip_stages=SKIP.mask("A", "B", "D"), spad_only=1, transpose_a=0,
                          transpose_b=0, activation=0, full_c=0, resadd=0)
        launches = bus.sequencers(
            MatrixLoop, ConvolutionLoop,
            settings=("LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS_CONFIG_BOUNDS"),
            LOOP_WS=action("product", "accumulate", destination="c_spad_row", advance="inc_acc_address",
                           tiled="reuse_tiled", when=direct),
        )
        bus.vector(scalar_vpu_binding(self.isa))
        return BlockStream(
            bus=bus, host=config.HOST, image=config.IMAGE, launches=launches,
            local=LocalAddress(row="_row", select="_is_accumulator", garbage="_garbage"),
            memories={"scratchpad": self.cfg.scratchpad.rtl, "accumulator": self.cfg.accumulator.rtl},
            conversion=BlockConversion(
                instruction=self.isa["SPAD_REQUANT"], elements=SCALE_BLOCK, group=sw.scale_block,
                width=sw.mesh_dim, input_bytes=size.bf16, tiled="tiled", resident="resident",
            ),
            product=ResidentProduct(
                format=FP8_SINGLE, encoding="E4M3", scale_encoding="E8M0", dma_alignment=32,
                outputs={layouts.MX_FP8: "tiled E4M3", FULL_PRECISION: "BF16"},
                accumulator_group=2, accumulator_bits=64, left_base="A_spad", right_end="B_spad_end",
                unused_addresses=("A_lut", "B_lut", "A_scale", "B_scale"),
            ),
            profile="mx.e4m3_spad.v1", limits=config.MODEL_LIMITS, sources=config.EFFECT_SOURCES,
            buffer=LOCAL, backing="scratchpad", rows="config.SCRATCHPAD_ROWS", row_bytes=ROW_BYTES,
        )

    def configuration_inputs(self) -> Record:
        return {"native_projection": config.loop_resources(self.cfg, SELECTED.elements_per_byte)}

    def profile(self, profile: Record) -> Option:
        selected = config.select_vpu(self.cfg, profile)
        vpu = scalar_vpu_binding(self.isa)
        return Option("mx_vpu_profile", selected, (
            vpu.mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim),
        ))


# Shared geometry and state sampled by both hardware sequencers.
v = Symbols()
sw, size = v.sw, v.bytes
dim = sw.mesh_dim
D = v.DIM
OFFSET_LIMIT = Formula.constant(1) << 32
ADDRESS_LIMIT = Formula.constant(1) << 40
load, store = v.CONFIG_CMD.load, v.CONFIG_CMD.store
scales = v.CONFIG_SCALE_MEM

TABLES = PackedTable(entries=FP6_LUT.codebook_entries, beat_bytes=8, count_bits=7, null_disables=True)
GEOMETRY = Equations(DIM=dim, dma_bytes=Formula.constant(DMA_MAX_BYTES), addr_bits=Formula.constant(40),
                     acc_bytes=v.config.ACCUMULATOR_ROW_BYTES // D)
BLOCKS = Equations(block_len=maximum(v.dma_bytes // (D * size.operand), 1),
                   block_len_acc=maximum(v.dma_bytes // (D * v.acc_bytes), 1))


def _readout(*, split: bool) -> Equations:
    """Sample the retained mode. A stride-only configuration leaves it intact."""
    cfg = OUTPUT_MODE.fields

    def quad(fmt: Formula, alt: Formula) -> Formula:
        direct = all_of(fmt == layouts.MX_FP6, negate(v.uselut))
        return all_of(any_of(fmt != layouts.MX_FP8, alt), negate(direct))

    formats = Equations(
        fmt_a=cfg.a_format, fmt_w=cfg.b_format, alt=cfg.alt_format, uselut=cfg.lut,
        alt_w=(cfg.alt_format + cfg.weight_alt_xor) % 2, out_format=cfg.out_format,
        act_quad=quad(v.fmt_a, v.alt), weight_quad=quad(v.fmt_w, v.alt_w),
        bf16=v.out_format == FULL_PRECISION, beat=(1 + v.bf16) * dim * size.bf16,
    )
    if split:
        formats["apart"] = any_of(v.bf16, all_of(v.out_format == layouts.MX_FP8, negate(v.alt)),
                                  all_of(v.out_format == layouts.MX_FP6, negate(v.uselut)))
    return Equations(formats, S=store.byte_stride)


# The scale walker uses the larger of the grouped and packed plane extents.
groups = v.scale_tiles_j * (1 + v.weight_quad) * dim // sw.scale_block
SCALE_WALK = Equations(
    walk_rows=(1 - v.act_quad) * ceil_div(v.scale_tiles_i, 2) + v.act_quad * v.scale_tiles_i,
    walk_bytes=maximum(groups * v.walk_rows * 2 * dim, v.scale_tiles_j // 2 * v.scale_tiles_i * dim),
)
CONFIGURED = Equations(Equations(scale_base=scales.dram, scale_tiles_i=scales.i, scale_tiles_j=scales.j), SCALE_WALK)
STORE_MODE = Equations(_readout(split=True), CONFIGURED, paired=negate(v.act_quad), P=(1 + v.paired) * v.S)


def _store_port(split: Formula, second: Formula, *, when: Formula | None = None) -> PairedRows:
    return PairedRows(split=split, width=Bytes(v.beat), pitch=Bytes(v.P), offset=Bytes(v.P // 2),
                      when=when, second_when=second)


def _scale_words(when: Formula) -> Record:
    beat = config.SCALE_DMA_BYTES
    return walk("requantizer scales", v.scale_base, width=Bytes(ceil_div(v.walk_bytes, beat) * beat), when=when)


def _scale_region(name: str, address: Formula, width: Formula, pitch: Formula, enabled: Formula) -> Record:
    stride = bits(pitch, 0, 24)
    rows = Axis(v.scale_rows, Bytes(stride + (stride == 0) * width))
    return walk(name, bits(address, 0, 40), rows, width=Bytes(width), when=enabled)


def _lut_width(fmt: Formula) -> Formula:
    encoded = all_of(fmt == layouts.MX_FP6, v.uselut)
    return FP6_LUT.operand.bits * encoded + FP8_SINGLE.operand.bits * (1 - encoded)


class MatrixLoop(Sequence):
    """A product may reuse resident codes, scales or accumulators across launches."""

    command = "LOOP_WS"
    setup = Setup(MATRIX_PORTS, CODEBOOKS, local="LOOP_WS_CONFIG_SPAD_AB")
    source = "LoopMatmul.scala (gemmini 6ef699ba)"
    constants = Equations(GEOMETRY, T=maximum(sw.scale_block // D, 1))
    when = all_of(v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix), negate(v.layernorm))

    # Both the number of loads and their host ranges follow these projections.
    # The weight port fetches complete row groups, even at a padded edge.
    GRID = TileGrid(MATMUL.bind(v.I, v.J, v.K), (v.pad_I, v.pad_J, v.pad_K), D, OFFSET_LIMIT)
    PANELS = PanelLoads(GRID, {
        "LOAD_CMD": ("lhs", Panel("A", v.A, v.A_stride, load.stream0.byte_stride, v.skip_A,
                                   size.operand, transpose=v.transpose_a), v.block_len),
        "LOAD2_CMD": ("rhs", Panel("B", v.B, v.B_stride, load.stream1.byte_stride, v.skip_B,
                                    size.operand, transpose=v.transpose_b, trim=False), v.block_len),
        "LOAD3_CMD": ("out", Panel("D", v.D, v.D_stride, load.stream2.byte_stride, v.skip_D,
                                    v.low_d * size.operand + (1 - v.low_d) * v.acc_bytes,
                                    requires=v.low_d == load.stream2.shrunk),
                      v.low_d * v.block_len + (1 - v.low_d) * v.block_len_acc),
    })
    BURSTS = PANELS.bursts
    counts = Equations(
        MX_LOAD_SCALES=v.A_scales_loaded + v.scale_managed,
        MX_LOAD_LUT=(v.A_lut != 0) + (v.B_lut != 0),
        **BURSTS.counts,
        CONFIG_SCALE_MEM=v.executes * v.scale_managed,
        **PRODUCT.stationary(GRID.domain, "rhs", enabled=v.executes),
        STORE_CMD=v.stores_C * v.iter_I * v.iter_J,
        STORE_SPAD_CMD=v.stores_spad * v.iter_J * (v.iter_I + v.tsplit * (v.iter_I - 1 + (v.st_pad_I < D))),
    )
    overwrites = invalidates(
        (v.CONFIG_SCALE_MEM, all_of(v.executes, v.scale_managed)),
        (v.CONFIG_CMD.norm, all_of(v.stores_C, v.layernorm)),
    )

    def inputs(self) -> LoopInputs:
        r = self.registers
        bounds, ab, dc, spad = r.bounds, r.operands, r.result, r.local
        ab_pitch, dc_pitch = r.operand_strides, r.result_stride
        scale, scale_pitch, lut = r.bind_scales, r.bind_scale_strides, r.bind_weight_codebooks
        return LoopInputs(
            shape=dict(I=bounds.i, J=bounds.j, K=bounds.k,
                       pad_I=bounds.pad_i % D, pad_J=bounds.pad_j % D, pad_K=bounds.pad_k % D),
            addresses=dict(A_spad=spad.a, B_spad_end=spad.b, A=ab.a, B=ab.b, C=dc.c, D=dc.d,
                           A_scale=scale.a, B_scale=scale.b, A_lut=lut.a, B_lut=lut.b),
            strides=dict(A_stride=ab_pitch.a_stride, B_stride=ab_pitch.b_stride,
                         C_stride=dc_pitch.c_stride, D_stride=dc_pitch.d_stride,
                         A_scale_stride=scale_pitch.a_stride, B_scale_stride=scale_pitch.b_stride),
        )

    def equations(self) -> Equations:
        return Equations(
            Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A), SKIP.decode(prefix="skip_"),
            _readout(split=True), self.paired_tiles(), BLOCKS, self.BURSTS.equations,
            self.stage_enables(), self.scale_layout(), SCALE_WALK,
        )

    def paired_tiles(self) -> Equations:
        """A pair shares an iteration. Row padding counts lanes, column padding counts packed bytes."""
        rows, cols = PairAxis(v.I, v.ipair, D), PairAxis(v.J, v.pair, D)
        pairing = Equations(
            narrow_act=any_of(v.act_quad, v.A_lut != 0), narrow_type=any_of(v.weight_quad, v.B_lut != 0),
            shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
            ipair=negate(v.narrow_act), pair=negate(v.narrow_type),
            iter_I=rows.iterations, iter_J=cols.iterations,
            st_pad_I=rows.padding(self.registers.bounds.pad_i), pair_pad=cols.unused // 2,
            rows_full=rows.width, rows_last=v.rows_full - v.st_pad_I,
            last_col_full=v.pad_J + v.pair_pad == 0, quad_nd=v.pair * v.J + (1 - v.pair) * 2 * v.J,
        )
        # Full, BF16 and block-scaled outputs advance in different units.
        narrow_row = v.bf16 * 4 * D * v.C_stride + (1 - v.bf16) * v.quad_nd * D
        narrow_col = v.bf16 * 4 * D + (1 - v.bf16) * D // 8
        return Equations(
            pairing,
            C_row_tile=v.full_c * 2 * D * v.C_stride + (1 - v.full_c) * narrow_row,
            C_col_tile=v.full_c * D * D // 2 + (1 - v.full_c) * narrow_col,
            tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
            tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
            P=(1 + v.tag_paired) * v.S, layernorm=any_of(v.activation == 2, v.activation == 4),
        )

    def stage_enables(self) -> Equations:
        """A null activation address leaves the resident scale policy unknown."""
        return Equations(
            self.PANELS.enables, executes=negate(v.skip_ex),
            scale_managed=v.A_scale != 0, A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
            stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
            stores_spad=all_of(negate(v.skip_store), v.spad_only),
            byte_codes=any_of(all_of(v.out_format == layouts.MX_FP6, negate(v.uselut)),
                              all_of(v.out_format == layouts.MX_FP8, negate(v.alt), UNKNOWN)),
            tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
        )

    def scale_layout(self) -> Equations:
        """Only an executing, managed product replaces the configured scale geometry."""
        managed = all_of(v.scale_managed, v.executes)
        books = maximum(v.J * D << v.narrow_type >> v.G, 1)
        repetitions = v.lut_per_k_block * (v.K // v.T) + (1 - v.lut_per_k_block)
        return Equations(
            G=bits(scales.lut_log2_rows, 0, 5), lut_bits_a=_lut_width(v.fmt_a), lut_bits_b=_lut_width(v.fmt_w),
            act_books=v.I * D << v.narrow_act >> v.G, weight_books=books * repetitions,
            scale_rows=maximum(bits(v.K // v.T, 0, 8), 1),
            A_scale_row=(v.I << v.narrow_act) * D // 8 * 8, B_scale_row=(v.J << v.narrow_type) * D // 8 * 8,
            scale_base=(1 - managed) * scales.dram,
            scale_tiles_i=managed * bits(v.I, 0, 9) + (1 - managed) * scales.i,
            scale_tiles_j=managed * bits(v.J, 0, 9) + (1 - managed) * scales.j,
        )

    def reads(self) -> Record:
        return footprint(
            *self.BURSTS.regions(),
            _scale_region("A scales", v.A_scale, v.A_scale_row, v.A_scale_stride, v.A_scales_loaded),
            _scale_region("B scales", v.B_scale, v.B_scale_row, v.B_scale_stride, v.scale_managed),
            TABLES.read("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
            TABLES.read("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
            requires=all_of(v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix),
                            *self.PANELS.bounds(1 << v.addr_bits)))

    def output_tiles(self) -> tuple[Record, ...]:
        tiles = TileWrite(
            Axis(v.iter_I, Bytes(v.C_row_tile)),
            BeatAxis(v.iter_J, Bytes(v.C_col_tile), complete=v.iter_J - 1 + v.last_col_full),
        )
        port = _store_port(v.tag_paired, all_of(v.stores_C, v.tag_split, v.apart), when=v.stores_C)
        return tiles.emit(
            port, "C", v.C, rows=v.rows_full, tail="C last row tile", tail_rows=v.rows_last, offset_limit=OFFSET_LIMIT,
            requires=(v.st_pad_I < v.rows_full, v.pad_J + v.pair_pad < D, v.C < 1 << v.addr_bits,
                      v.C_stride < 1 << v.addr_bits, store.pool_size == 0),
        )

    def writes(self) -> Record:
        return footprint(
            *self.output_tiles(),
            _scale_words(all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))),
            requires=all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm)),
        )


class ConvolutionLoop(Sequence):
    """Traverse the output in pixel blocks. A partial block omits the second beat."""

    command = "LOOP_CONV_WS"
    setup = Setup(
        image="LOOP_CONV_WS_CONFIG_1", kernel="LOOP_CONV_WS_CONFIG_2", padding="LOOP_CONV_WS_CONFIG_3",
        strides="LOOP_CONV_WS_CONFIG_4", arrays="LOOP_CONV_WS_CONFIG_5", io="LOOP_CONV_WS_CONFIG_6",
    )
    source = "LoopConv.scala (gemmini 6ef699ba)"
    constants = GEOMETRY
    when = all_of(v.batches > 0, v.orows > 0, v.ocols > 0, v.pochs > 0, v.krows > 0, v.kcols > 0, v.kchs > 0)

    pixels = Raster(SpatialTile(v.batches, v.orows, v.ocols, v.pochs),
                    (v.out_rows, v.out_cols), Bytes(v.out_stride), pixels=D, channels=D)
    filters = FilterSweep(FilterTile(v.krows, v.kcols, v.kchs, v.pochs),
                          (v.kernel_dim, v.in_channels, v.weight_stride), Bytes(size.operand), lanes=D)
    counts = Equations(
        LOAD2_CMD=(v.weights != 0) * v.weight_loads,
        LOAD3_CMD=pixels.visits(v.bias != 0, channels=v.bias_och_step),
        **PRODUCT.counted(v.matmuls, v.new_weights),
        STORE_CMD=pixels.visits(v.output != 0, channels=D),
        CONFIG_CMD=(v.bias != 0) + (v.input != 0) + (v.weights != 0),
    )
    overwrites = invalidates((load, any_of(v.bias != 0, v.input != 0, v.weights != 0)))

    def inputs(self) -> LoopInputs:
        r = self.registers
        shape, kernel, padding = r.image, r.kernel, r.padding
        strides, arrays, io = r.strides, r.arrays, r.io
        return LoopInputs(
            shape=dict(batch_size=shape.batch, in_rows=shape.input_rows, in_cols=padding.input_cols,
                       in_channels=shape.input_channels, out_rows=shape.output_rows, out_cols=shape.output_columns,
                       out_channels=shape.output_channels, kernel_dim=kernel.kernel_size, stride=shape.stride,
                       padding=shape.padding, batches=kernel.batches, orows=strides.output_rows,
                       ocols=strides.output_cols, pochs=kernel.channels, krows=padding.kernel_rows,
                       kcols=padding.kernel_cols, kchs=padding.kernel_channels),
            addresses=dict(input=io.input, weights=arrays.weights, bias=io.bias, output=arrays.output),
            strides=dict(in_stride=strides.input_stride, weight_stride=strides.weight_stride,
                         out_stride=strides.output_stride),
        )

    def equations(self) -> Equations:
        padding, strides = self.registers.padding, self.registers.strides
        rows = WindowAxis(v.orows, v.krows, v.upad, v.dpad)
        cols = WindowAxis(v.ocols, v.kcols, v.lpad, v.rpad)
        return Equations(
            Equations(lpad=padding.left_pad, dpad=padding.down_pad, upad=padding.up_pad, rpad=padding.right_pad,
                 kernel_dilation=strides.kernel_dilation),
            STORE_MODE,
            Equations(irows_unpadded=clipped_span(rows, v.stride, v.kernel_dilation),
                      icols_unpadded=clipped_span(cols, v.stride, v.kernel_dilation)),
            BLOCKS,
            Equations(
                pixels_per_row_eff=maximum(v.pixels_per_row, 1),
                bias_och_step=minimum(v.pochs, v.block_len_acc * D),
                weight_och_step=minimum(v.pochs, v.block_len * D),
                weight_loads=self.filters.groups(v.weight_och_step),
                new_weights=self.filters.groups(D, taps=v.pixels_per_row_eff),
                matmuls=self.pixels.visits(v.new_weights), last_pixels=self.pixels.tail,
            ),
        )

    def reads(self) -> Record:
        image = Window((v.batches, v.irows_unpadded, v.icols_unpadded, v.kchs),
                       (v.in_rows, v.in_cols, v.in_stride), Bytes(size.operand))
        dense = self.filters.dense("weights", v.weights)
        depthwise = self.filters.depthwise("weights depthwise", v.weights, outputs=v.block_len * D)
        return footprint(
            image.transfer("input", Address(v.input)).when(v.input != 0,
                requires=all_of(negate(v.downsample), v.irows_unpadded > 0, v.icols_unpadded > 0,
                                v.kchs > 0, image.last.value < OFFSET_LIMIT)),
            dense.when(all_of(v.weights != 0, negate(v.depthwise))),
            depthwise.when(all_of(v.weights != 0, v.depthwise)),
            walk("bias", v.bias, width=Bytes(v.pochs * v.acc_bytes), when=all_of(v.bias != 0, negate(v.no_bias))),
            requires=all_of(v.batches > 0, v.pochs > 0, v.input < 1 << v.addr_bits,
                            v.weights < 1 << v.addr_bits, v.bias < 1 << v.addr_bits))

    def writes(self) -> Record:
        return footprint(
            *self.pixels.paired("output", v.output, _store_port(v.paired, v.apart),
                           tail="output last pixel block", remainder=v.last_pixels),
            _scale_words(negate(v.bf16)),
            when=v.output != 0,
            requires=all_of(v.batches > 0, v.pochs > 0, v.orows > 0, v.ocols > 0,
                            v.output < 1 << v.addr_bits, store.pool_size == 0, self.pixels.last.value < OFFSET_LIMIT),
        )


# Commands issued directly by the host
def _load_mode() -> tuple[Formula, ...]:
    return (negate(v.destination_is_accumulator), negate(v.destination_accumulate),
            negate(v.destination_garbage), load.stream0.pixel_repeats == 1)


def configure(bus: BlockPort) -> None:
    execute = requires(
        "execute", ws=1, a_stride=1, c_stride=1, strides_only=0, lut=0, alt_format=0,
        weight_alt_xor=0, a_format=0, b_format=0, transpose_a=0, transpose_b=0, activation=0,
    )
    bus.setting(bus.isa["CONFIG"], retained=(OUTPUT_MODE,),
                execute=action("configure", when=execute, output="execute.out_format"))
    isa = bus.isa
    bus.select(isa["CONFIG_SCALE_MEM"], "i", "j", "k", "resident",
               left="act_half", right="weight_half", when=requires(managed=0, act_in_place=0))
    bus.controls(reset=isa["FLUSH"], wait=isa["QUEUE_FREE"],
                 settings=(isa["MX_SCALE_FMT"], isa["MX_LUT_DISABLE"]),
                 other=(isa["CLKGATE_EN"], isa["COUNTER_OP"]))


def host_transfers(bus: BlockPort) -> None:
    isa = bus.isa
    bus.codes(isa["MVIN"], label="scratchpad tile", memory="scratchpad", buffer=LOCAL,
              port=load.stream0, width=dim, element=Bytes(size.operand), when=_load_mode(),
              copy=(load.stream0.shrunk, load.stream0.scale), address_limit=ADDRESS_LIMIT)
    bus.planes(isa["MX_LOAD_SCALES"], label="E8M0 scale DMA", address_limit=ADDRESS_LIMIT)
    bus.read(isa["MX_LOAD_LUT"], footprint(
        TABLES.read("codebooks", v.dram, v.books, v.entry_bits),
        requires=all_of(v.books > 0, v.entry_bits == FP6_LUT.operand.bits, negate(v.gated), negate(v.half_mode)),
    ))
    out = bus.store(isa["MVOUT"], memory="scratchpad", setting="store", port=store)
    bus.readout(isa["MVOUT"], out, buffer=LOCAL,
        when=all_of(negate(v.source_is_accumulator), negate(v.source_garbage),
                    store.pool_stride == 0, store.pool_size == 0),
        writes=footprint(
            Transfer("scratchpad rows", Address(out.address), Bytes(v.c),
                Rows(v.n), Bytes(v.S)).when(negate(v.from_acc), requires=v.c <= 64),
            *_store_port(v.paired, all_of(v.from_acc, v.c == sw.mesh_dim, v.apart), when=v.from_acc).pair(
                "accumulator rows", Address(out.address), v.n, requires=all_of(v.c >= 1, v.c <= sw.mesh_dim)),
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            requires=store.pool_size == 0,
            values=Equations(
                from_acc=v.source_is_accumulator,
                n=out.rows, c=out.columns,
                **STORE_MODE,
            ),
        ),
    )
    bus.move(isa["STORE_SPAD"], writes=footprint(
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            values=Equations(from_acc=v.source_is_accumulator, **_readout(split=False), **CONFIGURED),
        ),
    )
