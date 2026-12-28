"""MX array, scale memory and BF16 vector operations.

target() describes physical resources and available operations.
traffic() connects issue and transfer effects to the selected instruction catalog.
matrix() and convolution() describe work performed inside each hardware loop.
"""

from merlin.contracts.formulas import (
    UNKNOWN, Formula, Symbols, all_of, any_of, bits, ceil_div, maximum, minimum, negate,
)
from merlin.contracts.isa.row_port import ScalarPort
from merlin.contracts.isa.traffic import Traffic
from merlin.contracts.isa.effects import (
    action, footprint, requires,
)
from merlin.contracts.isa.equations import (
    Address, Axis, BeatAxis, Bytes, LoopInputs, PairedRows, Rows, Transfer, Window, walk,
)
from merlin.contracts.isa.projections import BlockOutputs, RowDMA, cases
from merlin.contracts.isa.traversal import Launch, Launches, ProductStages, TileGrid
from merlin.contracts.iteration import MATMUL
from merlin.contracts.programming import (
    PRODUCT_INDEXING, MatrixCapability, MatrixOperands, Memory, Mover, Software, SoftwareTarget, Step,
    TransferLimit, fenced_queues,
)
from merlin.contracts.views import Record

from . import config
from . import isa_encoding as layouts
from .config import DMA_ALIGNED_TO, DMA_MAX_BYTES, SCALE_BLOCK, MxGemminiConfig
from .isa import MxGemminiISA
from .isa_encoding import FULL_PRECISION, SKIP
from .nums import BF16, FP6_LUT, FP8_SINGLE, FP32, SCALAR_VPU_ARITHMETIC, SELECTED


LOCAL = "vpu_scratchpad"
ROW_BYTES = "config.VECTOR_LANES * bytes.bf16"


def scalar_vpu_binding(instructions: list[Record]) -> ScalarPort:
    return ScalarPort.derive(
        instructions, "VPU_EXEC", selector="op", disabled="broadcast", memory="scratchpad",
        storage=LOCAL, row_bytes=ROW_BYTES, format="bf16", arithmetic=SCALAR_VPU_ARITHMETIC, live_buffers=2,
    )


BF16_RESULT = dict(readout=dict(dtype=BF16.name, bits=BF16.bits),
                   application=dict(dtype=FP32.name, bits=FP32.bits))


PROGRAMMING = fenced_queues(
    ingress="rocc_ready_valid",
    store_state=(
        "A store reads the output format and CONFIG_SCALE_MEM state last issued before it: the RTL "
        "applies a CONFIG execute or CONFIG_SCALE_MEM from the host after the older stores that read it "
        "and before the younger ones. The codebook flag is outside this order: a host MX_LOAD_LUT or "
        "MX_LUT_DISABLE changes it when it is dispatched."
    ),
    host_visibility="Fence before host observation. Bind the selected MX hardware and platform completion event.",
)


class MxGemminiSoftware(Software[MxGemminiConfig, MxGemminiISA]):
    def target(self) -> SoftwareTarget:
        cfg, isa = self.cfg, self.isa
        scratchpad = Memory.view("scratchpad", cfg.scratchpad, format="packed_byte", bits=8)
        accumulator = Memory.view("accumulator", cfg.accumulator, format="bf16", bits=BF16.bits)
        limit = TransferLimit(DMA_MAX_BYTES, DMA_ALIGNED_TO, DMA_ALIGNED_TO)
        return SoftwareTarget(
            "mx_gemmini", isa, memories=(scratchpad, accumulator),
            dot=self.matrix_units(MatrixOperands(scratchpad, None, accumulator)),
            # ReservationStation.scala holds a load only until the loads before it have issued, not finished, so two
            # loads into the same rows may land in either order. A fence, or a command that uses the rows, orders them.
            # It compares local rows only, so a load and a store of the same host bytes need a fence in between.
            movers=(Mover("dma", limit, limit, unordered=("load", "store")),), programming=PROGRAMMING,
            unresolved=("The source host profile specifies accumulator row capacity but not its bank partition.",
             "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
             "Native projection uses separate scale and codebook windows per loop half. See "
             "config.py for limits. The physical scale banks do not define the logical window mapping "
             "or arbitration. The minimum tile-storage check covers the matrix data tiles.",
             "The native projection uses hardware-loop instructions. These are description data, not a "
             "new Merlin backend.",
             "Bind the selected MX hardware implementation and memory visibility before claiming device "
             "execution.",
             "The DMA row bound omits the accumulator-type row LoadController.scala also admits; state "
             "the accumulator type's width to widen it."),
            storage={"scale_memory": config.SCALE_MEMORY},
        )

    def traffic(self) -> Record:
        """Project the selected ISA into command, transfer and local storage views."""
        cfg, isa = self.cfg, self.isa
        instructions = isa.build()
        port = Traffic(instructions, COMMAND_ALIASES)
        configure(port)
        transfers(port, instructions)
        launches = Launches.bind(isa.controllers, PRODUCT, LOOP_WS=matrix(), LOOP_CONV_WS=convolution())
        port.group("compute", PRODUCT.first, PRODUCT.reuse)
        direct = requires(skip_stages=SKIP.mask("A", "B", "D"), spad_only=1, transpose_a=0,
                          transpose_b=0, activation=0, full_c=0, resadd=0)
        port.launch(
            launches, settings=("LOOP_WS_CONFIG_SPAD_AB", "LOOP_WS_CONFIG_BOUNDS"), operand_only=("LOOP_WS",),
            LOOP_WS=action("product", "accumulate", destination="c_spad_row", advance="inc_acc_address",
                           tiled="reuse_tiled", when=direct),
        )
        vector = scalar_vpu_binding(instructions)
        port.add("compute", "VPU_EXEC", local=vector.effect, operation=vector.operation)
        quant = BlockOutputs.from_command(instructions, "SPAD_REQUANT", elements=SCALE_BLOCK)
        port.add("compute", "SPAD_REQUANT",
                 local=quant.local(LOCAL, group=sw.scale_block, width=sw.mesh_dim, input_bytes=size.bf16),
                 writes=quant.aligned_scales(sw.scale_block, beat=config.SCALE_DMA_BYTES),
                 operation=action("requantize", "tiled", "m", "n", "resident"))
        port.group("sync", "QUEUE_FREE")
        port.add("control", "FLUSH_CMD", operation=action("reset"))
        port.group("control", "CLKGATE_EN", "COUNTER_OP")

        if isa.encoding is None:
            raise ValueError("missing instruction encoding")
        return config.HOST.traffic(
            isa.encoding.rocc, row="_row", select="_is_accumulator", garbage="_garbage",
            memories={"scratchpad": cfg.scratchpad.rtl, "accumulator": cfg.accumulator.rtl},
            block_object=config.IMAGE.bind(quant),
            dataflow=dict(protocol=_block_storage(port.operations), profile="mx.e4m3_spad.v1",
                          model_limits=config.MODEL_LIMITS),
            effect_sources=config.EFFECT_SOURCES,
            effect_memories={LOCAL: dict(rtl=cfg.scratchpad.rtl, rows="config.SCRATCHPAD_ROWS", row_bytes=ROW_BYTES)},
            config_banks={"CONFIG_CMD.load": "stream", "CONFIG_CMD.execute": "strides_only"},
            **port.views(launches),
        )

    def matrix_units(self, operands: MatrixOperands) -> tuple[MatrixCapability, ...]:
        cfg = self.cfg

        def unit(name: str, tile: tuple[int, int, int], equation: str, retained: tuple[str, ...] = (),
                 codebooks: bool = False) -> MatrixCapability:
            return MatrixCapability(name, tile, operands, equation, BF16_RESULT, retained=retained,
                                    loop=self.projection_inputs(codebooks=codebooks), indexing=PRODUCT_INDEXING)

        single, packed = (cfg.dim,) * 3, (2 * cfg.dim, 2 * cfg.dim, SCALE_BLOCK)
        return (
            unit("projection", single, "mx_fp8", retained=("rhs",)),
            unit("matmul_fp4", packed, "mx_fp4"),
            unit("matmul_fp6_lut", packed, "mx_fp6_lut", codebooks=True),
        )

    def projection_inputs(self, *, codebooks: bool) -> tuple[tuple[str, Step], ...]:
        """The controller samples these settings on launch. The agent schedules their writers."""
        state = {"configure": "CONFIG"}
        tables = {}
        if codebooks:
            state["load_activation_codebooks"] = "MX_LOAD_LUT"
            tables["bind_weight_codebooks"] = "LOOP_WS_CONFIG_LUTS"
        return self.isa.launch_inputs(
            "LOOP_WS", state=state, **tables,
            bind_scales="LOOP_WS_CONFIG_SCALES", bind_scale_strides="LOOP_WS_CONFIG_SCALE_STRIDES",
            bounds="LOOP_WS_CONFIG_BOUNDS", operands="LOOP_WS_CONFIG_ADDRS_AB", result="LOOP_WS_CONFIG_ADDRS_DC",
            operand_strides="LOOP_WS_CONFIG_STRIDES_AB", result_stride="LOOP_WS_CONFIG_STRIDES_DC",
        )

    def configuration_inputs(self) -> Record:
        return {"native_projection": config.loop_resources(self.cfg, SELECTED.elements_per_byte)}

    def apply_profile(self, record: Record, profile: Record) -> None:
        selected = config.select_vpu(record, self.cfg, profile)
        arithmetic = SCALAR_VPU_ARITHMETIC
        if arithmetic.format != BF16:
            raise ValueError("MX scalar VPU arithmetic requires BF16")
        scalar_vpu_binding(record["isa"]["instructions"]).binding.bind(
            record, mapping="vpu_scalar", semantics="scalar_bf16", arithmetic=arithmetic, format_name="bf16",
            memory="scratchpad", columns=self.cfg.scratchpad.lanes(BF16.bits), tile_rows=self.cfg.dim,
        )
        selected.bind(record, "mx_vpu_profile")


v = Symbols()  # Names resolved against the active command, ISA settings and earlier equations.
sw, size = v.sw, v.bytes
dim = sw.mesh_dim
D = v.DIM
OFFSET_LIMIT = Formula.constant(1) << 32
ADDRESS_LIMIT = Formula.constant(1) << 40
load, store = v.CONFIG_CMD.load, v.CONFIG_CMD.store
scales = v.CONFIG_SCALE_MEM


def _geometry() -> Record:
    return dict(
        DIM=dim, dma_bytes=Formula.constant(DMA_MAX_BYTES), addr_bits=Formula.constant(40),
        acc_bytes=v.config.ACCUMULATOR_ROW_BYTES // D,
    )


def _blocks() -> Record:
    def capacity(width: Formula) -> Formula:
        return maximum(v.dma_bytes // (v.DIM * width), 1)

    return dict(block_len=capacity(size.operand), block_len_acc=capacity(v.acc_bytes))


def _readout(*, split: bool) -> Record:
    """A stride-only update retains the previous execution mode."""
    cfg = v.CONFIG_CMD.execute.strides_only0

    def quad(fmt: Formula, alt: Formula) -> Formula:
        direct = all_of(fmt == layouts.MX_FP6, negate(v.uselut))
        return all_of(any_of(fmt != layouts.MX_FP8, alt), negate(direct))

    mode = dict(
        fmt_a=cfg.a_format,
        fmt_w=cfg.b_format,
        alt=cfg.alt_format,
        uselut=cfg.lut,
        alt_w=(cfg.alt_format + cfg.weight_alt_xor) % 2,
        out_format=cfg.out_format,
        act_quad=quad(v.fmt_a, v.alt),
        weight_quad=quad(v.fmt_w, v.alt_w),
        bf16=v.out_format == FULL_PRECISION,
        beat=(1 + v.bf16) * dim * size.bf16,
    )
    if split:
        mode["apart"] = any_of(
            v.bf16,
            all_of(v.out_format == layouts.MX_FP8, negate(v.alt)),
            all_of(v.out_format == layouts.MX_FP6, negate(v.uselut)),
        )
    return dict(mode, S=store.byte_stride)


def _scale_walk() -> Record:
    rows, cols = v.scale_tiles_i, v.scale_tiles_j
    groups = cols * (1 + v.weight_quad) * dim // sw.scale_block
    return dict(
        walk_rows=(1 - v.act_quad) * ceil_div(rows, 2) + v.act_quad * rows,
        walk_bytes=maximum(groups * v.walk_rows * 2 * dim, cols // 2 * rows * dim),
    )


def _configured_scales() -> Record:
    return dict(scale_base=scales.dram, scale_tiles_i=scales.i, scale_tiles_j=scales.j, **_scale_walk())


def _store_mode() -> Record:
    return dict(**_readout(split=True), **_configured_scales(), paired=negate(v.act_quad), P=(1 + v.paired) * v.S)


def _store_port(split: Formula, second: Formula, *, when: Formula | None = None) -> PairedRows:
    return PairedRows(split=split, width=Bytes(v.beat), pitch=Bytes(v.P), offset=Bytes(v.P // 2),
                      when=when, second_when=second)


def _scale_words(when: Formula) -> Record:
    beat = config.SCALE_DMA_BYTES
    width = (v.walk_bytes + (beat - 1)) // beat * beat
    return walk("requantizer scales", v.scale_base, width=Bytes(width), when=when)


def _book_region(name: str, address: Formula, count: Formula, width: int | Formula) -> Record:
    """One DMA request, rounded up to complete 64-bit beats."""
    beats = (count * (FP6_LUT.codebook_entries // 8) * width + 7) // 8
    return walk(name, address, width=Bytes(beats * 8), when=address != 0, requires=beats < 128)


def _scale_region(name: str, address: Formula, width: Formula, pitch: Formula, enabled: Formula) -> Record:
    stride = bits(pitch, 0, 24)
    rows = Axis(v.scale_rows, Bytes(stride + (stride == 0) * width))
    return walk(name, bits(address, 0, 40), rows, width=Bytes(width), when=enabled)


# Matrix sequencer
def _lut_width(fmt: Formula) -> Formula:
    encoded = all_of(fmt == layouts.MX_FP6, v.uselut)
    return FP6_LUT.operand.bits * encoded + 8 * (1 - encoded)


PRODUCT = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")


# Both the number of loads and their host ranges follow these projections.
# The weight port fetches complete row groups, even at a padded edge.
_grid = TileGrid(MATMUL.bind(v.I, v.J, v.K), (v.pad_I, v.pad_J, v.pad_K), D, OFFSET_LIMIT)
_a = _grid.port("lhs", "A", Address(v.A), stride=v.A_stride, pitch=Bytes(load.stream0.byte_stride),
                element=Bytes(size.operand), when=v.loads_A, transpose=v.transpose_a)
_b = _grid.port("rhs", "B", Address(v.B), stride=v.B_stride, pitch=Bytes(load.stream1.byte_stride),
                element=Bytes(size.operand), when=v.loads_B, transpose=v.transpose_b, trim=False)
_seed = _grid.port("out", "D", Address(v.D), stride=v.D_stride, pitch=Bytes(load.stream2.byte_stride),
                   element=Bytes(v.low_d * size.operand + (1 - v.low_d) * v.acc_bytes),
                   when=v.loads_D, requires=v.low_d == load.stream2.shrunk)


def _paired_tiles() -> Record:
    """A pair shares one row or column iteration. Odd edges add padding."""
    return dict(
        narrow_act=any_of(v.act_quad, v.A_lut != 0),
        narrow_type=any_of(v.weight_quad, v.B_lut != 0),
        shared=all_of(negate(v.narrow_act), negate(v.narrow_type)),
        ipair=negate(v.narrow_act),
        pair=negate(v.narrow_type),
        iter_I=v.ipair * ((v.I + 1) // 2) + (1 - v.ipair) * v.I,
        iter_J=v.pair * ((v.J + 1) // 2) + (1 - v.pair) * v.J,
        st_pad_I=(v.LOOP_WS_CONFIG_BOUNDS.pad_i + v.ipair * (v.I % 2) * D) % (2 * D),
        pair_pad=v.pair * (v.J % 2) * D // 2,
        rows_full=(1 + v.ipair) * D,
        rows_last=v.rows_full - v.st_pad_I,
        last_col_full=v.pad_J + v.pair_pad == 0,
        quad_nd=v.pair * v.J + (1 - v.pair) * 2 * v.J,
        C_row_tile=(
            v.full_c * 2 * D * v.C_stride
            + (1 - v.full_c) * (v.bf16 * 4 * D * v.C_stride + (1 - v.bf16) * v.quad_nd * D)
        ),
        C_col_tile=v.full_c * D * D // 2 + (1 - v.full_c) * (v.bf16 * 4 * D + (1 - v.bf16) * D // 8),
        tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
        tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
        P=(1 + v.tag_paired) * v.S,
        layernorm=any_of(v.activation == 2, v.activation == 4),
    )


def _stage_enables() -> Record:
    """Skip flags, nonzero addresses and the destination select active stages."""
    return dict(
        loads_A=all_of(v.A != 0, negate(v.skip_A)),
        loads_B=all_of(v.B != 0, negate(v.skip_B)),
        loads_D=all_of(v.D != 0, negate(v.skip_D)),
        executes=negate(v.skip_ex),
        scale_managed=v.A_scale != 0,
        A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
        stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
        stores_spad=all_of(negate(v.skip_store), v.spad_only),
        byte_codes=any_of(
            all_of(v.out_format == layouts.MX_FP6, negate(v.uselut)), all_of(v.out_format == layouts.MX_FP8, negate(v.alt), UNKNOWN)
        ),
        tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
    )


def _matrix_scales() -> Record:
    """The scale controller takes the live loop shape only on a managed product."""
    managed = all_of(v.scale_managed, v.executes)
    return dict(
        G=bits(scales.lut_log2_rows, 0, 5),
        lut_bits_a=_lut_width(v.fmt_a),
        lut_bits_b=_lut_width(v.fmt_w),
        act_books=v.I * D << v.narrow_act >> v.G,
        weight_books=(
            maximum(v.J * D << v.narrow_type >> v.G, 1)
            * (v.lut_per_k_block * (v.K // v.T) + (1 - v.lut_per_k_block))
        ),
        scale_rows=maximum(bits(v.K // v.T, 0, 8), 1),
        A_scale_row=(v.I << v.narrow_act) * D // 8 * 8,
        B_scale_row=(v.J << v.narrow_type) * D // 8 * 8,
        scale_base=(1 - managed) * scales.dram,
        scale_tiles_i=managed * bits(v.I, 0, 9) + (1 - managed) * scales.i,
        scale_tiles_j=managed * bits(v.J, 0, 9) + (1 - managed) * scales.j,
    )


def matrix() -> Launch:
    """Read the active slot, then account for commands issued by the hardware."""
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    ab, dc = v.LOOP_WS_CONFIG_ADDRS_AB, v.LOOP_WS_CONFIG_ADDRS_DC
    ab_pitch, dc_pitch = v.LOOP_WS_CONFIG_STRIDES_AB, v.LOOP_WS_CONFIG_STRIDES_DC
    spad, scale = v.LOOP_WS_CONFIG_SPAD_AB, v.LOOP_WS_CONFIG_SCALES
    scale_pitch, lut = v.LOOP_WS_CONFIG_SCALE_STRIDES, v.LOOP_WS_CONFIG_LUTS
    ports = LoopInputs(
        shape=dict(I=bounds.i, J=bounds.j, K=bounds.k,
                   pad_I=bounds.pad_i % D, pad_J=bounds.pad_j % D, pad_K=bounds.pad_k % D),
        addresses=dict(A_spad=spad.a, B_spad_end=spad.b, A=ab.a, B=ab.b, C=dc.c, D=dc.d,
                       A_scale=scale.a, B_scale=scale.b, A_lut=lut.a, B_lut=lut.b),
        strides=dict(A_stride=ab_pitch.a_stride, B_stride=ab_pitch.b_stride,
                     C_stride=dc_pitch.c_stride, D_stride=dc_pitch.d_stride,
                     A_scale_stride=scale_pitch.a_stride, B_scale_stride=scale_pitch.b_stride),
    )
    return Launch(
        source="LoopMatmul.scala (gemmini 6ef699ba)", inputs=ports,
        constants=dict(_geometry(), T=maximum(sw.scale_block // D, 1)),
        equations=(
            dict(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A), SKIP.decode(prefix="skip_"),
            _readout(split=True), _paired_tiles(), _blocks(),
            dict(A_blocks=_a.burst(v.block_len), B_blocks=_b.burst(v.block_len),
                 D_blocks=_seed.burst(v.low_d * v.block_len + (1 - v.low_d) * v.block_len_acc)),
            _stage_enables(), _matrix_scales(), _scale_walk(),
        ),
        reads=matrix_reads(), writes=matrix_writes(),
        when=all_of(
            v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix), negate(v.layernorm)
        ),
        counts=dict(
            MX_LOAD_SCALES=v.A_scales_loaded + v.scale_managed,
            MX_LOAD_LUT=(v.A_lut != 0) + (v.B_lut != 0),
            LOAD_CMD=_a.requests(v.A_blocks),
            LOAD2_CMD=_b.requests(v.B_blocks),
            LOAD3_CMD=_seed.requests(v.D_blocks),
            CONFIG_SCALE_MEM=v.executes * v.scale_managed,
            **PRODUCT.stationary(_grid.domain, "rhs", enabled=v.executes),
            STORE_CMD=v.stores_C * v.iter_I * v.iter_J,
            STORE_SPAD_CMD=v.stores_spad * v.iter_J * (v.iter_I + v.tsplit * (v.iter_I - 1 + (v.st_pad_I < D))),
        ),
        overwrites={
            "CONFIG_SCALE_MEM": all_of(v.executes, v.scale_managed),
            "CONFIG_CMD.norm": all_of(v.stores_C, v.layernorm),
        },
    )


def matrix_reads() -> Record:
    return footprint(
        *_a.regions(v.A_blocks), *_b.regions(v.B_blocks), *_seed.regions(v.D_blocks),
        _scale_region("A scales", v.A_scale, v.A_scale_row, v.A_scale_stride, v.A_scales_loaded),
        _scale_region("B scales", v.B_scale, v.B_scale_row, v.B_scale_stride, v.scale_managed),
        _book_region("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
        _book_region("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
        requires=all_of(v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix),
                        any_of(v.skip_A, v.A < 1 << v.addr_bits), any_of(v.skip_B, v.B < 1 << v.addr_bits),
                        any_of(v.skip_D, v.D < 1 << v.addr_bits)))


def _matrix_outputs() -> tuple[Record, ...]:
    """An odd paired group issues one fewer second beat."""
    end = (v.iter_I - 1) * v.C_row_tile + (v.iter_J - 1) * v.C_col_tile
    fits = all_of(
        v.st_pad_I < v.rows_full,
        v.pad_J + v.pair_pad < v.DIM,
        v.C < 1 << v.addr_bits,
        v.C_stride < 1 << v.addr_bits,
        store.pool_size == 0,
        end < OFFSET_LIMIT,
    )
    port = _store_port(v.tag_paired, all_of(v.stores_C, v.tag_split, v.apart), when=v.stores_C)
    return port.blocks(
        "C", v.C, rows=v.rows_full, tail="C last row tile", tail_rows=v.rows_last,
        block=Axis(v.iter_I - 1, Bytes(v.C_row_tile)), requires=fits,
        outer=(BeatAxis(v.iter_J, Bytes(v.C_col_tile), complete=v.iter_J - 1 + v.last_col_full),),
    )


def matrix_writes() -> Record:
    return footprint(
        *_matrix_outputs(),
        _scale_words(all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))),
        requires=all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm)),
    )


# Convolution sequencer
def convolution() -> Launch:
    def extent(outputs: Formula, taps: Formula, before: Formula, after: Formula) -> Formula:
        return outputs * v.stride + taps + (v.kernel_dilation - 1) * (taps - 1) - 1 - before - after

    shape, kernel, padding = v.LOOP_CONV_WS_CONFIG_1, v.LOOP_CONV_WS_CONFIG_2, v.LOOP_CONV_WS_CONFIG_3
    strides, arrays, io = v.LOOP_CONV_WS_CONFIG_4, v.LOOP_CONV_WS_CONFIG_5, v.LOOP_CONV_WS_CONFIG_6
    ports = LoopInputs(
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
    return Launch(
        source="LoopConv.scala (gemmini 6ef699ba)", inputs=ports,
        constants=_geometry(),
        equations=(
            dict(lpad=padding.left_pad, dpad=padding.down_pad, upad=padding.up_pad, rpad=padding.right_pad,
                 kernel_dilation=strides.kernel_dilation),
            _store_mode(),
            dict(irows_unpadded=extent(v.orows, v.krows, v.upad, v.dpad),
                 icols_unpadded=extent(v.ocols, v.kcols, v.lpad, v.rpad)),
            _blocks(), _convolution_counts(),
        ),
        reads=convolution_reads(), writes=convolution_writes(),
        when=(
            all_of(v.batches > 0, v.orows > 0, v.ocols > 0, v.pochs > 0, v.krows > 0, v.kcols > 0, v.kchs > 0)
        ),
        counts=dict(
            LOAD2_CMD=(v.weights != 0) * v.weight_loads,
            LOAD3_CMD=(
                (v.bias != 0) * v.batches * v.orows * ceil_div(v.ocols, D) * ceil_div(v.pochs, v.bias_och_step)
            ),
            **PRODUCT.counted(v.matmuls, v.new_weights),
            STORE_CMD=((v.output != 0) * v.batches * v.orows * ceil_div(v.ocols, D) * ceil_div(v.pochs, D)),
            CONFIG_CMD=(v.bias != 0) + (v.input != 0) + (v.weights != 0),
        ),
        overwrites={"CONFIG_CMD.load": any_of(v.bias != 0, v.input != 0, v.weights != 0)},
    )


def _convolution_counts() -> Record:
    return dict(
        pixels_per_row_eff=maximum(v.pixels_per_row, 1),
        bias_och_step=minimum(v.pochs, v.block_len_acc * D),
        weight_och_step=minimum(v.pochs, v.block_len * D),
        weight_loads=(ceil_div(v.pochs, v.weight_och_step) * v.krows * v.kcols * ceil_div(v.kchs, D)),
        new_weights=(
            ceil_div(v.pochs, D) * v.krows * ceil_div(v.kcols, v.pixels_per_row_eff) * ceil_div(v.kchs, D)
        ),
        matmuls=v.new_weights * v.batches * v.orows * ceil_div(v.ocols, D),
        last_pixels=v.ocols % D,
    )


def convolution_reads() -> Record:
    image = Window((v.batches, v.irows_unpadded, v.icols_unpadded, v.kchs),
                   (v.in_rows, v.in_cols, v.in_stride), Bytes(size.operand))
    weights = Window((v.krows, v.kcols, v.kchs, v.pochs),
                     (v.kernel_dim, v.in_channels, v.weight_stride), Bytes(size.operand))
    return footprint(
        image.transfer("input", Address(v.input)).record(
            when=v.input != 0,
            requires=all_of(negate(v.downsample), v.irows_unpadded > 0, v.icols_unpadded > 0,
                            v.kchs > 0, image.last.value < OFFSET_LIMIT)),
        weights.transfer("weights", Address(v.weights)).record(
            when=all_of(v.weights != 0, negate(v.depthwise))),
        Transfer("weights depthwise", Address(v.weights), Bytes(minimum(v.pochs, v.block_len * D) * size.operand),
            Rows(minimum(D, v.kchs)), Bytes(size.operand),
            repeat=((Rows(v.krows), Bytes(v.kernel_dim * size.operand)), (Rows(v.kcols), Bytes(size.operand)))).record(
            when=all_of(v.weights != 0, v.depthwise)),
        walk("bias", v.bias, width=Bytes(v.pochs * v.acc_bytes), when=all_of(v.bias != 0, negate(v.no_bias))),
        requires=all_of(v.batches > 0, v.pochs > 0, v.input < 1 << v.addr_bits,
                        v.weights < 1 << v.addr_bits, v.bias < 1 << v.addr_bits))


def _output_beats() -> tuple[Record, ...]:
    """Only full channel groups issue a second beat."""
    port = _store_port(v.paired, v.apart)
    return port.blocks(
        "output", v.output, rows=D, tail="output last pixel block", tail_rows=v.last_pixels,
        outer=(Axis(v.batches, Bytes(v.out_rows * v.out_cols * v.out_stride)),
               Axis(v.orows, Bytes(v.out_cols * v.out_stride))),
        block=Axis(v.ocols // D, Bytes(D * v.out_stride)),
        inner=(BeatAxis(ceil_div(v.pochs, D), Bytes(D), complete=v.pochs // D),),
        tail_base=v.output + v.ocols // D * D * v.out_stride,
    )


def convolution_writes() -> Record:
    last_pixel = ((v.batches - 1) * v.out_rows * v.out_cols + (v.orows - 1) * v.out_cols
                  + (v.ocols - 1) // D * D)
    last_channel = (v.pochs - 1) // D * D
    return footprint(
        *_output_beats(),
        _scale_words(negate(v.bf16)),
        when=v.output != 0,
        requires=all_of(v.batches > 0, v.pochs > 0, v.orows > 0, v.ocols > 0,
                        v.output < 1 << v.addr_bits, store.pool_size == 0,
                        last_pixel * v.out_stride + last_channel < OFFSET_LIMIT),
    )


# Commands issued directly by the host
def _load_mode() -> tuple[Formula, ...]:
    return (negate(v.destination_is_accumulator), negate(v.destination_accumulate),
            negate(v.destination_garbage), load.stream0.pixel_repeats == 1)


def configure(port: Traffic) -> None:
    execute = requires(
        "execute", ws=1, a_stride=1, c_stride=1, strides_only=0, lut=0, alt_format=0,
        weight_alt_xor=0, a_format=0, b_format=0, transpose_a=0, transpose_b=0, activation=0,
    )
    setting = action("configuration")
    port.add("config", "CONFIG_CMD", local={}, operation=dict(forms=dict(
        load=setting, store=setting, execute=action("configure", when=execute, output="execute.out_format"),
    )))
    port.add("config", "CONFIG_SCALE_MEM", local={},
             operation=action("select", "i", "j", "k", "resident", left="act_half", right="weight_half",
                              when=requires(managed=0, act_in_place=0)))
    port.group("config", "MX_SCALE_FMT", "MX_LUT_DISABLE")


def transfers(port: Traffic, instructions: list[Record]) -> None:
    inp = RowDMA.derive(cases(instructions, "MVIN"), direction="load", memory="scratchpad",
                        setting=("load", 0), port=load.stream0)
    out = RowDMA.derive(cases(instructions, "MVOUT"), direction="store", memory="scratchpad",
                        setting=("store",), port=store)
    end = inp.address + (inp.rows - 1) * inp.pitch + inp.columns
    scale_end = v.dram + (maximum(v.rows, 1) - 1) * maximum(v.pitch, v.row_bytes) + v.row_bytes
    port.add("load", "LOAD_CMD",
        local=inp.local(LOCAL, requires=all_of(*_load_mode(), inp.rows <= sw.mesh_dim),
                        copy_fields=(load.stream0.shrunk, load.stream0.scale)),
        operation=action("codes", base=str(inp.row)),
        reads=footprint(
            inp.host("scratchpad tile", Bytes(size.operand)).record(),
            requires=all_of(*_load_mode(), inp.rows > 0, inp.rows <= sw.mesh_dim,
                            inp.columns > 0, inp.columns <= sw.mesh_dim, inp.address > 0, end <= ADDRESS_LIMIT)),
    )
    port.group("load", "LOAD2_CMD", "LOAD3_CMD")
    port.add("load", "MX_LOAD_SCALES", local=dict(scope="operand_only"),
        operation=action("scales", "gated", "destination", "select", width="row_bytes"),
        reads=footprint(
            Transfer("E8M0 scale DMA", Address(v.dram), Bytes(v.row_bytes // 8 * 8),
                Rows(maximum(v.rows, 1)), Bytes(v.pitch + (v.pitch == 0) * (v.row_bytes // 8 * 8))).record(),
            requires=all_of(v.dram % 8 == 0, v.pitch % 8 == 0, v.destination % 8 == 0,
                            v.row_bytes >= 8, scale_end <= ADDRESS_LIMIT)),
    )
    port.add("load", "MX_LOAD_LUT", reads=footprint(
            _book_region("codebooks", v.dram, v.books, v.entry_bits),
            requires=all_of(v.books > 0, v.entry_bits == FP6_LUT.operand.bits, negate(v.gated), negate(v.half_mode))),
    )
    port.add("store", "STORE_CMD",
        local=out.local(LOCAL, requires=all_of(negate(v.source_is_accumulator), negate(v.source_garbage),
                                               store.pool_stride == 0, store.pool_size == 0)),
        operation=action("readout", width=str(out.columns), base=str(out.row), rows=str(out.rows)),
        writes=footprint(
            Transfer("scratchpad rows", Address(out.address), Bytes(v.c),
                Rows(v.n), Bytes(v.S)).record(
                when=negate(v.from_acc), requires=v.c <= 64),
            *_store_port(v.paired, all_of(v.from_acc, v.c == sw.mesh_dim, v.apart), when=v.from_acc).pair(
                "accumulator rows", Address(out.address), v.n, requires=all_of(v.c >= 1, v.c <= sw.mesh_dim)),
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            requires=store.pool_size == 0,
            values=dict(
                from_acc=v.source_is_accumulator,
                n=out.rows, c=out.columns,
                **_store_mode(),
            ),
        ),
    )
    port.group("move", PRODUCT.setup)
    port.add("move", "STORE_SPAD_CMD", writes=footprint(
            _scale_words(all_of(v.from_acc, negate(v.bf16))),
            values=dict(from_acc=v.source_is_accumulator, **_readout(split=False), **_configured_scales()),
        ),
    )


def _block_storage(operations: Record) -> Record:
    """Direct tiled launches with paired code and scale banks."""
    return dict(
        format=FP8_SINGLE.operand.name, config_code=FP8_SINGLE.config_code,
        encoding="E4M3", scale_encoding="E8M0", dma_alignment=32,
        outputs={str(layouts.MX_FP8): "tiled E4M3", str(FULL_PRECISION): "BF16"},
        accumulator_group=2, accumulator_bits=64, product_stage=PRODUCT.setup,
        left_base="A_spad", right_end="B_spad_end", unused_addresses=["A_lut", "B_lut", "A_scale", "B_scale"],
        commands=operations,
    )


# Controller mnemonics used in the equations, paired with the ISA declarations.
COMMAND_ALIASES = dict(
    FLUSH_CMD="FLUSH", CONFIG_CMD="CONFIG", STORE_CMD="MVOUT", PRELOAD_CMD="PRELOAD", STORE_SPAD_CMD="STORE_SPAD",
    COMPUTE_AND_FLIP_CMD="COMPUTE_PRELOADED", COMPUTE_AND_STAY_CMD="COMPUTE_ACCUMULATE",
    LOAD_CMD="MVIN", LOAD2_CMD="MVIN2", LOAD3_CMD="MVIN3",
)
