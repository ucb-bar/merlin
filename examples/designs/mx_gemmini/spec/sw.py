"""Both hardware sequencers share the host readout and scale port."""

from merlin.contracts.architecture import Architecture, Compute, Execution, Interface, MatrixEngine, Option, Storage, Transfers, result
from merlin.contracts.formulas import UNKNOWN, Formula, Symbols, all_of, any_of, bits, maximum, negate
from merlin.contracts.controllers import (
    action, Axis, BlockConversion, BlockPort, BlockStream, Bytes, DualReadout, Equations, FilterSweep,
    FilterTile, footprint, InterleavedRows, invalidates, LocalAddress, LoopInputs, PackedTable, PairAxis,
    PairedTiles, PanelFormat, PanelLoads, ProductStages, Raster, RasterProduct, requires, ResidentProduct,
    Retained, ScalarPort, Sequence, Sideband, SpatialTile, TileGrid, walk,
)
from merlin.contracts.iteration import MATMUL
from merlin.contracts.programming import MatrixOperands, Memory, Mover, TransferLimit, fenced_queues
from merlin.contracts.views import Record

from . import config, nums
from .config import DMA_ALIGNED_TO, DMA_MAX_BYTES, SCALE_BLOCK, MxGemminiConfig
from .isa import MxGemminiISA
from .isa_encoding import FULL_PRECISION, SKIP, MxGemminiEncoding
from .nums import BF16, FP6_LUT, FP8_SINGLE, FP32, Packing, SCALAR_VPU_ARITHMETIC, SELECTED


PRODUCT = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
OUTPUT_MODE = Retained("CONFIG_CMD", "execute", MxGemminiEncoding.Config.execute, preserve_when="strides_only")
LOCAL = "vpu_scratchpad"
ROW_BYTES = "config.VECTOR_LANES * bytes.bf16"


class MxGemminiSoftware(Architecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = config.UNRESOLVED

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
            isa=isa, launch=isa[MatrixLoop.command], result=result(BF16, FP32),
            operands=MatrixOperands(self.memory["scratchpad"], None, self.memory["accumulator"]),
            state={"configure": isa["CONFIG"]},
            settings=isa.matrix.settings("bind_scales", "bind_scale_strides", "bounds", "operands",
                                         "result", "operand_strides", "result_stride"),
        )
        packed = (2 * dim, 2 * dim, SCALE_BLOCK)
        return Compute((
            array.bind("projection", (dim,) * 3, math=nums.FP8_PRODUCT, retained=("rhs",)),
            array.bind("matmul_fp4", packed, math=nums.FP4_PRODUCT),
            array.bind("matmul_fp6_lut", packed, math=nums.LUT_PRODUCT,
                       state={"load_activation_codebooks": isa["MX_LOAD_LUT"]},
                       settings=isa.matrix.settings("bind_weight_codebooks")),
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
        bus, ports = self.host(), self.isa.matrix.ports
        direct = requires(skip_stages=SKIP.mask("A", "B", "D"), spad_only=1, transpose_a=0,
                          transpose_b=0, activation=0, full_c=0, resadd=0)
        launches = bus.sequencers(
            MatrixLoop, ConvolutionLoop,
            settings=(ports["local"], ports["bounds"]),
            LOOP_WS=action("product", "accumulate", destination="c_spad_row", advance="inc_acc_address",
                           tiled="reuse_tiled", when=direct),
        )
        bus.vector(self.vector())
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
                outputs={FP8_SINGLE.config_code: "tiled E4M3", FULL_PRECISION: "BF16"},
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
        return Option("mx_vpu_profile", selected, (
            self.vector().mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim),
        ))

    def vector(self) -> ScalarPort:
        if SCALAR_VPU_ARITHMETIC.format != BF16:
            raise ValueError("MX scalar VPU arithmetic requires BF16")
        return ScalarPort.from_catalog(
            self.isa, "VPU_EXEC", selector="op", disabled="broadcast", memory="scratchpad",
            storage=LOCAL, row_bytes=ROW_BYTES, format="bf16", arithmetic=SCALAR_VPU_ARITHMETIC, live_buffers=2,
        )

    def host(self) -> BlockPort:
        """Direct commands share load state and readout with both sequencers."""
        isa = self.isa
        bus = BlockPort(isa, PRODUCT)
        execute = requires(
            "execute", ws=1, a_stride=1, c_stride=1, strides_only=0, lut=0, alt_format=0,
            weight_alt_xor=0, a_format=0, b_format=0, transpose_a=0, transpose_b=0, activation=0,
        )
        bus.setting(isa["CONFIG"], retained=(OUTPUT_MODE,),
                    execute=action("configure", when=execute, output="execute.out_format"))
        bus.select(isa["CONFIG_SCALE_MEM"], "i", "j", "k", "resident",
                   left="act_half", right="weight_half", when=requires(managed=0, act_in_place=0))
        bus.controls(reset=isa["FLUSH"], wait=isa["QUEUE_FREE"],
                     settings=(isa["MX_SCALE_FMT"], isa["MX_LUT_DISABLE"]),
                     other=(isa["CLKGATE_EN"], isa["COUNTER_OP"]))
        port = load.stream0
        bus.codes(isa["MVIN"], label="scratchpad tile", memory="scratchpad", buffer=LOCAL,
                  port=port, width=dim, element=Bytes(size.operand), when=(
                      negate(v.destination_is_accumulator), negate(v.destination_accumulate),
                      negate(v.destination_garbage), port.pixel_repeats == 1),
                  copy=(port.shrunk, port.scale), address_limit=ADDRESS_LIMIT)
        bus.planes(isa["MX_LOAD_SCALES"], label="E8M0 scale DMA", address_limit=ADDRESS_LIMIT)
        bus.read(isa["MX_LOAD_LUT"], footprint(
            TABLES.read("codebooks", v.dram, v.books, v.entry_bits),
            requires=all_of(v.books > 0, v.entry_bits == FP6_LUT.operand.bits, negate(v.gated), negate(v.half_mode)),
        ))
        self.readout(bus)
        return bus

    def readout(self, bus: BlockPort) -> None:
        """A local store can also write scales to the host."""
        command = self.isa["MVOUT"]
        out = bus.store(command, memory="scratchpad", setting="store", port=store)
        data = DualReadout(select=v.from_acc, rows=v.n, columns=v.c, lanes=dim, max_bytes=64,
                           raw="scratchpad rows", converted="accumulator rows")
        scales_out = SCALES.write(all_of(v.from_acc, negate(v.bf16)))
        bus.readout(command, out, buffer=LOCAL,
                    when=all_of(negate(v.source_is_accumulator), negate(v.source_garbage),
                                store.pool_stride == 0, store.pool_size == 0),
                    writes=data.writes(out, selector=v.source_is_accumulator, pitch=Bytes(v.S), mode=STORE_MODE,
                                       port=ROWS, split=v.paired, second=v.apart, requires=store.pool_size == 0,
                                       auxiliary=(scales_out,)))
        local = Equations(from_acc=v.source_is_accumulator, **LOCAL_MODE, **CONFIGURED)
        bus.move(self.isa["STORE_SPAD"], writes=footprint(scales_out, values=local))


# Shared geometry and state sampled by both hardware sequencers.
v = Symbols()
sw, size, dim, D = v.sw, v.bytes, v.sw.mesh_dim, v.DIM
OFFSET_LIMIT = Formula.constant(1) << config.OFFSET_BITS
ADDRESS_LIMIT = Formula.constant(1) << config.ADDRESS_BITS
load, store, scales = v.CONFIG_CMD.load, v.CONFIG_CMD.store, v.CONFIG_SCALE_MEM

TABLES = PackedTable(entries=FP6_LUT.codebook_entries, beat_bytes=8, count_bits=7, null_disables=True)
GEOMETRY = Equations(DIM=dim, dma_bytes=Formula.constant(DMA_MAX_BYTES),
                     addr_bits=Formula.constant(config.ADDRESS_BITS), acc_bytes=v.config.ACCUMULATOR_ROW_BYTES // D)
BLOCKS = Equations(block_len=maximum(v.dma_bytes // (D * size.operand), 1),
                   block_len_acc=maximum(v.dma_bytes // (D * v.acc_bytes), 1))


# A stride-only update preserves the previous format.
mode = OUTPUT_MODE.fields
FORMATS = Equations(
    fmt_a=mode.a_format, fmt_w=mode.b_format, alt=mode.alt_format, uselut=mode.lut,
    alt_w=(mode.alt_format + mode.weight_alt_xor) % 2, out_format=mode.out_format,
    act_quad=Packing.activation.quad, weight_quad=Packing.weight.quad,
    bf16=v.out_format == FULL_PRECISION, beat=(1 + v.bf16) * dim * size.bf16,
)
LOCAL_MODE = Equations(FORMATS, S=store.byte_stride)
HOST_MODE = Equations(FORMATS, apart=Packing.separate, S=store.byte_stride)
CONFIGURED = Equations(Equations(scale_base=scales.dram, scale_tiles_i=scales.i, scale_tiles_j=scales.j), Packing.scales)
STORE_MODE = Equations(HOST_MODE, CONFIGURED, paired=negate(v.act_quad), P=(1 + v.paired) * v.S)
ROWS = InterleavedRows(width=Bytes(v.beat), pitch=Bytes(v.P))
SCALES = Sideband("requantizer scales", v.scale_base, Bytes(v.walk_bytes), config.SCALE_DMA_BYTES)


def scale_plane(name: str, address: Formula, width: Formula, pitch: Formula, enabled: Formula) -> Record:
    """A zero encoded stride advances by one contiguous scale row."""
    stride = bits(pitch, 0, config.SCALE_PITCH_BITS)
    rows = Axis(v.scale_rows, Bytes(stride + (stride == 0) * width))
    return walk(name, bits(address, 0, config.ADDRESS_BITS), rows, width=Bytes(width), when=enabled)


class MatrixLoop(Sequence):
    """A null activation address leaves the resident scale policy unknown."""

    command = "LOOP_WS"
    source = "LoopMatmul.scala (gemmini 6ef699ba)"
    constants = Equations(GEOMETRY, T=maximum(sw.scale_block // D, 1))
    active = (v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix))
    when = all_of(*active, negate(v.layernorm))

    grid = TileGrid(MATMUL.bind(v.I, v.J, v.K), (v.pad_I, v.pad_J, v.pad_K), D, OFFSET_LIMIT)
    codes = PanelFormat(size.operand, v.block_len)
    seed = codes.select(v.low_d, PanelFormat(v.acc_bytes, v.block_len_acc))
    panels = PanelLoads(grid, {
        "LOAD_CMD": codes.load("lhs", v.A, load.stream0.byte_stride, transpose=v.transpose_a),
        "LOAD2_CMD": codes.load("rhs", v.B, load.stream1.byte_stride, transpose=v.transpose_b, trim=False),
        "LOAD3_CMD": seed.load("out", v.D, load.stream2.byte_stride, requires=v.low_d == load.stream2.shrunk),
    })
    output = PairedTiles(rows=PairAxis(v.I, v.ipair, D), columns=PairAxis(v.J, v.pair, D),
                         columns_per_unit=2, column_tail=v.pad_J,
                         address_limit=1 << v.addr_bits, offset_limit=OFFSET_LIMIT)
    counts = Equations(
        MX_LOAD_SCALES=v.A_scales_loaded + v.scale_managed, MX_LOAD_LUT=(v.A_lut != 0) + (v.B_lut != 0),
        **panels.bursts.counts, CONFIG_SCALE_MEM=v.executes * v.scale_managed,
        **PRODUCT.stationary(grid.domain, "rhs", enabled=v.executes),
        STORE_CMD=output.requests(v.stores_C), STORE_SPAD_CMD=output.requests(v.stores_spad, split=v.tsplit),
    )
    overwrites = invalidates((v.CONFIG_SCALE_MEM, all_of(v.executes, v.scale_managed)),
                             (v.CONFIG_CMD.norm, all_of(v.stores_C, v.layernorm)))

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
            HOST_MODE, self.layout(), BLOCKS, self.panels.bursts.equations, self.panels.enables,
            Equations(
                executes=negate(v.skip_ex), scale_managed=v.A_scale != 0,
                A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
                stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
                stores_spad=all_of(negate(v.skip_store), v.spad_only),
                byte_codes=Packing.byte_codes,
                tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
            ),
            self.scale_layout(), Packing.scales,
        )

    def layout(self) -> Equations:
        """Full, BF16 and packed outputs use different tile increments."""
        narrow_row = v.bf16 * 4 * D * v.C_stride + (1 - v.bf16) * v.quad_nd * D
        narrow_col = v.bf16 * 4 * D + (1 - v.bf16) * D // 8
        return Equations(
            Packing.pairing, self.output.geometry(self.registers.bounds.pad_i),
            quad_nd=v.pair * v.J + (1 - v.pair) * 2 * v.J,
            C_row_tile=v.full_c * 2 * D * v.C_stride + (1 - v.full_c) * narrow_row,
            C_col_tile=v.full_c * D * D // 2 + (1 - v.full_c) * narrow_col,
            tag_paired=any_of(all_of(v.weight_quad, negate(v.act_quad)), v.shared),
            tag_split=any_of(v.act_quad, v.weight_quad, v.shared),
            P=(1 + v.tag_paired) * v.S, layernorm=any_of(v.activation == 2, v.activation == 4),
        )

    def scale_layout(self) -> Equations:
        """Only an executing, managed product replaces the configured scale geometry."""
        managed = all_of(v.scale_managed, v.executes)
        books = maximum(v.J * D << v.narrow_type >> v.G, 1)
        repetitions = v.lut_per_k_block * (v.K // v.T) + (1 - v.lut_per_k_block)
        return Equations(
            G=bits(scales.lut_log2_rows, 0, 5),
            lut_bits_a=Packing.activation.table_bits, lut_bits_b=Packing.weight.table_bits,
            act_books=v.I * D << v.narrow_act >> v.G, weight_books=books * repetitions,
            scale_rows=maximum(bits(v.K // v.T, 0, 8), 1),
            A_scale_row=(v.I << v.narrow_act) * D // 8 * 8, B_scale_row=(v.J << v.narrow_type) * D // 8 * 8,
            scale_base=(1 - managed) * scales.dram,
            scale_tiles_i=managed * bits(v.I, 0, 9) + (1 - managed) * scales.i,
            scale_tiles_j=managed * bits(v.J, 0, 9) + (1 - managed) * scales.j,
        )

    def reads(self) -> Record:
        return footprint(
            *self.panels.bursts.regions(),
            scale_plane("A scales", v.A_scale, v.A_scale_row, v.A_scale_stride, v.A_scales_loaded),
            scale_plane("B scales", v.B_scale, v.B_scale_row, v.B_scale_stride, v.scale_managed),
            TABLES.read("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
            TABLES.read("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
            requires=all_of(*self.active, *self.panels.bounds(1 << v.addr_bits)),
        )

    def writes(self) -> Record:
        port = ROWS.port(v.tag_paired, all_of(v.stores_C, v.tag_split, v.apart), when=v.stores_C)
        return footprint(
            *self.output.write(port, v.C, v.C_stride, pitches=(v.C_row_tile, v.C_col_tile),
                               requires=(store.pool_size == 0,)),
            SCALES.write(all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))),
            requires=all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm)),
        )


class ConvolutionLoop(Sequence):
    """Reuse each filter group across the pixel raster. Only full blocks send a second beat."""

    command = "LOOP_CONV_WS"
    source = "LoopConv.scala (gemmini 6ef699ba)"
    constants = GEOMETRY
    sweep = RasterProduct(
        Raster(SpatialTile(v.batches, v.orows, v.ocols, v.pochs),
               (v.out_rows, v.out_cols), Bytes(v.out_stride), pixels=D, channels=D),
        FilterSweep(FilterTile(v.krows, v.kcols, v.kchs, v.pochs),
                    (v.kernel_dim, v.in_channels, v.weight_stride), Bytes(size.operand), lanes=D),
        activation=v.input, weights=v.weights, bias=v.bias, output=v.output,
        address_limit=1 << v.addr_bits, offset_limit=OFFSET_LIMIT,
    )
    when = sweep.nonempty
    visits, counts = sweep.stationary(
        PRODUCT, taps=(v.pixels_per_row_eff, v.pixels_per_row),
        load=("LOAD2_CMD", v.weight_och_step, v.block_len * D, v.weight_loads),
        seed=("LOAD3_CMD", v.bias_och_step, v.block_len_acc * D),
        groups=v.new_weights, products=v.matmuls, remainder=v.last_pixels, store="STORE_CMD", configure="CONFIG_CMD",
    )
    overwrites = invalidates((load, sweep.configured))

    def inputs(self) -> LoopInputs:
        r = self.registers
        im, k, pad, s = r.image, r.kernel, r.padding, r.strides
        return LoopInputs(
            shape=dict(batch_size=im.batch, in_rows=im.input_rows, in_cols=pad.input_cols,
                       in_channels=im.input_channels, out_rows=im.output_rows, out_cols=im.output_columns,
                       out_channels=im.output_channels, kernel_dim=k.kernel_size, stride=im.stride,
                       padding=im.padding, batches=k.batches, orows=s.output_rows, ocols=s.output_cols,
                       pochs=k.channels, krows=pad.kernel_rows, kcols=pad.kernel_cols, kchs=pad.kernel_channels),
            addresses=dict(input=r.io.input, weights=r.arrays.weights, bias=r.io.bias, output=r.arrays.output),
            strides=dict(in_stride=s.input_stride, weight_stride=s.weight_stride, out_stride=s.output_stride),
        )

    def equations(self) -> Equations:
        p, s = self.registers.padding, self.registers.strides
        padding = Equations(lpad=p.left_pad, dpad=p.down_pad, upad=p.up_pad, rpad=p.right_pad,
                            kernel_dilation=s.kernel_dilation)
        window = self.sweep.spans(v.irows_unpadded, v.icols_unpadded, v.stride, v.kernel_dilation,
                                  vertical=(v.upad, v.dpad), horizontal=(v.lpad, v.rpad))
        return Equations(padding, STORE_MODE, window, BLOCKS, self.visits)

    def reads(self) -> Record:
        return self.sweep.read((v.irows_unpadded, v.icols_unpadded), (v.in_rows, v.in_cols, v.in_stride),
                               contiguous=negate(v.downsample), depthwise=v.depthwise, outputs=v.block_len * D,
                               bias_bytes=Bytes(v.acc_bytes), use_bias=negate(v.no_bias))

    def writes(self) -> Record:
        return self.sweep.write(ROWS.port(v.paired, v.apart), SCALES.write(negate(v.bf16)),
                                remainder=v.last_pixels, requires=store.pool_size == 0)
