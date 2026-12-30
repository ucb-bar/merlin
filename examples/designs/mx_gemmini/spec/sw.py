"""Both hardware sequencers share the host readout and scale port."""

from merlin.contracts.architecture import (
    Architecture, Compute, Execution, Interface, IssueSelectors, MatrixEngine, Option, Storage, StoreUpdates, Transfers, result,
)
from merlin.contracts.controllers import (
    BlockConversion, BlockDrain, BlockStream, Bytes, Controls, DualReadout, Equations, FilterSweep, FilterTile,
    HostInterface, InterleavedRows, invalidates, LoopInputs, PackedTable, Matmul,
    PanelFormat, PanelRead, PitchedPlane, PlaneLayout, PlaneLoad, PlaneMirror, ProductStages, Raster, RasterProduct,
    requires,
    ResidentProduct, Retained, RowBuffer, Rows, RowStore, RowUse, ScalarPort, Sequencer, Sideband, SpatialTile, Stage,
    ScalePlane, TableLoad, TileLoad,
)
from merlin.contracts.dataflow import Dataflow, dataflow
from merlin.contracts.formulas import UNKNOWN, Formula, Symbols, all_of, any_of, bits, implies, maximum, negate
from merlin.contracts.hardware.families import Matrix
from merlin.contracts.hardware.read_packets import GreedyReads
from merlin.contracts.programming import MatrixOperands, Memory, Mover
from merlin.contracts.views import Record

from . import config, nums
from .config import HOST_DMA, SCALE_BLOCK, SCALE_WORD_BYTES, MxGemminiConfig
from .isa import MxGemminiISA
from .isa_encoding import FULL_PRECISION, LUT_GROUP_BITS, SKIP, MxGemminiEncoding
from .nums import BF16, FP6_LUT, FP8_SINGLE, FP32, Packing, SCALAR_VPU_ARITHMETIC


PRODUCT = ProductStages("PRELOAD_CMD", "COMPUTE_AND_FLIP_CMD", "COMPUTE_AND_STAY_CMD")
OUTPUT_MODE = Retained("CONFIG_CMD", "execute", MxGemminiEncoding.Config.execute, preserve_when="strides_only")
v = Symbols()
sw, size, dim, D = v.sw, v.bytes, v.sw.mesh_dim, v.DIM
LOCAL = RowBuffer("vpu_scratchpad", "scratchpad", Rows(v.config.SCRATCHPAD_ROWS),
                  Bytes(v.config.VECTOR_LANES * size.bf16))


class MxGemminiSoftware(Architecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = config.UNRESOLVED

    def storage(self) -> Storage:
        cfg = self.cfg
        scratchpad = Memory.view("scratchpad", cfg.scratchpad, format="packed_byte", bits=8)
        accumulator = Memory.view("accumulator", cfg.accumulator, format="bf16", bits=BF16.bits)
        return Storage((scratchpad, accumulator), managed={"scale_memory": config.SCALE_MEMORY})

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

    def dataflow(self) -> Dataflow:
        return dataflow(Matrix().engine("array", *self.engines.matrix))

    def transfers(self) -> Transfers:
        # The reservation station compares local rows only. Overlapping host bytes require a fence.
        dma = Mover.symmetric("dma", HOST_DMA, unordered=("load", "store"),
                              read_packets=GreedyReads.from_dma(HOST_DMA))
        return Transfers((dma,))

    def execution(self) -> Execution:
        step = self.isa.step
        flag = StoreUpdates(codebook_enabled=(step("MX_LOAD_LUT", gated=0), step("MX_LUT_DISABLE")))
        return Execution.fenced(
            self.isa, ingress="rocc_ready_valid", source=config.STORE_ORDER,
            selectors=IssueSelectors(("load", "execute", "store", "vector"), source=config.ISSUE),
            ordered=StoreUpdates(output_format=OUTPUT_MODE.full_update(self.isa),
                                 scale_output=step("CONFIG_SCALE_MEM")),
            dispatched=flag if self.cfg.codebook_tables else None,
            visibility="Fence before host observation. Bind the selected MX hardware and platform completion event.",
        )

    def interface(self) -> Interface:
        """Issue paths and visibility of resident codes, scales and readout."""
        direct = requires(skip_stages=SKIP.mask("A", "B", "D"), spad_only=1, transpose_a=0,
                          transpose_b=0, full_c=0, resadd=0)
        return BlockStream(
            bus=self.host(), host=config.HOST, image=config.IMAGE,
            other_controllers=(ConvolutionLoop,), vector=self.vector(),
            local=self.isa.local,
            memories={"scratchpad": self.cfg.scratchpad.rtl, "accumulator": self.cfg.accumulator.rtl},
            conversion=BlockConversion(
                drain=BlockDrain(read_slots=8, delay=3),
                instruction=self.isa["SPAD_REQUANT"], group=sw.scale_block,
                width=sw.mesh_dim, input_bytes=size.bf16, tiled="tiled", resident="resident",
            ),
            product=ResidentProduct(
                planes=MatrixLoop.resident,
                controller=MatrixLoop, settings=("local", "bounds"), when=direct,
                accumulate="accumulate", destination="c_spad_row", advance="inc_acc_address", tiled="reuse_tiled",
                format=FP8_SINGLE, scale=nums.E8M0_SCALE, dma_alignment=config.SCALE_DMA_BYTES,
                outputs={FP8_SINGLE.config_code: "tiled E4M3", FULL_PRECISION: "BF16"},
                accumulator_group=2, accumulator_bits=8 * config.ACCUMULATOR_LANE_BYTES,
                left_base="A_spad", right_end="B_spad_end",
                unused_addresses=("A_lut", "B_lut", "A_scale", "B_scale"),
            ),
            profile="mx.e4m3_spad.v1", limits=config.MODEL_LIMITS, sources=config.EFFECT_SOURCES,
        )

    def profile(self, profile: Record) -> Option:
        selected = config.select_vpu(self.cfg, profile)
        return Option("mx_vpu_profile", selected, (
            self.vector().mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim),
        ))

    def vector(self) -> ScalarPort:
        if SCALAR_VPU_ARITHMETIC.format != BF16:
            raise ValueError("MX scalar VPU arithmetic requires BF16")
        return ScalarPort.from_catalog(
            self.isa, "VPU_EXEC", selector="op", disabled="broadcast", buffer=LOCAL,
            format="bf16", arithmetic=SCALAR_VPU_ARITHMETIC, live_buffers=2,
        )

    def host(self) -> HostInterface:
        """Both sequencers and the direct commands use the same ports."""
        isa = self.isa
        tile = TileLoad(
            isa["MVIN"], "scratchpad tile", dim, Bytes(size.operand),
            when=(negate(v.destination_is_accumulator), negate(v.destination_accumulate),
                  negate(v.destination_garbage)),
            context={"pixel_repeats": 1}, copy=("shrunk", "scale"),
        )
        # Stores to either destination share the auxiliary scale writer.
        readout = RowStore(
            isa["MVOUT"], DualReadout(select=v.from_acc, rows=v.n, columns=v.c, lanes=dim, max_bytes=64,
                                      raw="scratchpad rows", converted="accumulator rows"),
            port=store, selector=v.source_is_accumulator, pitch=Bytes(v.S), mode=STORE_MODE,
            rows=ROWS, split=v.paired, second=v.apart, requires=store.pool_size == 0,
            local_when=all_of(negate(v.source_is_accumulator), negate(v.source_garbage),
                              store.pool_stride == 0, store.pool_size == 0),
            auxiliary=(SCALES.write(all_of(v.from_acc, negate(v.bf16))),),
            mirror=(isa["STORE_SPAD"], Equations(LOCAL_MODE, CONFIGURED)),
        )
        return HostInterface(
            stages=PRODUCT, buffer=LOCAL, address_limit=ADDRESS_LIMIT,
            configuration=OUTPUT_MODE.writes(
                "out_format", c_stride=1, lut=0, alt_format=0, weight_alt_xor=0,
                a_format=0, b_format=0, transpose_a=0, transpose_b=0,
            ),
            controls=Controls(reset=isa["FLUSH"],
                              settings=(isa["MX_SCALE_FMT"], isa["MX_LUT_DISABLE"]),
                              other=(isa["CLKGATE_EN"], isa["COUNTER_OP"], isa["QUEUE_FREE"])),
            loads=(
                tile,
                PlaneLoad(isa["MX_LOAD_SCALES"], "E8M0 scale DMA", direct=("i", "j", "k", "resident")),
                TableLoad(isa["MX_LOAD_LUT"], "codebooks", FULL_TABLES),
            ),
            stores=(readout,),
        )


# The controller assigns values to these exact instruction fields.
scale_load = MxGemminiEncoding.ScaleMemory.load_scales
scale_config = MxGemminiEncoding.ScaleMemory.configure
PLANES = PitchedPlane(scale_load["dram"], scale_load["pitch"], scale_load["rows"])
OFFSET_LIMIT = Formula.constant(1) << config.OFFSET_BITS
ADDRESS_LIMIT = Formula.constant(1) << config.ADDRESS_BITS
load, store, scales = v.CONFIG_CMD.load, v.CONFIG_CMD.store, v.CONFIG_SCALE_MEM

TABLES = PackedTable(entries=FP6_LUT.codebook_entries, beat_bytes=SCALE_WORD_BYTES, count_bits=7, null_disables=True)
FULL_TABLES = TABLES.buffer(tables=v.config.CODEBOOK_TABLES, entry_bits=FP6_LUT.operand.bits)
HALF_TABLES = TABLES.buffer(tables=v.config.CODEBOOKS_PER_HALF, entry_bits=FP6_LUT.operand.bits)
GEOMETRY = Equations(DIM=dim, dma_bytes=Formula.constant(HOST_DMA.max_bytes),
                     addr_bits=Formula.constant(config.ADDRESS_BITS), acc_bytes=v.config.ACCUMULATOR_ROW_BYTES // D)
BLOCKS = Equations(block_len=maximum(v.dma_bytes // (D * size.operand), 1),
                   block_len_acc=maximum(v.dma_bytes // (D * v.acc_bytes), 1))


# A stride-only update preserves the previous format.
FORMATS = Packing.formats(OUTPUT_MODE.fields)
LOCAL_MODE = Equations(FORMATS, S=store.byte_stride)
HOST_MODE = Equations(FORMATS, apart=Packing.separate, S=store.byte_stride)
CONFIGURED = Equations(Equations(scale_base=scales.dram, scale_tiles_i=scales.i, scale_tiles_j=scales.j), Packing.scales)
STORE_MODE = Equations(HOST_MODE, CONFIGURED, paired=negate(v.act_quad), P=(1 + v.paired) * v.S)
ROWS = InterleavedRows(width=Bytes(v.beat), pitch=Bytes(v.P))
SCALES = Sideband("requantizer scales", v.scale_base, Bytes(v.walk_bytes), config.SCALE_DMA_BYTES)


class MatrixLoop(Sequencer):
    """A null activation address leaves the resident scale policy unknown."""

    command = "LOOP_WS"
    source = "LoopMatmul.scala (gemmini 6ef699ba)"
    domain = Matmul(v.I, v.J, v.K, tile=D, offset_limit=OFFSET_LIMIT)
    blocks = domain.grouped_along(v.K, elements=sw.scale_block, step=v.T)
    constants = Equations(GEOMETRY, blocks.constants)
    active = (*domain.nonempty, negate(v.resadd), negate(v.kmix), negate(v.akmix))
    # The managed setup command must represent every tile count before assignment.
    managed = all_of(v.scale_managed, v.executes)
    fits = domain.fits(scale_config["i"], scale_config["j"], scale_config["k"])
    when = all_of(*active, negate(v.layernorm), implies(managed, fits))

    codes = PanelFormat(size.operand, v.block_len)
    seed = codes.select(v.low_d, PanelFormat(v.acc_bytes, v.block_len_acc))
    # MxGeom.W column groups occupy one physical accumulator row.
    fold = maximum(D, sw.scale_block // 2) // D
    output = domain.paired(rows=v.ipair, columns=v.pair, columns_per_unit=2,
                           address_limit=1 << v.addr_bits, fold=fold)
    overwrites = invalidates((v.CONFIG_SCALE_MEM, all_of(v.executes, v.scale_managed)),
                             (v.CONFIG_CMD.norm, all_of(v.stores_C, v.layernorm)))

    # Resident panels occupy one row per mesh lane. Each packed axis doubles the BF16 output.
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    local_product = all_of(*active, v.spad_only, v.skip_A, v.skip_B, v.skip_D, v.executes,
                           bounds.pad_i == 0, bounds.pad_j == 0, bounds.pad_k == 0)
    full_groups = all_of(D == 16, v.fmt_a == v.fmt_w, negate(v.alt), negate(v.alt_w), negate(v.uselut),
                         v.A_lut == 0, v.B_lut == 0, negate(v.reuse_tiled), negate(v.layernorm),
                         any_of(v.fmt_w == nums.FP4_QUAD.config_code,
                                all_of(v.fmt_w == FP8_SINGLE.config_code, v.I % v.T == 0, v.J % 4 == 0)))
    rhs = domain.rows("rhs")
    result = domain.rows("out", per_tile=D * size.bf16 * (1 + v.narrow_act) * (1 + v.narrow_type))
    local_rows = (
        RowUse("lhs", "read", LOCAL.backing, Rows(v.A_spad), domain.rows("lhs"), visits=v.J, requires=local_product),
        RowUse("rhs", "read", LOCAL.backing, Rows(v.B_spad_end - rhs.value), rhs, visits=1, requires=local_product),
        RowUse("out", "write", LOCAL.backing, Rows(v.c_spad_row), result, visits=1, when=v.stores_spad,
               requires=all_of(local_product, full_groups, v.bf16, negate(v.full_c))),
    )

    def inputs(self) -> LoopInputs:
        r = self.registers
        b, ab, dc = r.bounds, r.operand_strides, r.result_stride
        scale, pitch, lut = r.bind_scales, r.bind_scale_strides, r.bind_weight_codebooks
        return self.domain.inputs(
            (b.i, b.j, b.k), tails=(b.pad_i % D, b.pad_j % D, b.pad_k % D),
            A_spad=r.local.a, B_spad_end=r.local.b,
            A=(r.operands.a, ab.a_stride), B=(r.operands.b, ab.b_stride),
            C=(r.result.c, dc.c_stride), D=(r.result.d, dc.d_stride),
            A_scale=(scale.a, pitch.a_stride), B_scale=(scale.b, pitch.b_stride), A_lut=lut.a, B_lut=lut.b,
        )

    control = Equations(
        executes=negate(v.skip_ex), scale_managed=v.A_scale != 0,
        A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
        stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
        stores_spad=all_of(negate(v.skip_store), v.spad_only), byte_codes=Packing.byte_codes,
        tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
    )

    # Only an executing managed product replaces the configured scale geometry.
    group = Equations(G=bits(scales.lut_log2_rows, 0, LUT_GROUP_BITS))
    scales_in = blocks.planes(
        PLANES, rows=v.scale_rows, beat_bytes=SCALE_WORD_BYTES,
        lhs=ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded),
        rhs=ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed),
    )
    planes = Equations(
        group, Packing.tables(blocks.complete), scales_in.equations,
        scale_base=(1 - managed) * scales.dram,
        scale_tiles_i=managed * scale_config["i"].truncate(v.I) + (1 - managed) * scales.i,
        scale_tiles_j=managed * scale_config["j"].truncate(v.J) + (1 - managed) * scales.j,
    )

    # Explicit writes use the live operand widths. A managed load carries
    # its own layout and may replace both banks during the launch.
    resident = PlaneLayout(
        formats=FORMATS, tags=(v.act_quad, v.weight_quad), reset=(0, 0),
        sizes=(v.scale_rows * v.A_scale_row, v.scale_rows * v.B_scale_row),
        when=all_of(*active, v.executes, negate(v.scale_managed), v.B_scale == 0,
                    v.A_lut == 0, v.B_lut == 0, negate(v.uselut), v.K % v.T == 0,
                    v.scale_rows == blocks.complete, v.I == scales.i, v.J == scales.j, v.K == scales.k,
                    v.pad_I == 0, v.pad_J == 0, v.pad_K == 0),
        preserves=all_of(negate(v.scale_managed), any_of(v.bf16, negate(scales.resident))),
        writeback=PlaneMirror(
            when=all_of(v.stores_spad, v.reuse_tiled, scales.resident, v.shared,
                        Packing.output.primary_fp8(negate(v.uselut))),
            bank=1 - scales.act_half, size=v.I * D * v.J * D // sw.scale_block,
        ),
    )

    def fetch(self) -> Stage:
        a, b, d = self.load_port("MVIN"), self.load_port("MVIN2"), self.load_port("MVIN3")
        panels = self.domain.loads(
            lhs=PanelRead(v.A, via=a, format=self.codes, transpose=v.transpose_a),
            rhs=PanelRead(v.B, via=b, format=self.codes, transpose=v.transpose_b, trim=False),
            seed=PanelRead(v.D, via=d, format=self.seed, requires=v.low_d == d.fields.shrunk),
        )
        return panels.fetch(
            limit=self.output.address_limit, requires=self.active,
            MX_LOAD_SCALES=self.scales_in.requests,
            MX_LOAD_LUT=(
                HALF_TABLES.request("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
                HALF_TABLES.request("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
            ),
        )

    stores = output.store(
        "STORE_CMD", v.C, ROWS.port(v.tag_paired, all_of(v.stores_C, v.tag_split, v.apart), when=v.stores_C),
        pitches=(v.C_row_tile, v.C_col_tile), requires=(store.pool_size == 0,),
        local=("STORE_SPAD_CMD", v.stores_spad, v.tsplit),
        auxiliary=(SCALES.write(all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))),),
        valid=all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm), implies(managed, fits)),
    )

    def stages(self) -> tuple[Stage, ...]:
        mixed = Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A)
        geometry = self.output.geometry(self.registers.bounds.pad_i)
        layout = Equations(Packing.pairing, geometry, Packing.pitches, layernorm=any_of(v.activation == 2, v.activation == 4))
        return (
            Stage(equations=Equations(mixed, SKIP.decode(prefix="skip_"), HOST_MODE, layout, BLOCKS)),
            self.fetch(),
            Stage(equations=Equations(self.control, self.planes, Packing.scales),
                  counts=Equations(CONFIG_SCALE_MEM=v.executes * v.scale_managed)),
            self.domain.stationary("rhs", PRODUCT, enabled=v.executes),
            self.stores,
        )


class ConvolutionLoop(Sequencer):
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

    def stages(self) -> tuple[Stage, ...]:
        p, s = self.registers.padding, self.registers.strides
        window = self.sweep.window(stride=v.stride, dilation=s.kernel_dilation,
                                   vertical=(p.up_pad, p.down_pad), horizontal=(p.left_pad, p.right_pad))
        return (Stage(
            equations=Equations(STORE_MODE, window.equations, BLOCKS, self.visits), counts=self.counts,
            reads=self.sweep.read(window.shape, (v.in_rows, v.in_cols, v.in_stride),
                                  contiguous=negate(v.downsample), depthwise=v.depthwise, outputs=v.block_len * D,
                                  bias_bytes=Bytes(v.acc_bytes), use_bias=negate(v.no_bias)),
            writes=self.sweep.write(ROWS.port(v.paired, v.apart), SCALES.write(negate(v.bf16)),
                                    remainder=v.last_pixels, requires=store.pool_size == 0),
        ),)
