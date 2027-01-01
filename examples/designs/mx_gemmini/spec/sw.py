"""Host commands, matrix products and convolution share one row and scale interface."""

from dataclasses import replace

from merlin.contracts import controllers as ctrl
from merlin.contracts.architecture import (
    Compute,
    Execution,
    Interface,
    IssueSelectors,
    MatrixEngine,
    Option,
    StoreUpdates,
    SystolicArchitecture,
    result,
)
from merlin.contracts.controllers import (
    Bytes,
    Equations,
    PackedPanel,
    PanelFormat,
    Rows,
    Stage,
)
from merlin.contracts.formulas import (
    UNKNOWN,
    Formula,
    Symbols,
    all_of,
    any_of,
    bits,
    ceil_div,
    implies,
    maximum,
    negate,
    select,
)
from merlin.contracts.hardware.bank_ports import RowWriters
from merlin.contracts.hardware.families import BlockScaledArray
from merlin.contracts.hardware.storage import BankedMemory
from merlin.contracts.programming import MatrixOperands
from merlin.contracts.views import Record

from . import config, nums
from .config import HOST_DMA, SCALE_BLOCK, SCALE_WORD_BYTES, MxGemminiConfig
from .isa import CATALOG, MxGemminiISA
from .isa_encoding import FULL_PRECISION, LUT_GROUP_BITS, SKIP, MxGemminiEncoding
from .nums import BF16, FP6_TABLE, FP8_SINGLE, FP32, VPU, Packing

OUTPUT_MODE = ctrl.Retained.from_catalog(CATALOG, "CONFIG", "execute")
v = Symbols()
sw, size = v.sw, v.bytes
LOCAL = ctrl.RowBuffer(
    "vpu_scratchpad", "scratchpad",
    Rows(v.config.SCRATCHPAD_ROWS), Bytes(v.config.VECTOR_LANES * size.bf16),
)


class MxGemminiSoftware(SystolicArchitecture[MxGemminiConfig, MxGemminiISA]):
    name = config.IMAGE.namespace
    unresolved = config.UNRESOLVED
    engine = "array"

    scratchpad_format = "packed_byte", 8
    scratchpad_mapping = "contiguous_rows"
    accumulator_format = "bf16", BF16
    # The reservation station compares local rows only. Overlapping host bytes require a fence.
    dma_unordered = ("load", "store")

    def compute(self) -> Compute:
        array = BlockScaledArray(tile=self.cfg.dim, block=SCALE_BLOCK, packing=(2, 2), panels=self.cfg.windows.panels)
        loop = self.matrix_port()
        fp8 = loop.bind("projection", array.native(nums.FP8_PRODUCT), retained=("rhs",))
        if not self.cfg.mixed_products:
            return Compute((fp8,))

        fp4 = loop.bind("matmul_fp4", array.packed(nums.FP4_PRODUCT))
        fp6 = loop.bind(
            "matmul_fp6_lut", array.packed(nums.LUT_PRODUCT, group=nums.NATIVE_BOOK.group_size),
            state={"load_activation_codebooks": self.isa["MX_LOAD_LUT"]},
            settings=self.isa.matrix.settings("bind_weight_codebooks"),
        )
        return Compute((fp8, fp4, fp6))

    def execution(self) -> Execution:
        step = self.isa.step
        ordered = StoreUpdates(
            output_format=OUTPUT_MODE.full_update(self.isa),
            scale_output=step("CONFIG_SCALE_MEM"),
        )
        codebooks = None
        if self.cfg.codebook_tables:
            codebooks = StoreUpdates(codebook_enabled=(step("MX_LOAD_LUT", gated=0), step("MX_LUT_DISABLE")))
        return Execution.fenced(
            self.isa, ingress="rocc_ready_valid", source=config.STORE_ORDER,
            selectors=IssueSelectors(("load", "execute", "store", "vector"), source=config.ISSUE),
            # Scratchpad.scala arbitrates one write per bank. The fused unit adds a fifth pipeline stage.
            row_writers=RowWriters(
                "VPU_EXEC", "scratchpad", units=config.VPU_UNITS, depth=8, stall_at=4, in_flight=5,
                interlock_read_banks=True,
            ),
            ordered=ordered,
            dispatched=codebooks,
            visibility="Fence before host observation. Bind the selected MX hardware and platform completion event.",
        )

    def interface(self) -> Interface:
        """Issue paths and visibility of resident codes, scales and readout."""
        return ctrl.BlockStream(
            bus=self.host(), host=config.HOST, image=config.IMAGE,
            product=self.resident_product(), other_controllers=(ConvolutionLoop,),
            vector=self.vector(), conversion=self.requantize(), local=self.isa.local,
            memories=self.memory.rtl, profile="mx.e4m3_spad.v1",
            limits=config.MODEL_LIMITS, sources=config.EFFECT_SOURCES,
        )

    @property
    def managed(self) -> tuple[tuple[str, BankedMemory], ...]:
        return (("scale_memory", self.cfg.scale_memory),)

    def matrix_port(self) -> MatrixEngine:
        isa = self.isa
        return MatrixEngine(
            isa=isa, launch=isa[MatrixLoop.command], result=result(BF16, FP32),
            operands=MatrixOperands(self.memory["scratchpad"], None, self.memory["accumulator"]),
            state={"configure": isa["CONFIG"]},
            settings=isa.matrix.settings("bind_scales", "bind_scale_strides") | isa.panels,
        )

    def requantize(self) -> ctrl.BlockConversion:
        return ctrl.BlockConversion(
            drain=ctrl.BlockDrain(read_slots=8, delay=3),
            instruction=self.isa["SPAD_REQUANT"], group=sw.scale_block,
            width=sw.mesh_dim, input_bytes=size.bf16, tiled="tiled", resident="resident",
        )

    def resident_product(self) -> ctrl.ResidentProduct:
        """Both panels already reside in the scratchpad. Only execute and store run."""
        direct = ctrl.requires(
            skip_stages=SKIP.mask("A", "B", "D"), spad_only=1,
            transpose_a=0, transpose_b=0, full_c=0, resadd=0,
        )
        return ctrl.ResidentProduct(
            planes=ResidentScales.planes,
            controller=MatrixLoop, settings=("local", "bounds"), when=direct,
            accumulate="accumulate", destination="c_spad_row", advance="inc_acc_address", tiled="reuse_tiled",
            format=FP8_SINGLE, scale=nums.E8M0_SCALE, dma_alignment=config.SCALE_DMA_BYTES,
            outputs={FP8_SINGLE.config_code: "tiled E4M3", FULL_PRECISION: "BF16"},
            accumulator_group=2, accumulator_bits=8 * config.ACCUMULATOR_LANE_BYTES,
            unused_addresses=("A_lut", "B_lut", "A_scale", "B_scale"),
            **MatrixLoop.resident.ports,
        )

    def profile(self, profile: Record) -> Option:
        selected = config.select_vpu(self.cfg, profile)
        return Option("mx_vpu_profile", selected, (
            self.vector().mapping("vpu_scalar", semantics="scalar_bf16", tile_rows=self.cfg.dim),
        ))

    def vector(self) -> ctrl.ScalarPort:
        if VPU.format != BF16:
            raise ValueError("MX scalar VPU arithmetic requires BF16")
        return ctrl.ScalarPort.from_catalog(
            self.isa, "VPU_EXEC", selector="op", disabled="broadcast", buffer=LOCAL,
            format="bf16", arithmetic=VPU, live_buffers=2,
        )

    def host(self) -> ctrl.HostInterface:
        """MVIN, scales and codebooks have separate load paths. MVOUT selects the readout."""
        isa = self.isa
        tables = (ctrl.TableLoad(isa["MX_LOAD_LUT"], "codebooks", FULL_TABLES),) if self.cfg.codebook_tables else ()
        controls = ctrl.Controls(
            reset=isa["FLUSH"],
            settings=(isa["MX_SCALE_FMT"], isa["MX_LUT_DISABLE"]),
            other=(isa["CLKGATE_EN"], isa["COUNTER_OP"], isa["QUEUE_FREE"]),
        )
        configuration = OUTPUT_MODE.writes(
            "out_format", c_stride=1, lut=0, alt_format=0, weight_alt_xor=0,
            a_format=0, b_format=0, transpose_a=0, transpose_b=0,
        )
        return ctrl.HostInterface(
            stages=ctrl.ProductStages.resident(self.isa, "PRELOAD"),
            buffer=LOCAL, address_limit=ADDRESS_LIMIT,
            configuration=configuration, controls=controls,
            loads=(
                self.move_in(),
                ctrl.PlaneLoad(isa["MX_LOAD_SCALES"], "E8M0 scale DMA", direct=("i", "j", "k", "resident")),
                *tables,
            ),
            stores=(self.move_out(),),
        )

    def move_in(self) -> ctrl.TileLoad:
        return ctrl.TileLoad(
            self.isa["MVIN"], "scratchpad tile", sw.mesh_dim, Bytes(size.operand),
            when=(negate(v.destination_is_accumulator), negate(v.destination_accumulate), negate(v.destination_garbage)),
            context={"pixel_repeats": 1}, copy=("shrunk", "scale"),
        )

    def move_out(self) -> ctrl.RowStore:
        """Only a converted, narrow accumulator store writes scales alongside the data."""
        store = Readout.store
        data = ctrl.DualReadout(
            select=v.from_acc, rows=v.n, columns=v.c, lanes=sw.mesh_dim, max_bytes=64,
            raw="scratchpad rows", converted="accumulator rows",
        )
        local_copy = all_of(
            negate(v.source_is_accumulator), negate(v.source_garbage),
            store.pool_stride == 0, store.pool_size == 0,
        )
        write_scales = all_of(v.from_acc, negate(v.bf16))
        return ctrl.RowStore(
            self.isa["MVOUT"], data, port=store, selector=v.source_is_accumulator,
            pitch=Bytes(v.S), mode=Readout.direct, rows=Readout.rows, split=v.paired, second=v.apart,
            requires=store.pool_size == 0, local_when=local_copy,
            auxiliary=(Readout.scales.write(write_scales),),
            mirror=(self.isa["STORE_SPAD"], Readout.local),
        )


# Both loops count tiles in mesh lanes and bound addresses in bytes.
OFFSET_LIMIT = Formula.constant(1) << config.OFFSET_BITS
ADDRESS_LIMIT = Formula.constant(1) << config.ADDRESS_BITS
GEOMETRY = Equations(
    DIM=sw.mesh_dim,
    dma_bytes=Formula.constant(HOST_DMA.max_bytes),
    addr_bits=Formula.constant(config.ADDRESS_BITS),
    # Bias DMA counts lanes. A folded accumulator word can span several tiles.
    acc_bytes=Formula.constant(config.ACCUMULATOR_LANE_BYTES),
)
BLOCKS = Equations(
    block_len=maximum(v.dma_bytes // (v.DIM * size.operand), 1),
    block_len_acc=maximum(v.dma_bytes // (v.DIM * v.acc_bytes), 1),
)

# The host can fill the whole table. A loop fetch targets one half at a time.
TABLES = ctrl.PackedTable(entries=FP6_TABLE.entries, beat_bytes=SCALE_WORD_BYTES, count_bits=7, null_disables=False)
FULL_TABLES = TABLES.buffer(tables=v.config.CODEBOOK_TABLES, entry_bits=FP6_TABLE.entry_bits)
HALF_TABLES = replace(TABLES, null_disables=True, address_bits=config.PHYSICAL_BITS).buffer(
    tables=v.config.CODEBOOKS_PER_HALF, entry_bits=FP6_TABLE.entry_bits,
)


class Readout:
    """MVOUT and convolution use the configured scale window. A matrix loop can replace it."""

    store = v.CONFIG_CMD.store
    window = v.CONFIG_SCALE_MEM
    formats = Packing.formats(OUTPUT_MODE.fields)
    configured = Equations(scale_base=window.dram, scale_tiles_i=window.i, scale_tiles_j=window.j)
    scale_walk = Equations(configured, Packing.scales)

    # A stride-only CONFIG preserves the previous format.
    host = Equations(formats, apart=Packing.separate, S=store.byte_stride)
    local = Equations(Equations(formats, S=store.byte_stride), scale_walk)
    direct = Equations(host, scale_walk, paired=negate(v.act_quad), P=(1 + v.paired) * v.S)

    rows = ctrl.InterleavedRows(width=Bytes(v.beat), pitch=Bytes(v.P))
    scales = ctrl.Sideband(
        "requantizer scales", v.scale_base, Bytes(v.walk_bytes), config.SCALE_DMA_BYTES,
        address_bits=config.PHYSICAL_BITS, cursor_reset=window.counter_reset,
    )


class ScaleWindow:
    """An executing managed product replaces the scale window. Other launches keep it."""

    current = Readout.window
    layout = MxGemminiEncoding.ScaleMemory.configure
    group = Equations(G=bits(current.lut_log2_rows, 0, LUT_GROUP_BITS))

    managed = all_of(v.scale_managed, v.executes)
    # The command emitted by a managed product sets the base to zero.
    selected = Equations(
        scale_base=select(managed, 0, current.dram),
        scale_tiles_i=select(managed, layout["i"].truncate(v.I), current.i),
        scale_tiles_j=select(managed, layout["j"].truncate(v.J), current.j),
    )

    load = MxGemminiEncoding.ScaleMemory.load_scales
    port = ctrl.PitchedPlane(load["dram"], load["pitch"], load["rows"], address_bits=config.PHYSICAL_BITS)
    lhs = ctrl.ScalePlane("A scales", v.A_scale, shift=v.narrow_act, when=v.A_scales_loaded)
    rhs = ctrl.ScalePlane("B scales", v.B_scale, shift=v.narrow_type, when=v.scale_managed)


class MatrixLoop(ctrl.Sequencer):
    """Loop bounds count tiles. A and B share K, and each B tile stays across I."""

    command = "LOOP_WS"
    source = "LoopMatmul.scala (gemmini 6ef699ba)"
    domain = ctrl.Matmul(v.I, v.J, v.K, tile=v.DIM, stationary="rhs", offset_limit=OFFSET_LIMIT)
    resident = domain.resident(LOCAL.backing, left_base=v.A_spad, right_end=v.B_spad_end)

    def stages(self) -> tuple[Stage, ...]:
        return (
            self.decode(),
            self.fetch(),
            self.configure_scales(),
            self.domain.issue(self.products, enabled=v.executes),
            self.store(),
        )

    blocks = domain.grouped_along(v.K, elements=sw.scale_block, step=v.T)
    constants = Equations(GEOMETRY, blocks.constants)

    scales_in = blocks.planes(
        ScaleWindow.port, rows=v.scale_rows, beat_bytes=SCALE_WORD_BYTES,
        lhs=ScaleWindow.lhs, rhs=ScaleWindow.rhs,
    )
    active = (*domain.nonempty, negate(v.resadd), negate(v.kmix), negate(v.akmix), v.store_aligned)
    when = all_of(*active, negate(v.layernorm))
    # A table address forces packed indices. The bias loader and both store paths
    # must also agree with the launch before we can use the product.
    product_when = all_of(
        implies(v.A_lut != 0, all_of(v.uselut, v.fmt_a == nums.FP6_LUT.config_code)),
        implies(v.B_lut != 0, all_of(v.uselut, v.fmt_w == nums.FP6_LUT.config_code)),
        implies(v.loads_D, v.bias_width_matches),
        implies(any_of(v.stores_C, v.stores_spad), v.pad_J + v.pair_pad < v.DIM),
    )
    overwrites = ctrl.invalidates(
        (v.CONFIG_SCALE_MEM, all_of(v.executes, v.scale_managed)),
        (v.CONFIG_CMD.norm, all_of(v.stores_C, v.layernorm)),
    )

    def inputs(self) -> ctrl.LoopInputs:
        loop = self.registers
        bounds = loop.bounds
        ab, dc = loop.operands, loop.result
        inputs, outputs = loop.operand_strides, loop.result_stride
        scales, pitches = loop.bind_scales, loop.bind_scale_strides
        books = loop.bind_weight_codebooks
        return self.domain.inputs(
            (bounds.i, bounds.j, bounds.k),
            tails=(bounds.pad_i % v.DIM, bounds.pad_j % v.DIM, bounds.pad_k % v.DIM),
            **self.resident.bind(loop.local.a, loop.local.b),
            A=(ab.a, inputs.a_stride), B=(ab.b, inputs.b_stride),
            C=(dc.c, outputs.c_stride), D=(dc.d, outputs.d_stride),
            A_scale=(scales.a, pitches.a_stride), B_scale=(scales.b, pitches.b_stride),
            A_lut=books.a, B_lut=books.b,
        )

    # MxGeom.W column groups occupy one physical accumulator row.
    fold = maximum(v.DIM, sw.scale_block // 2) // v.DIM
    output = domain.paired(
        rows=v.ipair, columns=v.pair, columns_per_unit=2,
        address_limit=1 << v.addr_bits, fold=fold,
    )

    # A null activation address leaves the resident scale policy unknown.
    control = Equations(
        executes=negate(v.skip_ex),
        scale_managed=v.A_scale != 0,
        A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
        stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
        stores_spad=all_of(negate(v.skip_store), v.spad_only),
        byte_codes=Packing.byte_codes,
        tsplit=all_of(v.reuse_tiled, v.stores_spad, v.ipair, v.byte_codes),
    )

    def decode(self) -> Stage:
        mixed = Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A)
        layout = Equations(
            Packing.pairing,
            self.output.geometry(self.registers.bounds.pad_i),
            Packing.pitches,
            # LdD steps by low_d. MVIN3 transfers the width selected in its own stream.
            bias_width_matches=v.low_d == self.load_port("MVIN3").flag("shrunk"),
            # Even at C = 0 the store controller checks the group before returning idle.
            store_aligned=any_of(v.skip_store, self.fold == 1, self.output.column_groups % self.fold == 0),
            layernorm=any_of(v.activation == 2, v.activation == 4),
        )
        return Stage(equations=Equations(mixed, SKIP.decode(prefix="skip_"), Readout.host, layout, BLOCKS))

    def fetch(self) -> Stage:
        codes = PanelFormat(size.operand, v.block_len)
        sums = PanelFormat(v.acc_bytes, v.block_len_acc)
        lhs  = PackedPanel(v.A, codes)
        rhs  = PackedPanel(v.B, codes)
        bias = PackedPanel(v.D, codes.select(v.low_d, sums))

        MVIN, MVIN2, MVIN3 = self.load_ports("MVIN", "MVIN2", "MVIN3")
        A = lhs.via(MVIN, transpose=v.transpose_a)
        B = rhs.via(MVIN2, transpose=v.transpose_b, trim=False)
        D = bias.via(MVIN3, requires=v.bias_width_matches)

        panels = self.domain.loads(A @ B + D)
        return panels.fetch(
            limit=self.output.address_limit, requires=self.active,
            MX_LOAD_SCALES=self.scales_in.requests,
            MX_LOAD_LUT=(
                HALF_TABLES.request("activation codebooks", v.A_lut, v.act_books, v.lut_bits_a),
                HALF_TABLES.request("weight codebooks", v.B_lut, v.weight_books, v.lut_bits_b),
            ),
        )

    def configure_scales(self) -> Stage:
        return Stage(
            equations=Equations(
                self.control, ScaleWindow.group, Packing.tables(self.blocks.complete),
                self.scales_in.equations, ScaleWindow.selected, Packing.scales,
            ),
            counts=Equations(CONFIG_SCALE_MEM=v.executes * v.scale_managed),
        )

    def store(self) -> Stage:
        # The store footprint has its own guard. Its bounds depend on I and J.
        valid = all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm), v.store_aligned)
        second_beat = all_of(v.stores_C, v.tag_split, v.apart)
        write_scales = all_of(any_of(v.stores_C, v.stores_spad), negate(v.bf16))
        return self.output.store(
            "STORE_CMD", v.C, Readout.rows.port(v.tag_paired, second_beat, when=v.stores_C),
            pitches=(v.C_row_tile, v.C_col_tile), requires=(Readout.store.pool_size == 0,),
            local=("STORE_SPAD_CMD", v.stores_spad, v.tsplit),
            auxiliary=(Readout.scales.write(write_scales),),
            valid=valid,
        )

    # The direct product requires whole tiles already resident in the scratchpad.
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    local_product = all_of(
        *active, v.spad_only, v.skip_A, v.skip_B, v.skip_D, v.executes,
        bounds.pad_i == 0, bounds.pad_j == 0, bounds.pad_k == 0,
    )
    # At DIM 16 the store engine groups four FP8 column tiles into two chunks.
    fp8_group = all_of(v.fmt_w == FP8_SINGLE.config_code, v.I % v.T == 0, v.J % 4 == 0)
    full_groups = all_of(
        v.DIM == 16, *Packing.matching_primary, negate(v.reuse_tiled), negate(v.layernorm),
        any_of(v.fmt_w == nums.FP4_QUAD.config_code, fp8_group),
    )
    # A quad product occupies DIM rows. Four single products share the same space.
    sums = Rows(v.I * v.J * select(v.narrow_type, v.DIM, v.DIM // 4))
    local_rows = (
        *resident.reads(requires=local_product),
        ctrl.RowUse.capacity("accumulator", sums, requires=all_of(local_product, full_groups)),
        domain.write(
            LOCAL.backing, start=Rows(v.c_spad_row), per_tile=Packing.bf16_rows_per_tile,
            when=v.stores_spad, requires=all_of(local_product, full_groups, v.bf16, negate(v.full_c)),
        ),
    )


class ResidentScales:
    """Explicit scales can survive a launch. Managed loads may replace both banks."""

    scales = Readout.window
    no_tables = (v.A_lut == 0, v.B_lut == 0, negate(v.uselut))
    same_window = (v.I == scales.i, v.J == scales.j, v.K == scales.k)
    whole_tiles = (v.pad_I == 0, v.pad_J == 0, v.pad_K == 0)
    # Tiled primary FP8 can mirror its output scales to the other activation half.
    mirror = ctrl.PlaneMirror(
        when=all_of(
            v.stores_spad, v.reuse_tiled, scales.resident, v.shared,
            Packing.output.primary_fp8(negate(v.uselut)),
        ),
        bank=1 - scales.act_half, size=v.I * v.DIM * v.J * v.DIM // sw.scale_block,
    )

    planes = ctrl.PlaneLayout(
        formats=Readout.formats, tags=(v.act_quad, v.weight_quad), reset=(0, 0),
        sizes=(v.scale_rows * v.A_scale_row, v.scale_rows * v.B_scale_row),
        when=all_of(
            *MatrixLoop.active, v.executes, negate(v.scale_managed), v.B_scale == 0, *no_tables,
            v.K % v.T == 0, v.scale_rows == MatrixLoop.blocks.complete, *same_window, *whole_tiles,
        ),
        preserves=all_of(negate(v.scale_managed), any_of(v.bf16, negate(scales.resident))),
        writeback=mirror,
    )


class ConvolutionLoop(ctrl.Sequencer):
    """Reuse each filter group across the pixel raster. Only full blocks send a second beat."""

    command = "LOOP_CONV_WS"
    source = "LoopConv.scala (gemmini 6ef699ba)"
    constants = GEOMETRY
    raster = ctrl.Raster(
        tile=ctrl.SpatialTile(v.batches, v.orows, v.ocols, v.pochs),
        image=(v.out_rows, v.out_cols), pitch=Bytes(v.out_stride),
        pixels=v.DIM, channels=v.DIM,
    )
    filters = ctrl.FilterSweep(
        tile=ctrl.FilterTile(v.krows, v.kcols, v.kchs, v.pochs),
        inner=(v.kernel_dim, v.in_channels, v.weight_stride),
        element=Bytes(size.operand), lanes=v.DIM,
    )
    sweep = ctrl.RasterProduct(
        raster, filters, activation=v.input, weights=v.weights, bias=v.bias, output=v.output,
        address_limit=1 << v.addr_bits, offset_limit=OFFSET_LIMIT,
    )
    when = sweep.nonempty
    overwrites = ctrl.invalidates((v.CONFIG_CMD.load, sweep.configured))

    # LoopConv advances by the unpadded width. ExecuteController interprets
    # the low address bits as lane selectors. A second raster row must
    # therefore start on a tile boundary to prove a distinct accumulator.
    raster_rows = v.batches * v.orows * ceil_div(v.pochs, v.DIM)
    slot_rows = v.config.ACCUMULATOR_ROWS // config.CONV_SLOTS
    product_when = all_of(
        any_of(raster_rows == 1, raster.tail == 0),
        raster_rows * v.ocols <= slot_rows,
    )

    def inputs(self) -> ctrl.LoopInputs:
        loop = self.registers
        image, tile, kernel = loop.image, loop.tile, loop.kernel
        layout, inputs, outputs = loop.strides, loop.inputs, loop.outputs

        return self.sweep.inputs(
            batch_size=image.batch,
            in_rows=image.input_rows, in_cols=kernel.input_cols, in_channels=image.input_channels,
            out_rows=image.output_rows, out_cols=image.output_columns, out_channels=image.output_channels,
            kernel_dim=tile.kernel_size, stride=image.stride, padding=image.padding,
            tile=(tile.batches, layout.output_rows, layout.output_cols, tile.channels),
            reduction=(kernel.kernel_rows, kernel.kernel_cols, kernel.kernel_channels),
            activation=inputs.input, weights=outputs.weights, bias=inputs.bias, output=outputs.output,
            strides={
                "in_stride": layout.input_stride, "weight_stride": layout.weight_stride, "out_stride": layout.output_stride,
            },
        )

    def stages(self) -> tuple[Stage, ...]:
        layout, kernel = self.registers.strides, self.registers.kernel
        window = self.sweep.window(
            stride=v.stride, dilation=layout.kernel_dilation,
            vertical=(kernel.up_pad, kernel.down_pad), horizontal=(kernel.left_pad, kernel.right_pad),
        )
        visits, counts = self.sweep.stationary(
            self.products, taps=(v.pixels_per_row_eff, v.pixels_per_row),
            load=("LOAD2_CMD", v.weight_och_step, v.block_len * v.DIM, v.weight_loads),
            seed=("LOAD3_CMD", v.bias_och_step, v.block_len_acc * v.DIM),
            groups=v.new_weights, products=v.matmuls, remainder=v.last_pixels,
            store="STORE_CMD", configure="CONFIG_CMD",
        )
        geometry = Equations(Readout.direct, window.equations, BLOCKS, visits)
        reads = self.sweep.read(
            window.shape, (v.in_rows, v.in_cols, v.in_stride),
            contiguous=negate(v.downsample), depthwise=v.depthwise, outputs=v.block_len * v.DIM,
            bias_bytes=Bytes(v.acc_bytes), use_bias=negate(v.no_bias),
        )
        writes = self.sweep.write(
            Readout.rows.port(v.paired, v.apart), Readout.scales.write(negate(v.bf16)),
            remainder=v.last_pixels, requires=Readout.store.pool_size == 0,
        )
        return (Stage(equations=geometry, counts=counts, reads=reads, writes=writes),)
