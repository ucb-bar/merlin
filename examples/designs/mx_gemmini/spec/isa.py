"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, Unpack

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
    popcount,
    select,
)
from merlin.contracts.isa.blocks import BlockWriter
from merlin.contracts.isa.control import CounterAccess, QueueVacancy, TranslationFlush
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.issue_rules import Acquire, ClearFlag, LoadPlane, ProductMode
from merlin.contracts.isa.operands import (
    HostOptions,
    Operand,
    Registers,
    Result,
    Tile,
    TileOptions,
    Value,
    assume,
    forward_rows,
    last,
    record,
    rescale,
    select_tile,
    update_only,
)
from merlin.contracts.isa.rocc import InstructionCatalog
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.isa.row_interface import LocalAddress
from merlin.contracts.numerics.blocks import PackedFormat
from merlin.contracts.programming import Step
from merlin.contracts.views import Record

from . import nums
from .config import (
    CONFIG,
    CONV_SLOTS,
    PHYSICAL_BITS,
    SCALE_BLOCK,
    SCALE_DMA_BYTES,
    SCALE_WORD_BYTES,
    MxGemminiConfig,
)
from .isa_encoding import (
    FULL_PRECISION,
    LUT_GROUP_BITS,
    SKIP,
    VPU_OPS,
    MxGemminiEncoding,
)
from .nums import BF16, E8M0_SCALE, FP4_QUAD, FP6_LUT, FP8_SINGLE


class ScaleWindow:
    """CONFIG_SCALE_MEM persists until a managed product executes. Its implicit base is zero."""

    v = Symbols()
    current = v.CONFIG_SCALE_MEM
    layout = MxGemminiEncoding.ScaleMemory.configure
    load = MxGemminiEncoding.ScaleMemory.load_scales
    shape = current.i, current.j, current.k
    group = Equations(G=bits(current.lut_log2_rows, 0, LUT_GROUP_BITS))
    configured = Equations(scale_base=current.dram, scale_tiles_i=current.i, scale_tiles_j=current.j)

    walk = Equations(configured, nums.Packing.scales)
    preserves = all_of(negate(v.scale_managed), any_of(v.bf16, negate(current.resident)))
    mirror = all_of(v.stores_spad, v.reuse_tiled, current.resident, v.shared, nums.Packing.mirror)
    managed = all_of(v.scale_managed, v.executes)
    replacement = Equations(
        scale_base=select(managed, 0, current.dram),
        scale_tiles_i=select(managed, layout["i"].truncate(v.I), current.i),
        scale_tiles_j=select(managed, layout["j"].truncate(v.J), current.j),
    )
    selected = Equations(replacement, nums.Packing.scales)


class Transfers:
    """Only unpooled stores to the host have a direct row footprint."""

    v = Symbols()
    operands = ("a_format", "b_format")
    modifiers = ("lut", "alt_format", "weight_alt_xor")
    port = v.CONFIG_CMD.store
    unpooled = port.pool_size == 0
    local = all_of(negate(v.source_is_accumulator), negate(v.source_garbage), port.pool_stride == 0, unpooled)
    load = negate(v.destination_is_accumulator), negate(v.destination_accumulate), negate(v.destination_garbage)
    bypass = v.bf16, negate(v.full_c)
    direct = dict.fromkeys((*modifiers, *operands, "transpose_a", "transpose_b"), 0)


class LoopWS:
    """State sampled by the matrix controller. A managed launch can overwrite scale and normalization state."""

    v = Symbols()
    skip = SKIP.decode()
    progress = v.skip_stages != SKIP.mask(*SKIP.names)
    executes = negate(skip["ex"])
    flags = Equations(
        Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A),
        SKIP.decode(prefix="skip_"),
    )

    @staticmethod
    def managed(activation_scale: Formula) -> Formula:
        return activation_scale != 0

    # A zero activation address leaves the resident scale policy unknown.
    enables = Equations(
        executes=negate(v.skip_ex), scale_managed=managed(v.A_scale),
        A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, UNKNOWN)),
        stores_C=all_of(v.C != 0, negate(v.skip_store), negate(v.spad_only)),
        stores_spad=all_of(negate(v.skip_store), v.spad_only),
    )
    issue = Equations(enables, nums.Packing.store, ScaleWindow.group)

    # Loads count nonempty products. The output controller checks I and J even if K is zero.
    active = v.I > 0, v.J > 0, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix), v.store_aligned
    launch = all_of(*active, negate(v.layernorm))
    valid = all_of(
        *nums.Packing.tables_valid, implies(v.loads_D, v.bias_width_matches),
        implies(any_of(v.stores_C, v.stores_spad), v.pad_J + v.pair_pad < v.DIM),
    )
    updates = (
        (ScaleWindow.current, all_of(v.executes, v.scale_managed)),
        (v.CONFIG_CMD.norm, all_of(v.stores_C, v.layernorm)),
    )
    counts = Equations(CONFIG_SCALE_MEM=v.executes * v.scale_managed)
    reuse = *active, v.executes, negate(v.scale_managed), v.B_scale == 0, *nums.Packing.no_tables
    layernorm = any_of(v.activation == 2, v.activation == 4)
    store = all_of(v.I > 0, v.J > 0, negate(v.resadd), negate(v.layernorm), v.store_aligned)
    # The direct interface bypasses all three host loaders and allows only whole resident panels.
    skip_loaders = SKIP.mask("A", "B", "D")
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    local = all_of(
        *active, v.spad_only, v.skip_A, v.skip_B, v.skip_D, v.executes,
        bounds.pad_i == 0, bounds.pad_j == 0, bounds.pad_k == 0,
    )


class MxGemminiISA(InstructionCatalog):
    """Gemmini command families and MX extensions in the native catalog order."""

    padding = Padding()

    def __init__(self, cfg: MxGemminiConfig) -> None:
        op = MxGemminiEncoding(cfg)
        self.configuration = cfg
        super().__init__(encoding=op)
        self.local = LocalAddress.tagged(
            "row", "is_accumulator",
            row=(1 << cfg.row_bits) - 1, garbage=1, read_full=1, accumulate=1, is_accumulator=1,
        )
        self.mesh = Registers(1, cfg.dim, cfg.dim, "packed_byte")
        self.command = self.family(op.rocc)

        self.configure(op)
        self.transfers(op, cfg.dim)
        self.products(op, cfg)
        self.command(op.FLUSH, "Flush translation state.")
        self.matrix_loop(op)
        self.convolution_loop(op)
        self.command(op.CLKGATE_EN, "Select clock gating.", availability="disabled", requirement="No clock gate.")
        self.scratchpad_commands(op)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(op, cfg)
        self.lookup_tables(op, cfg)
        self.mixed_precision_loop(op, cfg)
        self.control(op)
        self.vector_commands(op, cfg)
        self.vector_interlocks(cfg)
        self.control_effects()

    def configure(self, op: MxGemminiEncoding) -> None:
        config = op.config
        command = self.command.forms(op.CONFIG)

        # ExecuteController fixes A stride at one. ReservationStation uses the encoded stride.
        @command(config.execute, requirement="Set A stride to one. The mesh ignores relu6_shift and scale.")
        def execute(strides_only: Value, a_stride: Value, c_stride: Value) -> None:
            "A stride update keeps the last full configuration, including the three formats."
            if strides_only:
                update_only(a_stride, c_stride)

        @command(config.load, bank="stream", requirement="Only Spike scales signed bytes on load.")
        def load(shrunk: Value, pixel_repeats: Value) -> None:
            "Select MVIN, MVIN2 or MVIN3 with stream 0, 1 or 2."
            assume(not shrunk and pixel_repeats <= 1)

        # Without a pool unit, nonzero pool_size selects a different, one-dimensional store.
        @command(config.store, requirement="MX stores bypass activation and scaling.")
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Set output layout. An all-ones scale retains the previous value."
            assume(not pool_stride and not pool_size)

        command.fields(
            "norm", "Configure normalization statistics.", config.normalization,
            availability="disabled", requirement="Without a normalizer this payload issues a host store.",
        )

    def transfers(self, op: MxGemminiEncoding, dim: int) -> None:
        command = self.command

        def move_in(host: Host, destination: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            # libgemmini 6ef699ba treats the all-zero scale word as identity.
            # Keep every signed-byte product inside the model's signed 64-bit conversion.
            scale = destination.setting.scale
            if scale == 0 or scale == nums.IDENTITY_SCALE:
                destination[:] = host
            else:
                assume(scale.low(31) <= 0x5AFFFFFF)
                destination[:] = rescale(host, scale, to="packed_byte", scaler_driver="spike")

        # MVOUT precedes the third load in this decoder.
        command(op.MVIN2, move_in, setting=last.load[1])
        command(op.MVIN,  move_in, setting=last.load[0])

        @command.instruction(op)
        def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            assume(source.columns <= dim)  # how a wider store continues has not been compared with the RTL
            host[:] = source

        command(op.MVIN3, move_in, setting=last.load[2])

    def products(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        """Preload names a weight tile, scale indices and a destination. The next product consumes them."""
        command = self.command
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        result = Operand("destination", last.preload)

        def multiply(a: Local, b: Local) -> None:
            mode = last.execute
            assume(self.local.absent(b) and result.is_accumulator and not result.garbage)
            assume(not mode.transpose_a and not mode.transpose_b)
            sums = Tile(
                "accumulator", result.row, result.rows, result.columns,
                stride=mode.c_stride, accumulate=result.accumulate,
            )
            scales = result.tile_i, result.tile_j, weights.tile_k
            sums[:] = block_dot(a.tile(), mesh, scales=scales)

        @command.instruction(op)
        def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
            "Replace the resident weights, then issue a block-scaled product."
            mesh[:] = weights.tile()
            multiply(a, b)

        @command.instruction(op)
        def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
            "Use the resident weights with the new activation and scale indices."
            assume(self.local.absent(weights))
            multiply(a, b)

        @command.instruction(op, then=(op.COMPUTE_PRELOADED, op.COMPUTE_ACCUMULATE))
        def PRELOAD() -> None:
            "Latch the source and destination descriptors for the next product."

        self.product_modes(cfg)

    def matrix_loop(self, op: MxGemminiEncoding) -> None:
        # Addresses and strides persist across launches. On reuse, the slot
        # loses its scale and codebook bindings and its mixed-K selectors.
        mixed = ("alt", "direct_fp6")
        self.matrix = self.sequencer(
            launch=op.LOOP_WS, slots=2,
            progress=LoopWS.progress,
            clear=(
                op.LOOP_WS_CONFIG_SCALES, op.LOOP_WS_CONFIG_LUTS,
                (op.LOOP_WS_CONFIG_KMIX, mixed), (op.LOOP_WS_CONFIG_KMIX_A, mixed),
                op.LOOP_WS_CONFIG_KMASK,
            ),
            bounds=op.LOOP_WS_CONFIG_BOUNDS,
            operands=op.LOOP_WS_CONFIG_ADDRS_AB,
            result=op.LOOP_WS_CONFIG_ADDRS_DC,
            operand_strides=op.LOOP_WS_CONFIG_STRIDES_AB,
            result_stride=op.LOOP_WS_CONFIG_STRIDES_DC,
        )
        self.panels = self.matrix.settings(*self.matrix.ports)

    def convolution_loop(self, op: MxGemminiEncoding) -> None:
        self.convolution = self.sequencer(
            launch=op.LOOP_CONV_WS, slots=CONV_SLOTS,
            image=op.LOOP_CONV_WS_CONFIG_1,
            tile=op.LOOP_CONV_WS_CONFIG_2,
            kernel=op.LOOP_CONV_WS_CONFIG_3,
            strides=op.LOOP_CONV_WS_CONFIG_4,
            outputs=op.LOOP_CONV_WS_CONFIG_5,
            inputs=op.LOOP_CONV_WS_CONFIG_6,
        )
        # LoopConv takes the mode tag from the queue head, even for stores
        # generated by an older launch. Keep operand packing stable until drain.
        self.convolution.hold_until_fence(
            self.step("CONFIG", "execute", strides_only=0), *Transfers.operands, *Transfers.modifiers,
        )

    def scratchpad_commands(self, op: MxGemminiEncoding) -> None:
        command = self.command

        @command.instruction(op, requirement="Standalone stores are ignored by the MX Spike model.")
        def STORE_SPAD(source: Operand, destination: Local, stride: Value, mx_chunk_id: Value, reuse_tiled: Value) -> None:
            """The BF16 bypass uses the loop's absolute scratchpad row step."""
            assume(source.is_accumulator and source.bf16 and not source.garbage)
            # The high bit selects absolute addressing. The low bits count rows.
            assume(not stride <= 0x7FFFFFFF)
            step = stride.low(31)
            values = Tile("accumulator", source.row, source.rows, source.columns)
            rows = Tile("scratchpad", destination.row, source.rows, stride=step, format="bf16")
            rows[:] = Result(None, values, mx_chunk_id, reuse_tiled, identity="bf16_bypass")

        self.matrix.setting(op.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.", port="local")

        self.matrix(
            op.LOOP_WS_CONFIG_SPAD_C, "Consume the selector without updating the loop configuration.",
            availability="reserved", requirement="The selected loop controller has no payload for this selector.",
        )

    # MX extensions to the tile and loop instructions.
    def scale_memory(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command
        command.setting(
            op.CONFIG_SCALE_MEM, "Select scale windows, tile bounds and LUT granularity.",
            # LOOP_WS writes rs2[24:19]. A managed window waits for the adjacent gated loads.
            requirement="Clear rs2[24:19] outside LOOP_WS. Keep managed loads next to their configuration.",
        )
        command(
            op.MX_LOAD_SCALES,
            "Load activation (0) or weight (1) scales. Destination bit 12 picks the half.",
            requirement=f"Align addresses, pitch and row width to {SCALE_WORD_BYTES} bytes. Zero rows means one.",
        )
        halves = Acquire(
            setting="config_scale_mem", enabled="managed", wait="wait",
            selectors=("act_half", "weight_half"), resident=("act_in_place", None),
            unsupported=("act_codebooks_in_half", "weight_codebooks_in_half"),
        )
        self.issue.on("MX_LOAD_SCALES", LoadPlane(
            planes=("activation_scales", "weight_scales"), selector="select", base="dram",
            width="row_bytes", pitch="pitch", rows="rows", start="destination", gated="gated",
            address_bits=PHYSICAL_BITS, alignment=SCALE_WORD_BYTES,
            capacity=2 * cfg.scale_elements_per_half, banks=2, acquire=halves,
        ))
        command(
            op.MX_READ_SMEM, "Drain BF16 values to host memory.",
            availability="disabled", requirement="The pinned RTL neither names nor decodes funct 28.",
        )

    def lookup_tables(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command
        self.lut_updates: tuple[Step, ...] = ()
        if not cfg.codebook_tables:
            reason = "This mesh has no lookup tables."
            command(op.MX_LOAD_LUT, "Load lookup tables.", availability="disabled", requirement=reason)
            command(op.MX_LUT_DISABLE, "Disable lookup tables.", availability="disabled", requirement=reason)
            return

        # A loop can load a gated half of bank 0 or 1. Direct loads replace a whole bank.
        @command.instruction(op, bank="bank", requirement="Direct loads use full banks without gating.")
        def MX_LOAD_LUT(dram: Value, books: Value, entry_bits: Value, half_mode: Value, gated: Value) -> None:
            "Load packed tables from a word boundary. Only the loop treats address zero as absent."
            assume(not half_mode and not gated and entry_bits == FP6_LUT.operand.bits)
            assume(books and dram.low(3) == 0)
            assume(dram + books * nums.FP6_TABLE.table_bytes <= 1 << PHYSICAL_BITS)

        # With tables enabled, format 0 stores and plain SPAD_REQUANT emit four-bit indices.
        command(op.MX_LUT_DISABLE, "Clear LUT mode before writing E4M3 again.")
        self.issue.on("MX_LOAD_LUT", enables="codebook_enabled")
        self.issue.on("MX_LUT_DISABLE", ClearFlag("codebook_enabled"))
        self.lut_updates = self.step("MX_LOAD_LUT", gated=0), self.step("MX_LUT_DISABLE")
        for step in self.lut_updates:
            self.convolution.hold_until_fence(step)

    def mixed_precision_loop(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        loop = self.matrix
        scales = loop.setting(op.LOOP_WS_CONFIG_SCALES, port="bind_scales")
        loop.setting(op.LOOP_WS_CONFIG_SCALE_STRIDES, port="bind_scale_strides")
        luts = loop.setting(op.LOOP_WS_CONFIG_LUTS, port="bind_weight_codebooks")
        self.scales = loop.settings("bind_scales", "bind_scale_strides")
        self.luts = loop.settings("bind_weight_codebooks")

        managed = LoopWS.managed(scales.a)
        tables = any_of(luts.a != 0, luts.b != 0)
        loop.require(implies(tables, managed) if cfg.codebook_tables else negate(tables))

        loop.setting(op.LOOP_WS_CONFIG_KMIX, "Alternate B address, stride and FP6 mode.")
        mask = loop.setting(op.LOOP_WS_CONFIG_KMASK, f"One low-precision bit per {SCALE_BLOCK} K elements.")
        self.command(op.MX_SCALE_FMT, "Select scale codecs.", availability="disabled", requirement="Scales use fixed E8M0.")
        loop.setting(op.LOOP_WS_CONFIG_KMIX_A, "Alternate A shares the A stride.")

        launch = Fields(op.LOOP_WS)
        bounds = self.registers("LOOP_WS").bounds
        execute = LoopWS.executes
        loop.require(implies(execute, negate(all_of(launch.transpose_a, launch.transpose_b))))

        # Scale DMA runs even when the product is skipped. Only a product issues CONFIG_SCALE_MEM.
        rows = bounds.k // (SCALE_BLOCK // cfg.dim)
        loop.require(implies(managed, ScaleWindow.load["rows"].fits(rows)))
        window = ScaleWindow.layout
        fits = all_of(window["i"].fits(bounds.i), window["j"].fits(bounds.j), window["k"].fits(bounds.k))
        loop.require(implies(all_of(managed, execute, negate(launch.resadd)), fits))

        mixed_a = loop.configured(op.LOOP_WS_CONFIG_KMIX_A)
        mixed_b = loop.configured(op.LOOP_WS_CONFIG_KMIX)
        if cfg.dim < 16 or not cfg.mixed_products:
            loop.require(negate(any_of(mixed_a, mixed_b)))
            return

        # LdA receives only the low padding bits. The B table index counts the entire K mask.
        whole_rows = bounds.pad_i % cfg.dim == 0
        loop.require(implies(mixed_a, managed))
        loop.require(implies(all_of(mixed_a, negate(LoopWS.skip["A"])), all_of(whole_rows, negate(launch.transpose_a))))
        loop.require(implies(mixed_b, popcount(mask.low64) + popcount(mask.high64) <= 16))

    def control(self, op: MxGemminiEncoding) -> None:
        command = self.command
        command(op.QUEUE_FREE, "Return free raw command queue entries in rd.")
        command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.")

    def vector_commands(self, codes: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command

        @command.instruction(codes)
        def VPU_EXEC(src1: Value, dst: Value, rows: Value, op: Value, broadcast: Value, immediate: Value) -> None:
            "Apply a BF16 scalar in ascending row order. A write can land before the final read."
            assume(not broadcast)
            assume(forward_rows(src1, dst, rows, capacity=cfg.scratchpad.rows))

            def vector(row: Value) -> Tile:
                return Tile("scratchpad", row, rows=rows, format="bf16")

            src, out = vector(src1), vector(dst)

            class Vector:
                ADDS = out.write(src + immediate, "Add one BF16 scalar to every lane.")
                MULS = out.write(src * immediate, "Multiply every lane by one BF16 scalar.")

            select_tile(op, VPU_OPS, Vector, numerics=nums.DIRECT)

        writer = BlockWriter(
            memory="scratchpad", storage=cfg.scratchpad, source=BF16, source_format="bf16",
            scale=E8M0_SCALE, scale_format="scale_byte", multiple=SCALE_DMA_BYTES, limit=2048,
            mode_flag="codebook_enabled" if cfg.codebook_tables else None,
        )

        @command.instruction(codes)
        def SPAD_REQUANT(
            src: Value, dst: Value, scale_dram: Value, m: Value, n: Value, tiled: Value,
            fp4: Value, fp6: Value, lut: Value, alt: Value, resident: Value, lut_log2_rows: Value,
        ) -> None:
            "Convert BF16 to block-scaled codes. Adjacent rows share packed bytes. FP6 lookup reads the live LUT flag."
            assume(not alt)
            if not cfg.mixed_products:
                assume(not fp4 and not lut and not fp6)
            encoding, codec, table = quantizer(fp4, fp6, lut, lut_log2_rows)
            writer.write(
                src, dst, scale_dram, shape=(m, n), encoding=encoding, codec=codec, table=table,
                code_format="operand" if encoding.elements_per_byte == 1 else "packed_byte",
                tile=cfg.dim if tiled else None, mirror="activation_scales" if resident else None,
            )

    def vector_interlocks(self, cfg: MxGemminiConfig) -> None:
        """ReservationStation.spRange truncates the exclusive end but flags only sums above capacity."""
        v = Symbols()
        end = cfg.scratchpad.rows
        self.issue.isolate("VPU_EXEC", when=maximum(v.src1, v.dst) + v.rows == end)

        width = cfg.scratchpad.row_bytes
        packing = select(any_of(v.fp4, v.lut), 2, 1)
        tile = width * packing
        rows = select(v.tiled, ceil_div(v.m, tile) * tile, v.m)
        read_end = v.src + v.m * v.n // cfg.scratchpad.lanes(BF16.bits)
        write_end = v.dst + rows * v.n // (width * packing)
        self.issue.isolate("SPAD_REQUANT", when=any_of(read_end == end, write_end == end))

    def product_modes(self, cfg: MxGemminiConfig) -> None:
        mode = last.execute
        math = nums.MxGemminiMath
        self.modes = (math.single, math.quad, math.indexed) if cfg.mixed_products else (math.single,)
        fields = mode.a_format, mode.b_format, mode.lut, mode.alt_format, mode.weight_alt_xor
        products = {}
        for product in self.modes:
            code = product.format.config_code
            lookup = int(product.format.native is not None)
            products[code, code, lookup, 0, 0] = product.name
        outputs = (*(p.format.config_code for p in self.modes), FULL_PRECISION)
        self.issue.reductions(
            "COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE", select=fields,
            cases={bits: ProductMode(product) for bits, product in products.items()},
        )
        # Only the full-width path bypasses output requantization.
        self.issue.reductions(
            "LOOP_WS", "LOOP_CONV_WS", select=(*fields, mode.out_format),
            cases={(*bits, out): ProductMode(product, nums.RAW if out == FULL_PRECISION else None)
                   for bits, product in products.items() for out in outputs},
        )
        # The three counted setup issues configure bias, input and weight DMA.
        self.issue.emits("LOOP_CONV_WS", "CONFIG.load")

    def control_effects(self) -> None:
        self.issue.on("FLUSH", TranslationFlush(skip="skip"))
        self.issue.on("COUNTER_OP", CounterAccess(
            bank="performance", index="counter", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", configure="configure", event="event", external="external",
            read="before", after_update_drivers=("spike",),
        ))
        self.issue.on("QUEUE_FREE", QueueVacancy("raw_cmd_q"))
        self.issue.unavailable("spike", "MX_SCALE_FMT", "QUEUE_FREE", "CLKGATE_EN")


def block_dot(lhs: Tile, rhs: Tile, *, scales: tuple[Value, Value, Value]) -> Result:
    """The current output tile selects the scale row and column. PRELOAD supplies K."""
    return Result(None, lhs, rhs, *scales, identity="block_scaled_product")


def quantizer(fp4: Value, fp6: Value, lut: Value, log_rows: Value) -> tuple[PackedFormat, str, Record | None]:
    """Only FP6 reads the codebook latched by MX_LOAD_LUT."""
    if lut:
        assume(fp6 and not fp4)
        book = last.mx_load_lut[2]
        table = {"base": book.dram, "count": book.books, "bits": book.entry_bits, "log_rows": log_rows}
        return FP6_LUT, "e3m2_index", table

    assume(not fp6)
    if fp4:
        return FP4_QUAD, "e2m1_via_e3m1", None
    return FP8_SINGLE, "e4m3fn", None


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, **reads: Unpack[HostOptions]) -> Tile:
        return Tile("host", self.address, stride=self.setting.byte_stride, **reads)

    def read(self) -> Tile:
        return self.tile(null_is_zero=True)


class Local(Operand):
    """Rows of the scratchpad, named by a local address."""

    def tile(self, **layout: Unpack[TileOptions]) -> Tile:
        assume(not self.is_accumulator)
        return Tile("scratchpad", self.row, self.rows, self.columns, **layout)

    def write(self, value: Operand | Tile | Result) -> None:
        self.tile(block_stride=self.setting.block_stride)[:] = value


CATALOG = MxGemminiISA(CONFIG)
STATE = record({"mesh": CATALOG.mesh})
ISA = CATALOG.build()
UNRESOLVED = (
    "Loop slots describe configuration lifetimes. Internal command effects and optional-feature legality are not bound to public executable equations.",
)
