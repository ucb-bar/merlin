"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, ClassVar

from merlin.contracts import formulas
from merlin.contracts.formulas import Formula, all_of, any_of, implies, negate, select
from merlin.contracts.isa import control, issue_rules, operands
from merlin.contracts.isa.blocks import BlockWriter
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.operands import Operand, Tile, Value, assume, lanes, last
from merlin.contracts.isa.rocc import InstructionCatalog
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.isa.row_interface import LocalAddress
from merlin.contracts.programming import Step

from . import config, isa_encoding, nums
from .config import PHYSICAL_BITS, SCALE_BLOCK, SCALE_WORD_BYTES, MxGemminiConfig
from .isa_encoding import FULL_PRECISION, LUT_GROUP_BITS, SKIP, MxGemminiEncoding
from .nums import BF16, E8M0_SCALE, FP4_QUAD, FP6_LUT, FP8_SINGLE

v = formulas.Symbols()


class ScaleWindow:
    """CONFIG_SCALE_MEM persists until a managed product executes. Its implicit base is zero."""

    current = v.CONFIG_SCALE_MEM
    layout = MxGemminiEncoding.ScaleMemory.configure
    load = MxGemminiEncoding.ScaleMemory.load_scales
    shape = current.i, current.j, current.k
    table_shift = formulas.bits(current.lut_log2_rows, 0, LUT_GROUP_BITS)
    preserves = all_of(negate(v.scale_managed), any_of(v.bf16, negate(current.resident)))
    mirror = all_of(v.stores_spad, v.reuse_tiled, current.resident, v.shared, nums.Packing.mirror)

    walk = nums.Packing.scale_walk(current.dram, current.i, current.j)
    managed = all_of(v.scale_managed, v.executes)
    selected = nums.Packing.scale_walk(
        base=select(managed, 0, current.dram),
        rows=select(managed, layout["i"].truncate(v.I), current.i),
        columns=select(managed, layout["j"].truncate(v.J), current.j),
    )


class Transfers:
    """Only unpooled stores to the host have a direct row footprint."""

    lut_words = formulas.ceil_div(config.LUT_TABLES_PER_BANK * nums.FP6_TABLE.table_bytes, config.LUT_WORD_BYTES)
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

    progress = v.skip_stages != SKIP.mask(*SKIP.names)
    flags = Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A, **SKIP.decode(prefix="skip_"))
    executes = negate(flags["skip_ex"])

    store_enabled = negate(v.skip_store)
    issue = Equations(
        executes=negate(v.skip_ex), scale_managed=v.A_scale != 0,
        # A zero activation address leaves the resident scale policy unknown.
        A_scales_loaded=all_of(v.scale_managed, any_of(v.A != 0, formulas.UNKNOWN)),
        stores_C=all_of(v.C != 0, store_enabled, negate(v.spad_only)),
        stores_spad=all_of(store_enabled, v.spad_only),
        **nums.Packing.store, G=ScaleWindow.table_shift,
    )

    # Loads count nonempty products. The output controller checks I and J even if K is zero.
    output = v.I > 0, v.J > 0
    active = *output, v.K > 0, negate(v.resadd), negate(v.kmix), negate(v.akmix), v.store_aligned
    when = all_of(*active, negate(v.layernorm))
    product_when: ClassVar[Formula | None] = all_of(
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
    store = all_of(*output, negate(v.resadd), negate(v.layernorm), v.store_aligned)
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
        self.local = LocalAddress.from_tiles(
            op.tiles.base, row="row", select="is_accumulator", tags=("garbage", "read_full", "accumulate"),
        )
        self.mesh = operands.Registers(1, cfg.dim, cfg.dim, "packed_byte")
        self.command = self.family(op.rocc)

        self.configure(op)
        self.transfers(op, cfg.dim)
        self.products(op, cfg)
        self.command(op.FLUSH, "Flush translation state.")
        self.loop_controllers(op)
        self.command(op.CLKGATE_EN, "Select clock gating.", availability="disabled", requirement="No clock gate.")
        self.scratchpad_commands(op)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(op, cfg)
        self.lookup_tables(op, cfg)
        self.mixed_precision_loop(op, cfg)
        self.control(op)
        self.vector_commands(op, cfg)

    def configure(self, op: MxGemminiEncoding) -> None:
        forms = op.config
        command = self.command.forms(op.CONFIG)

        # ExecuteController fixes A stride at one. ReservationStation uses the encoded stride.
        @command(forms.execute, requirement="Set A stride to one. The mesh ignores relu6_shift and scale.")
        def execute(strides_only: Value, a_stride: Value, c_stride: Value) -> None:
            "A stride update keeps the last full configuration, including the three formats."
            if strides_only:
                operands.update_only(a_stride, c_stride)

        @command(forms.load, bank="stream", requirement="Only Spike scales signed bytes on load.")
        def load(shrunk: Value, pixel_repeats: Value) -> None:
            "Select MVIN, MVIN2 or MVIN3 with stream 0, 1 or 2."
            assume(not shrunk and pixel_repeats <= 1)

        # Without a pool unit, nonzero pool_size selects a different, one-dimensional store.
        @command(forms.store, requirement="MX stores bypass activation and scaling.")
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Set output layout. An all-ones scale retains the previous value."
            assume(not pool_stride and not pool_size)

        command.fields(
            "norm", "Configure normalization statistics.", forms.normalization,
            availability="disabled", requirement="Without a normalizer this payload issues a host store.",
        )

    def transfers(self, op: MxGemminiEncoding, dim: int) -> None:
        command = self.command

        def move_in(host: Host, destination: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            # libgemmini 6ef699ba treats the all-zero scale word as identity.
            # Keep every signed-byte product inside the model's signed 64-bit conversion.
            context = destination.setting
            rows = host.tile(null_is_zero=True)
            plain = context.scale == 0 or context.scale == nums.IDENTITY_SCALE
            if not plain:
                assume(context.scale.low(31) <= 0x5AFFFFFF)
            target = destination.tile(block_stride=context.block_stride)
            target[:] = rows if plain else operands.rescale(rows, context.scale, to="packed_byte", scaler_driver="spike")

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
        mode = last.execute
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        result = Operand("destination", last.preload)

        def multiply(a: Local, b: Local) -> None:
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

        math = nums.MxGemminiMath
        self.modes = (math.single, math.quad, math.indexed) if cfg.mixed_products else (math.single,)
        formats = {p.format.config_code: p for p in self.modes}

        # A and B use the same format. Only indexed FP6 enables lookup. Neither input uses an alternate.
        fields = mode.a_format, mode.b_format, mode.lut, mode.alt_format, mode.weight_alt_xor
        products = {
            (code, code, int(code == FP6_LUT.config_code), 0, 0): issue_rules.ProductMode(product.name)
            for code, product in formats.items()
        }
        self.issue.reductions("COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE", select=fields, cases=products)

        # A loop can convert to any supported format or return the raw accumulator.
        outputs = {**dict.fromkeys(formats), FULL_PRECISION: nums.RAW}
        self.issue.reductions(
            "LOOP_WS", "LOOP_CONV_WS", select=fields, cases=products, readout=(mode.out_format, outputs),
        )

    def loop_controllers(self, op: MxGemminiEncoding) -> None:
        # Addresses and strides persist across launches. On reuse, the slot
        # loses its scale and codebook bindings and its mixed-K selectors.
        mixed = ("alt", "direct_fp6")
        self.matrix = self.sequencer(
            op.matrix, launch=op.matrix.LOOP_WS, slots=2,
            progress=LoopWS.progress,
            clear=(
                op.LOOP_WS_CONFIG_SCALES, op.LOOP_WS_CONFIG_LUTS,
                (op.LOOP_WS_CONFIG_KMIX, mixed), (op.LOOP_WS_CONFIG_KMIX_A, mixed),
                op.LOOP_WS_CONFIG_KMASK,
            ),
        )
        self.panels = self.matrix.settings(*self.matrix.ports)

        conv = op.ConvolutionLoop
        self.convolution = self.sequencer(conv, launch=conv.LOOP_CONV_WS, slots=config.CONV_SLOTS)
        self.issue.emits("LOOP_CONV_WS", "CONFIG.load")
        # LoopConv takes the mode tag from the queue head, even for stores
        # generated by an older launch. Keep operand packing stable until drain.
        self.convolution.hold_until_fence(
            self.step("CONFIG", "execute", strides_only=0), *Transfers.operands, *Transfers.modifiers,
        )

    def scratchpad_commands(self, op: MxGemminiEncoding) -> None:
        @self.command.instruction(op, requirement="Standalone stores are ignored by the MX Spike model.")
        def STORE_SPAD(source: Operand, destination: Local, stride: Value, mx_chunk_id: Value, reuse_tiled: Value) -> None:
            """The BF16 bypass uses the loop's absolute scratchpad row step."""
            assume(source.is_accumulator and source.bf16 and not source.garbage)
            # The high bit selects absolute addressing. The low bits count rows.
            assume(not stride <= 0x7FFFFFFF)
            step = stride.low(31)
            values = Tile("accumulator", source.row, source.rows, source.columns)
            rows = Tile("scratchpad", destination.row, source.rows, stride=step, format="bf16")
            rows[:] = operands.Result(None, values, mx_chunk_id, reuse_tiled, identity="bf16_bypass")

        self.matrix.setting(op.matrix.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.", port="local")

        self.matrix(
            op.matrix.LOOP_WS_CONFIG_SPAD_C, "Consume the selector without updating the loop configuration.",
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
        halves = issue_rules.Acquire(
            setting="config_scale_mem", enabled="managed",
            selectors=("act_half", "weight_half"), resident=("act_in_place", None),
            unsupported=("act_codebooks_in_half", "weight_codebooks_in_half"),
        )
        self.issue.on("MX_LOAD_SCALES", issue_rules.LoadPlane(
            planes=("activation_scales", "weight_scales"), selector="select", base="dram",
            width="row_bytes", start="destination",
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
            assume(books and dram.low(config.LUT_WORD_BYTES.bit_length() - 1) == 0)
            assume(dram + books * nums.FP6_TABLE.table_bytes <= 1 << PHYSICAL_BITS)

        # With tables enabled, format 0 stores and plain SPAD_REQUANT emit four-bit indices.
        command(op.MX_LUT_DISABLE, "Clear LUT mode before writing E4M3 again.")
        self.issue.on("MX_LOAD_LUT", enables="codebook_enabled")
        self.issue.on("MX_LUT_DISABLE", issue_rules.ClearFlag("codebook_enabled"))
        self.lut_updates = self.step("MX_LOAD_LUT", gated=0), self.step("MX_LUT_DISABLE")
        for step in self.lut_updates:
            self.convolution.hold_until_fence(step)

    def mixed_precision_loop(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        loop = self.matrix
        self.scales = loop.latch(
            bind_scales=op.LOOP_WS_CONFIG_SCALES, bind_scale_strides=op.LOOP_WS_CONFIG_SCALE_STRIDES,
        )
        self.luts = loop.latch(bind_weight_codebooks=op.LOOP_WS_CONFIG_LUTS)
        loop.setting(op.LOOP_WS_CONFIG_KMIX, "Alternate B address, stride and FP6 mode.")
        mask = loop.setting(op.LOOP_WS_CONFIG_KMASK, f"One low-precision bit per {SCALE_BLOCK} K elements.")
        self.command(op.MX_SCALE_FMT, "Select scale codecs.", availability="disabled", requirement="Scales use fixed E8M0.")
        loop.setting(op.LOOP_WS_CONFIG_KMIX_A, "Alternate A shares the A stride.")

        launch = Fields(op.matrix.LOOP_WS)
        ports = self.registers("LOOP_WS")
        bounds, luts = ports.bounds, ports.bind_weight_codebooks
        managed = ports.bind_scales.a != 0
        tables = any_of(luts.a != 0, luts.b != 0)
        loop.require(implies(tables, managed) if cfg.codebook_tables else negate(tables))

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
        loads_a = all_of(mixed_a, negate(LoopWS.flags["skip_A"]))
        loop.require(implies(loads_a, all_of(whole_rows, negate(launch.transpose_a))))
        loop.require(implies(mixed_b, formulas.popcount(mask.low64) + formulas.popcount(mask.high64) <= 16))

    def control(self, op: MxGemminiEncoding) -> None:
        self.command(op.QUEUE_FREE, "Return free raw command queue entries in rd.")
        self.command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.")
        self.issue.on("FLUSH", control.TranslationFlush())
        self.issue.on("COUNTER_OP", control.CounterAccess(
            bank="performance", index="counter", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", read="before", after_update_drivers=("spike",),
        ))
        self.issue.on("QUEUE_FREE", control.QueueVacancy("raw_cmd_q"))
        self.issue.unavailable("spike", "MX_SCALE_FMT", "QUEUE_FREE", "CLKGATE_EN")

    def vector_commands(self, codes: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        spad = cfg.scratchpad

        @self.command.instruction(codes)
        def VPU_EXEC(
            src1: Value, src2: Value, dst: Value, rows: Value, op: Value, broadcast: Value,
            row_length: Value, immediate: Value,
        ) -> None:
            "Stream BF16 scratchpad rows in order. A write can precede the final read."
            assume(not broadcast)
            assume(operands.forward_rows(src1, dst, rows, capacity=spad.rows))

            def vector(row: Value) -> Tile:
                return Tile("scratchpad", row, rows=rows, format="bf16")

            a, b, out = vector(src1), vector(src2), vector(dst)

            class Vector:
                ADD  = out.write(a + b)
                SUB  = out.write(a - b)
                MUL  = out.write(a * b)
                MAX  = out.write(lanes("maximum", a, b))
                ADDS = out.write(a + immediate)
                MULS = out.write(a * immediate)

                EXP   = out.write(lanes("exp", a))
                RCP   = out.write(lanes("reciprocal", a))
                RSQRT = out.write(lanes("rsqrt", a))

                RMAX  = out.write(lanes("row_max", a))
                RSUM  = out.write(lanes("row_sum", a))
                RAMAX = out.write(lanes("row_abs_max", a))

            # One physical row per reduction. Fused units and grouped writes need separate routing.
            selected = operands.select_tile(op, isa_encoding.VPU_OPS, Vector, numerics=nums.DIRECT)
            if selected.reads(b):
                assume(operands.forward_rows(src2, dst, rows, capacity=spad.rows))
            if selected in (Vector.RMAX, Vector.RSUM, Vector.RAMAX):
                assume(row_length == 1)

        # The reservation station truncates an exclusive end equal to capacity.
        end = spad.rows
        binary = self["VPU_EXEC"].reads("src2", selector="op")
        last_row = formulas.maximum(v.src1, v.dst) + v.rows == end
        self.issue.isolate("VPU_EXEC", when=any_of(last_row, all_of(binary, v.src2 + v.rows == end)))

        writer = BlockWriter(
            memory="scratchpad", storage=spad, source=BF16, source_format="bf16",
            scale=E8M0_SCALE, scale_format="scale_byte", multiple=config.SCALE_DMA_BYTES, limit=2048,
            mode_flag="codebook_enabled" if cfg.codebook_tables else None,
        )

        @self.command.instruction(codes)
        def SPAD_REQUANT(
            src: Value, dst: Value, scale_dram: Value, m: Value, n: Value, tiled: Value,
            fp4: Value, fp6: Value, lut: Value, alt: Value, resident: Value, lut_log2_rows: Value,
        ) -> None:
            "Convert BF16 to block-scaled codes. Adjacent rows share packed bytes. FP6 lookup reads the live LUT flag."
            assume(not alt)
            if not cfg.mixed_products:
                assume(not fp4 and not lut and not fp6)

            table = None
            if lut:
                assume(fp6 and not fp4)
                book = last.mx_load_lut[2]
                table = {"base": book.dram, "count": book.books, "bits": book.entry_bits, "log_rows": lut_log2_rows}
                encoding, codec = FP6_LUT, "e3m2_index"
            else:
                assume(not fp6)
                encoding, codec = (FP4_QUAD, "e2m1_via_e3m1") if fp4 else (FP8_SINGLE, "e4m3fn")

            writer.write(
                src, dst, scale_dram, shape=(m, n), encoding=encoding, codec=codec, table=table,
                code_format="operand" if encoding.elements_per_byte == 1 else "packed_byte",
                tile=cfg.dim if tiled else None, mirror="activation_scales" if resident else None,
            )

        packing = select(any_of(v.fp4, v.lut), 2, 1)
        tile = spad.row_bytes * packing
        rows = select(v.tiled, formulas.ceil_div(v.m, tile) * tile, v.m)
        read_end = v.src + v.m * v.n // spad.lanes(BF16.bits)
        write_end = v.dst + rows * v.n // tile
        self.issue.isolate("SPAD_REQUANT", when=any_of(read_end == end, write_end == end))


def block_dot(lhs: Tile, rhs: Tile, *, scales: tuple[Value, Value, Value]) -> operands.Result:
    """The current output tile selects the scale row and column. PRELOAD supplies K."""
    return operands.Result(None, lhs, rhs, *scales, identity="block_scaled_product")


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, *, null_is_zero: bool = False) -> Tile:
        return Tile("host", self.address, stride=self.setting.byte_stride, null_is_zero=null_is_zero)


class Local(Operand):
    """Rows of the scratchpad, named by a local address."""

    def tile(self, *, block_stride: Value | None = None) -> Tile:
        assume(not self.is_accumulator)
        return Tile("scratchpad", self.row, self.rows, self.columns, block_stride=block_stride)


CATALOG = MxGemminiISA(config.CONFIG)
STATE = {"mesh": CATALOG.mesh}
ISA = CATALOG.build()
UNRESOLVED = (
    "Loop slots describe configuration lifetimes. Internal command effects and optional-feature legality are not bound to public executable equations.",
)
