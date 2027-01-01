"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, ClassVar

from merlin.contracts import formulas
from merlin.contracts.formulas import Formula, all_of, implies, select
from merlin.contracts.isa import control, issue_rules, operands
from merlin.contracts.isa.blocks import BlockWriter
from merlin.contracts.isa.equations import Equations
from merlin.contracts.isa.issue_rules import disabled
from merlin.contracts.isa.operands import Payload, Tile, Value, assume, last, own
from merlin.contracts.isa.rocc import InstructionCatalog, RoCC, family
from merlin.contracts.programming import Step

from . import config, isa_encoding, nums
from .config import PHYSICAL_BITS, SCALE_BLOCK, SCALE_WORD_BYTES, MxGemminiConfig
from .isa_encoding import FULL_PRECISION, LUT_GROUP_BITS, SKIP, encoding
from .nums import BF16, FP6_LUT

ops = nums.VPU.ops
v, flag = formulas.Symbols(), formulas.Symbols(flags=True)


class ScaleWindow:
    """CONFIG_SCALE_MEM persists until a managed product executes. Its implicit base is zero."""

    current = v.CONFIG_SCALE_MEM
    layout = isa_encoding.SCALE_WINDOW
    load = isa_encoding.SCALE_LOAD
    shape = current.i, current.j, current.k
    table_shift = current.lut_log2_rows.low(LUT_GROUP_BITS)
    preserves = ~flag.scale_managed & (flag.bf16 | ~flag.CONFIG_SCALE_MEM.resident)
    mirror = flag.stores_spad & flag.reuse_tiled & flag.CONFIG_SCALE_MEM.resident & flag.shared & nums.Packing.mirror

    walk = nums.Packing.scale_walk(current.dram, current.i, current.j)
    managed = flag.scale_managed & flag.executes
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
    settings = v.CONFIG_CMD
    port = settings.store
    unpooled = port.pool_size == 0
    local = ~flag.source_is_accumulator & ~flag.source_garbage & (port.pool_stride == 0) & unpooled
    load = ~flag.destination_is_accumulator, ~flag.destination_accumulate, ~flag.destination_garbage
    bypass = v.bf16, ~flag.full_c
    direct = dict.fromkeys((*modifiers, *operands, "transpose_a", "transpose_b"), 0)


class LoopWS:
    """State sampled by the matrix controller. A managed launch can overwrite scale and normalization state."""

    progress = v.skip_stages != SKIP.mask(*SKIP.names)
    flags = Equations(kmix=v.LOOP_WS_CONFIG_KMIX, akmix=v.LOOP_WS_CONFIG_KMIX_A, **SKIP.decode(prefix="skip_"))
    executes = ~SKIP["ex"]

    store_enabled = ~flag.skip_store
    routing = Equations(
        executes=~flag.skip_ex, scale_managed=v.A_scale != 0,
        # A zero activation address leaves the resident scale policy unknown.
        A_scales_loaded=flag.scale_managed & ((v.A != 0) | formulas.UNKNOWN),
        stores_C=(v.C != 0) & store_enabled & ~flag.spad_only,
        stores_spad=store_enabled & flag.spad_only,
        **nums.Packing.store, G=ScaleWindow.table_shift,
    )

    # Loads count nonempty products. The output controller checks I and J even if K is zero.
    output = v.I > 0, v.J > 0
    active = *output, v.K > 0, ~flag.resadd, ~flag.kmix, ~flag.akmix, v.store_aligned
    when = all_of(*active, ~flag.layernorm)
    product_when: ClassVar[Formula | None] = all_of(
        *nums.Packing.tables_valid, implies(v.loads_D, v.bias_width_matches),
        implies(flag.stores_C | flag.stores_spad, v.pad_J + v.pair_pad < v.DIM),
    )
    updates = (
        (ScaleWindow.current, flag.executes & flag.scale_managed),
        (Transfers.settings.norm, flag.stores_C & flag.layernorm),
    )
    reuse = *active, v.executes, ~flag.scale_managed, v.B_scale == 0, *nums.Packing.no_tables
    layernorm = (v.activation == 2) | (v.activation == 4)
    store = all_of(*output, ~flag.resadd, ~flag.layernorm, v.store_aligned)
    # The direct interface bypasses all three host loaders and allows only whole resident panels.
    # A transposed launch has the same footprint, but only the untransposed one is a resident product.
    loaders = "A", "B", "D"
    resident_launch: ClassVar[dict[str, int]] = {
        "skip_stages": SKIP.mask(*loaders), "spad_only": 1,
        "transpose_a": 0, "transpose_b": 0, "full_c": 0, "resadd": 0,
    }
    bounds = v.LOOP_WS_CONFIG_BOUNDS
    local = all_of(
        *active, v.spad_only, *(getattr(v, "skip_" + panel) for panel in loaders), v.executes,
        bounds.pad_i == 0, bounds.pad_j == 0, bounds.pad_k == 0,
    )


def vector(row: Value) -> Tile:
    return Tile("scratchpad", row, rows=own.rows, format="bf16")


lhs, rhs, dst = vector(own.src1), vector(own.src2), vector(own.dst)
immediate = own.immediate


class MxGemminiISA(InstructionCatalog, encoding=encoding):
    """Gemmini command families and MX extensions in the native catalog order."""

    configuration: MxGemminiConfig = config.CONFIG

    CLKGATE_EN = disabled("No clock gate.", effect="Select clock gating.")
    MX_SCALE_FMT = disabled("Scales use fixed E8M0.", effect="Select scale codecs.")
    MX_READ_SMEM = disabled("The pinned RTL neither names nor decodes funct 28.", effect="Drain BF16 values to host memory.")

    class CONFIG(Payload):
        # ExecuteController fixes A stride at one. ReservationStation uses the encoded stride.
        @operands.form(requirement="Set A stride to one. The mesh ignores relu6_shift and scale.")
        def execute(cmd: Payload) -> None:
            "A stride update keeps the last full configuration, including the three formats."
            if cmd.strides_only:
                operands.update_only(cmd.a_stride, cmd.c_stride)

        @operands.form(bank="stream", requirement="Only Spike scales signed bytes on load.")
        def load(cmd: Payload) -> None:
            "Select MVIN, MVIN2 or MVIN3 with stream 0, 1 or 2."
            assume(not cmd.shrunk)
            assume(cmd.pixel_repeats <= 1)

        # Without a pool unit, nonzero pool_size selects a different, one-dimensional store.
        @operands.form(requirement="MX stores bypass activation and scaling.")
        def store(cmd: Payload) -> None:
            "Set output layout. An all-ones scale retains the previous value."
            assume(not cmd.pool_stride and not cmd.pool_size)

        norm = disabled("Without a normalizer this payload issues a host store.", effect="Configure normalization statistics.")

    @family
    def transfers(self, op: RoCC) -> None:
        command = self.command

        @command.variants(op.MVIN, op.MVIN2, op.MVIN3, bank=last.load)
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

        @command.instruction()
        def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            assume(source.columns <= self.configuration.dim)  # how a wider store continues has not been compared with the RTL
            host[:] = source

    @family
    def products(self, op: RoCC) -> None:
        """Preload names a weight tile, scale indices and a destination. The next product consumes them."""
        cfg = self.configuration
        self.mesh = operands.Registers(1, cfg.dim, cfg.dim, "packed_byte")
        command = self.command
        command.latch(op.PRELOAD, "Latch the source and destination descriptors for the next product.",
                      then=(op.COMPUTE_PRELOADED, op.COMPUTE_ACCUMULATE))
        mode, absent = last.execute, op.rocc.local.absent
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        destination = Local("destination", last.preload)

        def multiply(a: Local, b: Local) -> None:
            assume(absent(b) and destination.is_accumulator and not destination.garbage)
            assume(not mode.transpose_a and not mode.transpose_b)
            A = a.tile()
            C = destination.accumulator(stride=mode.c_stride)
            i, j, k = destination.tile_i, destination.tile_j, weights.tile_k
            C[:] = nums.dot(A, mesh, scales=(i, j, k))

        @command.instruction()
        def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
            "Replace the resident weights, then issue a block-scaled product."
            mesh[:] = weights.tile()
            multiply(a, b)

        @command.instruction()
        def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
            "Use the resident weights with the new activation and scale indices."
            assume(absent(weights))
            multiply(a, b)

        # Selectors in hardware order. Direct FP6 and alternate formats have no arithmetic binding.
        fields = mode.a_format, mode.b_format, mode.lut, mode.alt_format, mode.weight_alt_xor
        fp8, fp4, fp6 = isa_encoding.MX_FP8, isa_encoding.MX_FP4, isa_encoding.MX_FP6
        products = {(fp8, fp8, 0, 0, 0): nums.fp8_dot}
        if cfg.mixed_products:
            products[fp4, fp4, 0, 0, 0] = nums.fp4_dot
            products[fp6, fp6, 1, 0, 0] = nums.fp6_lut_dot
        self.issue.reductions("COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE", select=fields, cases=products,
                              formats=fields[:2], table=mode.lut)

        # Each enabled format uses the product's conversion. Full precision returns the raw accumulator.
        outputs = {p.format.config_code: None for p in products.values()} | {FULL_PRECISION: nums.RAW}
        self.issue.reductions(
            "LOOP_WS", "LOOP_CONV_WS", select=fields, cases=products, readout=(mode.out_format, outputs),
            formats=fields[:2], table=mode.lut,
        )

    @family
    def loop_controllers(self, op: RoCC) -> None:
        # Addresses and strides persist across launches. On reuse, the slot
        # loses its scale and codebook bindings and its mixed-K selectors.
        mixed = ("alt", "direct_fp6")
        self.matrix = self.sequencer(
            op.MatrixLoop, launch=op.MatrixLoop.LOOP_WS, slots=2,
            progress=LoopWS.progress,
            clear=(
                op.LOOP_WS_CONFIG_SCALES, op.LOOP_WS_CONFIG_LUTS,
                (op.LOOP_WS_CONFIG_KMIX, mixed), (op.LOOP_WS_CONFIG_KMIX_A, mixed),
                op.LOOP_WS_CONFIG_KMASK,
            ),
        )
        self.panels = self.matrix.settings()

        conv = op.ConvolutionLoop
        self.convolution = self.sequencer(conv, launch=conv.LOOP_CONV_WS, slots=config.CONV_SLOTS)
        self.issue.emits("LOOP_CONV_WS", "CONFIG.load")
        # LoopConv takes the mode tag from the queue head, even for stores
        # generated by an older launch. Keep operand packing stable until drain.
        self.convolution.hold_until_fence(
            self.step("CONFIG", "execute", strides_only=0), *Transfers.operands, *Transfers.modifiers,
        )

    @family
    def scratchpad_commands(self, op: RoCC) -> None:
        @self.command.instruction(requirement="Standalone stores are ignored by the MX Spike model.")
        def STORE_SPAD(source: operands.Operand, destination: Local, cmd: Payload) -> None:
            """The BF16 bypass uses the loop's absolute scratchpad row step."""
            assume(source.is_accumulator and source.bf16 and not source.garbage)
            # The high bit selects absolute addressing. The low bits count rows.
            assume(not cmd.stride <= 0x7FFFFFFF)
            step = cmd.stride.low(31)
            values = Tile("accumulator", source.row, source.rows, source.columns)
            rows = Tile("scratchpad", destination.row, source.rows, stride=step, format="bf16")
            rows[:] = operands.Result(None, values, cmd.mx_chunk_id, cmd.reuse_tiled, identity="bf16_bypass")

        self.matrix.latch(op.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.")

        self.matrix(op.LOOP_WS_CONFIG_SPAD_C, "Consume the selector without updating the loop configuration.")

    # MX extensions to the tile and loop instructions.
    @family
    def scale_memory(self, op: RoCC) -> None:
        cfg = self.configuration
        command = self.command
        command.latch(
            op.CONFIG_SCALE_MEM, "Select scale windows, tile bounds and LUT granularity.",
            # LOOP_WS writes rs2[24:19]. A managed window waits for the adjacent gated loads.
            requirement="Clear rs2[24:19] outside LOOP_WS. Keep managed loads next to their configuration.",
        )
        halves = issue_rules.Acquire(
            setting="config_scale_mem", enabled="managed",
            selectors=("act_half", "weight_half"), resident=("act_in_place", None),
            unsupported=("act_codebooks_in_half", "weight_codebooks_in_half"),
        )
        scales = issue_rules.LoadPlane(
            planes=("activation_scales", "weight_scales"), selector="select", base="dram",
            width="row_bytes", start="destination",
            address_bits=PHYSICAL_BITS, alignment=SCALE_WORD_BYTES,
            capacity=2 * cfg.scale_elements_per_half, banks=2, acquire=halves,
        )
        command(
            op.MX_LOAD_SCALES,
            "Load activation (0) or weight (1) scales. Destination bit 12 picks the half.",
            issue=scales,
            requirement=f"Align addresses, pitch and row width to {SCALE_WORD_BYTES} bytes. Zero rows means one.",
        )

    @family
    def lookup_tables(self, op: RoCC) -> None:
        cfg = self.configuration
        command = self.command
        self.lut_updates: tuple[Step, ...] = ()
        if not cfg.codebook_tables:
            reason = "This mesh has no lookup tables."
            command(op.MX_LOAD_LUT, disabled(reason, effect="Load lookup tables."))
            command(op.MX_LUT_DISABLE, disabled(reason, effect="Disable lookup tables."))
            return

        # A loop can load a gated half of bank 0 or 1. Direct loads replace a whole bank.
        @command.instruction(bank="bank", enables="codebook_enabled",
                             requirement="Direct loads use full banks without gating.")
        def MX_LOAD_LUT(cmd: Payload) -> None:
            "Load packed tables from a word boundary. Only the loop treats address zero as absent."
            assume(not cmd.half_mode and not cmd.gated and cmd.entry_bits == FP6_LUT.operand.bits)
            assume(cmd.books and cmd.dram.low(config.LUT_WORD_BYTES.bit_length() - 1) == 0)
            assume(cmd.dram + cmd.books * nums.FP6_TABLE.table_bytes <= 1 << PHYSICAL_BITS)

        # With tables enabled, format 0 stores and plain SPAD_REQUANT emit four-bit indices.
        command(op.MX_LUT_DISABLE, "Clear LUT mode before writing E4M3 again.",
                issue=issue_rules.ClearFlag("codebook_enabled"))
        self.lut_updates = self.step("MX_LOAD_LUT", gated=0), self.step("MX_LUT_DISABLE")
        for step in self.lut_updates:
            self.convolution.hold_until_fence(step)

    @family
    def mixed_precision_loop(self, op: RoCC) -> None:
        cfg = self.configuration
        loop = self.matrix
        scales = loop.latch(op.LOOP_WS_CONFIG_SCALES)
        loop.latch(op.LOOP_WS_CONFIG_SCALE_STRIDES)
        tables = loop.latch(op.LOOP_WS_CONFIG_LUTS)
        loop.latch(op.LOOP_WS_CONFIG_KMIX, "Alternate B address, stride and FP6 mode.")
        mask = loop.latch(op.LOOP_WS_CONFIG_KMASK, f"One low-precision bit per {SCALE_BLOCK} K elements.")
        loop.latch(op.LOOP_WS_CONFIG_KMIX_A, "Alternate A shares the A stride.")

        launch, bounds = loop.command, loop.bounds
        managed = scales.a != 0
        uses_lut = (tables.a != 0) | (tables.b != 0)
        if cfg.codebook_tables:
            loop.require(uses_lut, managed)
        else:
            loop.require(~uses_lut)

        executes = LoopWS.executes
        loop.require(executes, ~(launch.transpose_a & launch.transpose_b))

        # Scale DMA runs even when the product is skipped. Only a product issues CONFIG_SCALE_MEM.
        rows = bounds.k // (SCALE_BLOCK // cfg.dim)
        loop.require(managed, ScaleWindow.load.fits(rows=rows))
        window = ScaleWindow.layout
        loop.require(managed & executes & ~launch.resadd, window.fits(i=bounds.i, j=bounds.j, k=bounds.k))

        mixed_a = loop.configured(op.LOOP_WS_CONFIG_KMIX_A)
        mixed_b = loop.configured(op.LOOP_WS_CONFIG_KMIX)
        if cfg.dim < 16 or not cfg.mixed_products:
            loop.require(~(mixed_a | mixed_b))
            return

        # LdA receives only the low padding bits. The B table index counts the entire K mask.
        whole_rows = bounds.pad_i % cfg.dim == 0
        loop.require(mixed_a, managed)
        loop.require(mixed_a & ~SKIP["A"], whole_rows & ~launch.transpose_a)
        loop.require(mixed_b, formulas.popcount(mask.low64) + formulas.popcount(mask.high64) <= 16)

    @family
    def control(self, op: RoCC) -> None:
        command = self.command
        command(op.FLUSH, "Flush translation state.", issue=control.TranslationFlush())
        counters = control.CounterAccess(
            bank="performance", index="counter", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", read="before", after_update_drivers=("spike",),
        )
        command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.",
                issue=counters)
        command(op.QUEUE_FREE, "Return free raw command queue entries in rd.", issue=control.QueueVacancy("raw_cmd_q"))
        self.issue.unavailable("spike", "MX_SCALE_FMT", "QUEUE_FREE", "CLKGATE_EN")

    class VPU_EXEC:
        """Direct BF16 operations. Their fused arithmetic is in nums.VPU."""

        ADD = dst.write(lhs + rhs)
        SUB = dst.write(lhs - rhs)
        MUL = dst.write(lhs * rhs)
        MAX = dst.write(ops.maximum(lhs, rhs))

        ADDS = dst.write(lhs + immediate)
        MULS = dst.write(lhs * immediate)

        EXP = dst.write(ops.exp(lhs))
        RCP = dst.write(ops.reciprocal(lhs))
        RSQRT = dst.write(ops.rsqrt(lhs))

        RMAX = dst.write(ops.row_max(lhs))
        RSUM = dst.write(ops.row_sum(lhs))
        RAMAX = dst.write(ops.row_abs_max(lhs))

        EXPSUB = disabled("The fused result routing is not described.")
        EXPSUM = disabled("The routing of the fused result and of its row sum is not described.")

    @family
    def vector_commands(self, _op: RoCC) -> None:
        cfg = self.configuration
        spad = cfg.scratchpad

        @self.command.instruction()
        def VPU_EXEC(cmd: Payload) -> None:
            "Stream BF16 scratchpad rows in order. A write can precede the final read."
            assume(not cmd.broadcast)
            selected = operands.select_tile(isa_encoding.VPU_OPS, self.VPU_EXEC, numerics=ops)
            for source in selected.sources:
                assume(operands.forward_rows(source, selected.destination, capacity=spad.rows))
            if selected in (self.VPU_EXEC.RMAX, self.VPU_EXEC.RSUM, self.VPU_EXEC.RAMAX):
                assume(cmd.row_length == 1)

        # The reservation station truncates an exclusive end equal to capacity.
        end = spad.rows
        self.issue.isolate("VPU_EXEC", when=self["VPU_EXEC"].ends_at(end))

        writer = BlockWriter(
            memory="scratchpad", storage=spad, source=BF16, source_format="bf16",
            scale_format="scale_byte", multiple=config.SCALE_DMA_BYTES, limit=2048,
            mode_flag="codebook_enabled" if cfg.codebook_tables else None,
        )

        @self.command.instruction()
        def SPAD_REQUANT(cmd: Payload) -> None:
            "Convert BF16 to block-scaled codes. Adjacent rows share packed bytes. FP6 lookup reads the live LUT flag."
            assume(not cmd.alt)
            if not cfg.mixed_products:
                assume(not cmd.fp4 and not cmd.lut and not cmd.fp6)

            X = writer.read(cmd.src, cmd.m, cmd.n)
            if cmd.lut:
                assume(cmd.fp6 and not cmd.fp4)
                book = last.mx_load_lut[2]
                table = book.dram, book.books, book.entry_bits, cmd.lut_log2_rows
                Y, scales = nums.fp6_indices(X, table=table)
            else:
                assume(not cmd.fp6)
                Y, scales = nums.quantize_fp4(X) if cmd.fp4 else nums.quantize_fp8(X)

            writer.write(
                cmd.dst, Y, cmd.scale_dram, scales,
                tile=cfg.dim if cmd.tiled else None, mirror="activation_scales" if cmd.resident else None,
            )

        packing = select(flag.fp4 | flag.lut, nums.FP4_QUAD.elements_per_byte, nums.FP8_SINGLE.elements_per_byte)
        tile = spad.row_bytes * packing
        rows = select(v.tiled, formulas.ceil_div(v.m, tile) * tile, v.m)
        read_end = v.src + v.m * v.n // spad.lanes(BF16.bits)
        write_end = v.dst + rows * v.n // tile
        self.issue.isolate("SPAD_REQUANT", when=(read_end == end) | (write_end == end))


class Host(operands.Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, *, null_is_zero: bool = False) -> Tile:
        return Tile("host", self.address, stride=self.setting.byte_stride, null_is_zero=null_is_zero)


class Local(operands.Operand):
    """A scratchpad operand or a destination in the accumulator."""

    def accumulator(self, *, stride: Value) -> Tile:
        return Tile("accumulator", self.row, self.rows, self.columns, stride=stride, accumulate=self.accumulate)

    def tile(self, *, block_stride: Value | None = None) -> Tile:
        assume(not self.is_accumulator)
        return Tile("scratchpad", self.row, self.rows, self.columns, block_stride=block_stride)


UNRESOLVED = (
    "Loop slots describe configuration lifetimes. Internal command effects and optional-feature legality are not bound to public executable equations.",
)
