"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from dataclasses import replace
from typing import Annotated, Unpack

from merlin.contracts.formulas import Symbols, all_of, any_of, implies, negate, popcount
from merlin.contracts.isa.blocks import BlockWriter
from merlin.contracts.isa.control import CounterAccess, QueueVacancy, TranslationFlush
from merlin.contracts.isa.encoding import Padding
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
    lanes,
    last,
    matches,
    record,
    rescale,
    select_tile,
    update_only,
)
from merlin.contracts.isa.rocc import InstructionCatalog
from merlin.contracts.isa.rocc_binding import Fields
from merlin.contracts.isa.row_interface import LocalAddress
from merlin.contracts.numerics.blocks import PackedFormat
from merlin.contracts.views import Record

from . import nums
from .config import (
    CONFIG,
    SCALE_BLOCK,
    SCALE_DMA_BYTES,
    SCALE_WORD_BYTES,
    MxGemminiConfig,
)
from .isa_encoding import FULL_PRECISION, SKIP, VPU_OPS, MxGemminiEncoding
from .nums import BF16, E8M0_SCALE, FP4_QUAD, FP6_LUT, FP8_SINGLE

#: The fields of CONFIG.execute that select a product.
MODE = "a_format", "b_format", "lut", "alt_format", "weight_alt_xor"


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
        self.matrix_loop(op, cfg)
        self.convolution_loop(op)
        self.command(op.CLKGATE_EN, "Select clock gating.", availability="disabled", requirement=Requires.clock_gate)
        self.scratchpad_commands(op)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(op, cfg)
        self.mixed_precision_loop(op, cfg)
        self.control(op)
        self.vector_commands(op, cfg)
        self.control_effects()

    def configure(self, op: MxGemminiEncoding) -> None:
        config = op.config
        command = self.command.forms(op.CONFIG)

        @command(config.execute, requirement=Requires.execute)
        def execute(strides_only: Value, a_stride: Value, c_stride: Value) -> None:
            "A stride update keeps the last full configuration, including the three formats."
            if strides_only:
                update_only(a_stride, c_stride)

        @command(config.load, bank="stream", requirement=Requires.load)
        def load(shrunk: Value, pixel_repeats: Value) -> None:
            "Configure one load stream."
            assume(not shrunk and pixel_repeats <= 1)

        @command(config.store, requirement=Requires.store)
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Configure output layout, pooling and scale."
            assume(not pool_stride and not pool_size)

        command.fields(
            "norm", "Configure normalization statistics.", config.normalization,
            availability="disabled", requirement=Requires.normalization,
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
        command.behavior(op.MVIN2, name="mvin2", setting=last.load[1])(move_in)
        command.behavior(op.MVIN, name="mvin", setting=last.load[0])(move_in)

        @command.instruction(op)
        def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            assume(source.columns <= dim)  # how a wider store continues has not been compared with the RTL
            host[:] = source

        command.behavior(op.MVIN3, name="mvin3", setting=last.load[2])(move_in)

    def products(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        """Preload names a weight tile, scale indices and a destination. The next product consumes them.

        One accumulator row holds two rows of two FP8 result tiles that lie side by side (ExecuteController.scala,
        ``shared8``). The upper half of the address within a tile selects the second group of rows, and the bit below that
        the right-hand tile. A tile has no way to say which columns of a row a product fills, so none are given. A longer
        stride is not described: the hardware then takes the bank from another address than the row.
        """
        command = self.command
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        result = Operand("destination", last.preload)
        fp8, fp4, lut = FP8_SINGLE.config_code, FP4_QUAD.config_code, FP6_LUT.config_code
        modes: dict[tuple[int, ...], str] = {(fp8, fp8, 0, 0, 0): nums.FP8_PRODUCT}
        if cfg.mixed_products:
            modes |= {(fp4, fp4, 0, 0, 0): nums.FP4_PRODUCT, (lut, lut, 1, 0, 0): nums.LUT_PRODUCT}

        def multiply(a: Local, b: Local) -> None:
            mode = last.execute
            assume(self.local.absent(b) and result.is_accumulator and not result.garbage)
            assume(not mode.transpose_a and not mode.transpose_b)
            product = next((name for bits, name in modes.items() if matches(mode, **dict(zip(MODE, bits)))), None)
            assume(product is not None)
            sums = Tile(
                "accumulator", result.row, result.rows, result.columns,
                stride=mode.c_stride, accumulate=result.accumulate,
            )
            if product == nums.FP8_PRODUCT:
                assume(mode.c_stride == 1)
                half = cfg.dim // 2
                sums = replace(sums, at=result.row // half * half, rows=(result.rows + 1) // 2, columns=None)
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

        self.product_modes(modes)

    def matrix_loop(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        # Addresses and strides persist across launches. On reuse, the slot
        # loses its scale and codebook bindings and its mixed-K selectors.
        mixed = ("alt", "direct_fp6")
        self.matrix = self.sequencer(
            launch=op.LOOP_WS, slots=2,
            progress=Symbols().skip_stages != SKIP.mask(*SKIP.names),
            clear=(
                op.LOOP_WS_CONFIG_SCALES, op.LOOP_WS_CONFIG_LUTS,
                (op.LOOP_WS_CONFIG_KMIX, mixed), (op.LOOP_WS_CONFIG_KMIX_A, mixed),
                op.LOOP_WS_CONFIG_KMASK,
            ),
        )
        self.matrix_launch(op, cfg)
        for port, command in dict(
            bounds=op.LOOP_WS_CONFIG_BOUNDS,
            operands=op.LOOP_WS_CONFIG_ADDRS_AB,
            result=op.LOOP_WS_CONFIG_ADDRS_DC,
            operand_strides=op.LOOP_WS_CONFIG_STRIDES_AB,
            result_stride=op.LOOP_WS_CONFIG_STRIDES_DC,
        ).items():
            self.matrix.setting(command, command.description, port=port)
        self.panels = self.matrix.settings(*self.matrix.ports)

    def matrix_launch(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        """The loop issues its own loads, products and stores (LoopMatmul.scala, LdA, LdB, Ex and StC)."""
        dim, mode, out = cfg.dim, last.execute, last.store
        bounds, inputs, output = last.loop_ws_config_bounds, last.loop_ws_config_addrs_ab, last.loop_ws_config_addrs_dc
        pitch, spread = last.loop_ws_config_strides_ab, last.loop_ws_config_strides_dc.c_stride * 2
        scales, steps = last.loop_ws_config_scales, last.loop_ws_config_scale_strides
        local, books = last.loop_ws_config_spad_ab, last.loop_ws_config_luts
        fp8 = dict(zip(MODE, (FP8_SINGLE.config_code, FP8_SINGLE.config_code, 0, 0, 0)))

        @self.matrix.instruction(op)
        def LOOP_WS(
            accumulate: Value, full_c: Value, b_half: Value, a_half: Value, transpose_a: Value, transpose_b: Value,
            resadd: Value, skip_stages: Value, spad_only: Value,
        ) -> None:
            """Launch the configured weight-stationary loop.

            Described for whole FP8 tiles, an even number of them on each axis, with loaded block scales and no bias.
            The sums stay in the half of the accumulator that the controller selects, or leave as BF16 rows. Rows of the
            scratchpad and the accumulator are listed as inputs, because the loop also writes them.
            """
            assume(matches(mode, **fp8, out_format=FULL_PRECISION, transpose_a=0, transpose_b=0, c_stride=1))
            assume(not full_c and not a_half and not b_half and not transpose_a and not transpose_b)
            assume(not resadd and not skip_stages and not spad_only)
            assume(output.d == 0 and books.a == 0 and books.b == 0)
            assume(matches(bounds, pad_i=0, pad_j=0, pad_k=0))
            for count in (bounds.i, bounds.j, bounds.k):
                assume(count.low(1) == 0)
            for value in (bounds.i, bounds.j, bounds.k, inputs.a, inputs.b, scales.a, scales.b):
                assume(not value == 0)
            for stream, step in enumerate((pitch.a_stride, pitch.b_stride)):
                port = last.load[stream]
                assume(port.byte_stride == step and port.block_stride == dim and port.scale == nums.IDENTITY_SCALE)

            i, j, k = (count * dim for count in (bounds.i, bounds.j, bounds.k))
            blocks, rows = k // SCALE_BLOCK, bounds.i * bounds.j // 4 * dim
            assume(blocks * i <= cfg.scale_elements_per_half and blocks * j <= cfg.scale_elements_per_half)
            assume(rows <= cfg.accumulator.rows // 2)
            start = local.b + bounds.j * k * -1
            assume(local.a + bounds.i * k <= start)
            sums = Tile("accumulator", 0, rows, 4 * dim, accumulate=accumulate)

            product = Result(
                None,
                Tile("host", inputs.a, i, k, pitch.a_stride, format="operand"),
                Tile("host", inputs.b, k, j, pitch.b_stride, format="operand"),
                Tile("host", scales.a, blocks, i, steps.a_stride, format="scale_byte"),
                Tile("host", scales.b, blocks, j, steps.b_stride, format="scale_byte"),
                Tile("scratchpad", local.a, bounds.i * k, dim),
                Tile("scratchpad", start, bounds.j * k, dim),
                sums,
                identity="block_scaled_product",
            )
            if output.c == 0:
                sums[:] = product
                return
            assume(out.byte_stride == spread and out.pool_size == 0)
            Tile("host", output.c, i, j, spread, format="bf16")[:] = product

    def convolution_loop(self, op: MxGemminiEncoding) -> None:
        self.convolution = self.sequencer(
            launch=op.LOOP_CONV_WS, slots=2,
            image=op.LOOP_CONV_WS_CONFIG_1,
            tile=op.LOOP_CONV_WS_CONFIG_2,
            kernel=op.LOOP_CONV_WS_CONFIG_3,
            strides=op.LOOP_CONV_WS_CONFIG_4,
            outputs=op.LOOP_CONV_WS_CONFIG_5,
            inputs=op.LOOP_CONV_WS_CONFIG_6,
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
            requirement=Requires.scale_windows,
        )
        command(
            op.MX_LOAD_SCALES,
            "Load rows of scale bytes into the weight window (select 1) or the activation window (select 0), "
            "at byte offset destination; bit 12 of the offset is the half.",
            requirement=Requires.scale_load,
        )
        halves = Acquire(
            setting="config_scale_mem", enabled="managed", wait="wait",
            selectors=("act_half", "weight_half"), resident=("act_in_place", None),
            unsupported=("act_codebooks_in_half", "weight_codebooks_in_half"),
        )
        self.issue.on("MX_LOAD_SCALES", LoadPlane(
            planes=("activation_scales", "weight_scales"), selector="select", base="dram",
            width="row_bytes", pitch="pitch", rows="rows", start="destination", gated="gated",
            capacity=2 * cfg.scale_elements_per_half, alignment=SCALE_WORD_BYTES, banks=2, acquire=halves,
        ))
        command(
            op.MX_READ_SMEM, "Drain BF16 values to host memory.",
            availability="disabled", requirement="The pinned RTL neither names nor decodes funct 28.",
        )

        if not cfg.codebook_tables:
            command(op.MX_LOAD_LUT, "Load lookup tables.", availability="disabled", requirement=Requires.no_tables)
            command(op.MX_LUT_DISABLE, "Disable lookup tables.", availability="disabled", requirement=Requires.no_tables)
            return

        @command.instruction(op, bank="bank", requirement=Requires.lut_load)
        def MX_LOAD_LUT(half_mode: Value, gated: Value, entry_bits: Value) -> None:
            "Load a bank of packed little-endian tables. A full load selects codebook mode."
            assume(not half_mode and not gated and entry_bits == FP6_LUT.operand.bits)

        @command.instruction(op)
        def MX_LUT_DISABLE() -> None:
            """Turn the codebook flag off. While it is on (after an MX_LOAD_LUT without gated), a store with
            output format 0 and a plain SPAD_REQUANT write 4-bit codebook indices; this configuration has no
            E4M3 finder, so issue this command between such a load and E4M3 output."""

        self.issue.on("MX_LOAD_LUT", enables="codebook_enabled")
        self.issue.on("MX_LUT_DISABLE", ClearFlag("codebook_enabled"))

    def mixed_precision_loop(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        loop = self.matrix
        scales = loop.setting(op.LOOP_WS_CONFIG_SCALES, port="bind_scales")
        loop.setting(op.LOOP_WS_CONFIG_SCALE_STRIDES, port="bind_scale_strides")
        luts = loop.setting(op.LOOP_WS_CONFIG_LUTS, port="bind_weight_codebooks")

        managed = scales.a != 0
        tables = any_of(luts.a != 0, luts.b != 0)
        loop.require(implies(tables, managed) if cfg.codebook_tables else negate(tables))

        loop(op.LOOP_WS_CONFIG_KMIX, "Alternate B address, stride and FP6 mode.")
        mask = loop.setting(op.LOOP_WS_CONFIG_KMASK, f"One low-precision bit per {SCALE_BLOCK} K elements.")
        self.command(op.MX_SCALE_FMT, "Select scale codecs.", availability="disabled", requirement=Requires.scale_format)
        loop(op.LOOP_WS_CONFIG_KMIX_A, "Alternate A shares the A stride.")

        launch = Fields(op.LOOP_WS)
        bounds = self.registers("LOOP_WS").bounds
        skip = SKIP.decode()
        execute = negate(skip["ex"])
        loop.require(implies(execute, negate(all_of(launch.transpose_a, launch.transpose_b))))

        # Scale DMA runs even when the product is skipped. Only a product issues CONFIG_SCALE_MEM.
        rows = bounds.k // (SCALE_BLOCK // cfg.dim)
        loop.require(implies(managed, op.ScaleMemory.load_scales["rows"].fits(rows)))
        window = op.ScaleMemory.configure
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
        loop.require(implies(all_of(mixed_a, negate(skip["A"])), all_of(whole_rows, negate(launch.transpose_a))))
        loop.require(implies(mixed_b, popcount(mask.low64) + popcount(mask.high64) <= 16))

    def control(self, op: MxGemminiEncoding) -> None:
        command = self.command
        command(op.QUEUE_FREE, "Return free raw command queue entries in rd.")
        command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.")

    def vector_commands(self, codes: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command

        @command.instruction(codes)
        def VPU_EXEC(
            src1: Value, src2: Value, dst: Value, rows: Value, op: Value, broadcast: Value, row_length: Value,
            immediate: Value,
        ) -> None:
            """Apply one operation to scratchpad rows of BF16 lanes.

            RAMAX, EXPSUB and EXPSUM have no equation here.
            """
            assume(not broadcast)

            def vector(row: Value) -> Tile:
                return Tile("scratchpad", row, rows=rows, format="bf16")

            src, other, out = vector(src1), vector(src2), vector(dst)

            class Vector:
                ADD = out.write(src + other, "Lane sum.")
                SUB = out.write(src - other, "Lane difference.")
                MUL = out.write(src * other, "Lane product.")
                MAX = out.write(lanes("maximum", src, other), "Lane maximum.")

                ADDS = out.write(src + immediate, "Add one BF16 scalar to every lane.")
                MULS = out.write(src * immediate, "Multiply every lane by one BF16 scalar.")

                EXP   = out.write(lanes("exp", src), "Exponential.")
                RCP   = out.write(lanes("reciprocal", src), "Reciprocal.")
                RSQRT = out.write(lanes("rsqrt", src), "Reciprocal square root.")

                RMAX = out.write(lanes("row_max", src), "Row maximum.", when=row_length == 1)
                RSUM = out.write(lanes("row_sum", src), "Pairwise FP32 sum rounded to BF16.", when=row_length == 1)

            select_tile(op, VPU_OPS, Vector, numerics=nums.DIRECT)

        writer = BlockWriter(
            memory="scratchpad", storage=cfg.scratchpad, source=BF16, source_format="bf16",
            scale=E8M0_SCALE, scale_format="scale_byte", multiple=SCALE_DMA_BYTES, limit=2048,
            mode_flag="codebook_enabled" if cfg.codebook_tables else None,
        )

        @command.instruction(codes, requirement=Requires.requantize(writer))
        def SPAD_REQUANT(
            src: Value, dst: Value, scale_dram: Value, m: Value, n: Value, tiled: Value,
            fp4: Value, fp6: Value, lut: Value, alt: Value, resident: Value, lut_log2_rows: Value,
        ) -> None:
            "Convert BF16 to block-scaled codes. Packed codes share bytes across adjacent rows."
            assume(not alt)
            if not cfg.mixed_products:
                assume(not fp4 and not lut and not fp6)
            encoding, codec, table = quantizer(fp4, fp6, lut, lut_log2_rows)
            writer.write(
                src, dst, scale_dram, shape=(m, n), encoding=encoding, codec=codec, table=table,
                code_format="operand" if encoding.elements_per_byte == 1 else "packed_byte",
                tile=cfg.dim if tiled else None, mirror="activation_scales" if resident else None,
            )

    def product_modes(self, products: dict[tuple[int, ...], str]) -> None:
        mode = last.execute
        fields = tuple(getattr(mode, name) for name in MODE)
        outputs = (*(bits[0] for bits in products), FULL_PRECISION)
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


class Requires:
    """Restrictions of the selected RTL and its software model."""

    clock_gate = "The selected RTL has no clock gate (clock_gate is false): the command changes nothing."
    scale_load = f"dram, pitch, row_bytes and destination are multiples of {SCALE_WORD_BYTES} bytes. rows 0 means one row."
    no_tables = "The selected mesh profile has no lookup tables."
    lut_load = "Full loads have at most 64 tables. Gated half loads use bank 0 or 1."
    execute = (
        "Execution fixes A stride at one. Hazards use the encoded stride. "
        "The mesh selects the available products. relu6_shift and scale have no effect."
    )
    load = (
        "Streams 0, 1 and 2 belong to MVIN, MVIN2 and MVIN3. Only the pinned Spike "
        "model scales signed packed bytes. The selected RTL has no load scaler."
    )
    store = (
        "No max-pool is built. A non-zero pool_size selects the 1-D store mode. activation and "
        "scale are not applied on the MX store path; an all-ones scale keeps the previous "
        "value."
    )
    normalization = (
        "The selected RTL has no normalizer (has_normalizations is false): the store "
        "controller runs this payload as a host store."
    )
    scale_windows = (
        "Bits 19 to 24 of rs2 are set by LOOP_WS in the config it issues. A host command that "
        "sets them selects the loop's layouts; leave them 0 in a flat program. managed makes the "
        "command wait for gated MX_LOAD_SCALES of its two halves, which must be directly next "
        "to it."
    )
    scale_format = "Without mx_flex_scales the controller ignores this command and keeps E8M0."

    @staticmethod
    def requantize(writer: BlockWriter) -> str:
        limits = f"M*N/{writer.scale.elements} must be a multiple of {writer.multiple} and at most {writer.limit}."
        if writer.mode_flag is None:
            return f"{limits} Only FP8 is available."
        return f"{limits} FP6 lookup reads the live table enable flag."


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
    "MVOUT from the accumulator is not described: the rounding, the output formats and how it unpacks the two result "
    "rows that an accumulator row holds after an FP8 product.",
    "STORE_SPAD does not say how the BF16 lanes of one accumulator row spread over scratchpad rows.",
    "LOOP_WS is described for FP8 products into BF16 with an even number of whole tiles on each axis. The effects of the other "
    "matrix loops and of the convolution loop are not.",
)
