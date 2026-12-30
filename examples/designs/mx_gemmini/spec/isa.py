"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, Unpack

from merlin.contracts.isa.blocks import BlockWriter
from merlin.contracts.isa.control import CounterAccess, QueueVacancy, TranslationFlush
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import Acquire, ClearFlag, LoadPlane, ProductMode
from merlin.contracts.isa.operands import (
    HostOptions, Operand, Registers, Result, Setting, Tile, TileOptions, Value, assume, last, record, rescale,
)
from merlin.contracts.isa.rocc import Command, InstructionCatalog

from merlin.contracts.isa.row_interface import LocalAddress

from .config import CONFIG, MxGemminiConfig, SCALE_BLOCK, SCALE_DMA_BYTES, SCALE_WORD_BYTES
from .isa_encoding import FULL_PRECISION, VPU_OPS, MxGemminiEncoding
from .nums import (
    BF16, E8M0_SCALE, FP4_PRODUCT, FP4_QUAD, FP6_LUT, FP8_PRODUCT, FP8_SINGLE, LUT_PRODUCT, RAW,
    SCALAR_VPU_ARITHMETIC,
)

ONE = 0x3F800000  # binary32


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


class MxGemminiISA(InstructionCatalog):
    """Gemmini command families and MX extensions in the native catalog order."""

    # gemmini.h passes GARBAGE_ADDR for an absent mesh operand. LocalAddr.is_garbage
    # ignores the gap inside this exact address. Other address and extent gaps stay zero.
    padding = Padding(all_ones={
        (name, form, reg): 0xFFFFFFFF
        for name, form in (("PRELOAD", "preload"), ("COMPUTE_PRELOADED", "compute_preloaded"),
                           ("COMPUTE_ACCUMULATE", "compute_accumulate"))
        for reg in ("rs1", "rs2")
    })

    def __init__(self, cfg: MxGemminiConfig) -> None:
        op = MxGemminiEncoding(cfg)
        super().__init__(encoding=op)
        self.local = LocalAddress.tagged(
            "row", "is_accumulator",
            row=(1 << cfg.row_bits) - 1, garbage=1, read_full=1, accumulate=1, is_accumulator=1,
        )
        self.mesh = Registers(1, cfg.dim, cfg.dim, "packed_byte")
        self.command = self.family(op.rocc)
        # Each launch advances to its next configuration slot. Mixed-format
        # selectors clear on reuse, while operand addresses and strides persist.
        self.matrix = self.sequencer(
            launch=op.LOOP_WS, slots=2,
            clear=(op.LOOP_WS_CONFIG_SCALES, op.LOOP_WS_CONFIG_LUTS,
                   (op.LOOP_WS_CONFIG_KMIX, ("alt", "direct_fp6")),
                   (op.LOOP_WS_CONFIG_KMIX_A, ("alt", "direct_fp6")), op.LOOP_WS_CONFIG_KMASK),
        )
        self.convolution = self.sequencer(launch=op.LOOP_CONV_WS, slots=2)

        self.config_and_tiles(op, cfg.dim)
        self.products(op)
        self.command(op.FLUSH, "Flush translation state.")
        self.matrix_loop(op)
        self.convolution_loop(op)
        self.command(op.CLKGATE_EN, "Select clock gating.", availability="disabled",
                     requirement="The selected RTL has no clock gate (clock_gate is false): the command changes "
                                 "nothing.")
        self.scratchpad_commands(op)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(op, cfg)
        self.mixed_precision_loop(op)
        self.control(op)
        self.vector_commands(op, cfg)
        self.issue.on("FLUSH", TranslationFlush(skip="skip"))
        self.issue.on("COUNTER_OP", CounterAccess(
            bank="performance", index="counter", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", configure="configure", event="event", external="external",
            read="before", after_update_drivers=("spike",),
        ))
        self.issue.on("QUEUE_FREE", QueueVacancy("raw_cmd_q"))
        self.issue.unavailable("spike", "MX_SCALE_FMT", "QUEUE_FREE", "CLKGATE_EN")

    def config_and_tiles(self, op: MxGemminiEncoding, dim: int) -> None:
        command = self.command
        config = MxGemminiEncoding.Config
        configure = command.forms(op.CONFIG)
        @configure(config.execute,
                   requirement="Weight-stationary only. a_stride must be 1: the execute controller uses 1 whatever is "
                             "sent, and the reservation station sizes hazards with the value sent. relu6_shift and "
                             "scale have no effect. The activation and weight formats must select a pair this mesh "
                             "builds: FP4 with FP4, FP6 through the codebook with FP6 through the codebook, or two "
                             "one-byte operands (E4M3 or direct FP6). The alternate sub-formats are not built.")

        def execute(strides_only: Value) -> None:
            "Latch the full mesh configuration. Partial stride updates require an existing configuration."
            assume(not strides_only)

        @configure(config.load, bank="stream",
                   requirement="Streams 0, 1 and 2 belong to MVIN, MVIN2 and MVIN3. Only the pinned Spike "
                             "model scales signed packed bytes. The selected RTL has no load scaler.")
        def load(shrunk: Value, pixel_repeats: Value) -> None:
            "Configure one load stream."
            assume(not shrunk and pixel_repeats <= 1)

        @configure(config.store,
                   requirement="No max-pool is built. A non-zero pool_size selects the 1-D store mode. activation and "
                             "scale are not applied on the MX store path; an all-ones scale keeps the previous "
                             "value.")
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Configure output layout, pooling and scale."
            assume(not pool_stride and not pool_size)

        configure.fields("norm", "Configure normalization statistics.", config.normalization, availability="disabled",
                         requirement="The selected RTL has no normalizer (has_normalizations is false): the store "
                                     "controller runs this payload as a host store.")

        def move_in(instruction: Command, stream: Setting) -> None:
            if instruction.name is None:
                raise ValueError("expected a named load command")
            @command.behavior(instruction, name=instruction.name.lower())
            def load(host: Annotated[Host, stream], destination: Annotated[Local, stream]) -> None:
                "Transfer a tile using the configured load or store stream."
                # libgemmini 6ef699ba treats the all-zero scale word as identity.
                # Keep every signed-byte product inside the model's signed 64-bit conversion.
                if stream.scale == 0 or stream.scale == ONE:
                    destination[:] = host
                else:
                    assume(stream.scale.low(31) <= 0x5AFFFFFF)
                    destination[:] = rescale(host, stream.scale, to="packed_byte", scaler_driver="spike")

        move_in(op.MVIN2, last.load[1])
        move_in(op.MVIN, last.load[0])

        @command.behavior(op.MVOUT)
        def mvout(host: Annotated[Host, last.store], source: Local) -> None:
            "Transfer a tile using the configured load or store stream."
            assume(source.columns <= dim)  # how a wider store continues has not been compared with the RTL
            host[:] = source

        move_in(op.MVIN3, last.load[2])

    def products(self, op: MxGemminiEncoding) -> None:
        """Preload names a weight tile, scale indices and a destination. The next product consumes them."""
        command, mode = self.command, last.execute
        mesh = Tile("mesh")
        weights, result = Local("preload", last.preload), Operand("destination", last.preload)

        def product(a: Local, b: Local) -> None:
            assume(self.local.absent(b) and result.is_accumulator and not result.garbage)
            assume(not mode.transpose_a and not mode.transpose_b)
            sums = Tile("accumulator", result.row, result.rows, result.columns,
                        stride=mode.c_stride, accumulate=result.accumulate)
            sums[:] = Result(None, a.tile(), mesh, result.tile_i, result.tile_j, weights.tile_k,
                             identity="block_scaled_product")

        @command.behavior(op.COMPUTE_PRELOADED)
        def compute_preloaded(a: Local, b: Local) -> None:
            "Replace the resident weights, then issue a block-scaled product."
            mesh[:] = weights.tile()
            product(a, b)

        @command.behavior(op.COMPUTE_ACCUMULATE)
        def compute_accumulate(a: Local, b: Local) -> None:
            "Use the resident weights with the new activation and scale indices."
            assume(self.local.absent(weights))
            product(a, b)

        @command.behavior(op.PRELOAD, then=(op.COMPUTE_PRELOADED, op.COMPUTE_ACCUMULATE))
        def preload() -> None:
            "Latch the source and destination descriptors for the next product."

        fp8, fp4, lut = FP8_SINGLE.config_code, FP4_QUAD.config_code, FP6_LUT.config_code
        fields = mode.a_format, mode.b_format, mode.lut, mode.alt_format, mode.weight_alt_xor
        products = {(fp8, fp8, 0, 0, 0): FP8_PRODUCT, (fp4, fp4, 0, 0, 0): FP4_PRODUCT,
                    (lut, lut, 1, 0, 0): LUT_PRODUCT}
        self.issue.reductions(
            "COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE", select=fields,
            cases={bits: ProductMode(product) for bits, product in products.items()},
        )
        # Only the full-width path bypasses output requantization.
        self.issue.reductions(
            "LOOP_WS", "LOOP_CONV_WS", select=(*fields, mode.out_format),
            cases={(*bits, out): ProductMode(product, RAW if out == FULL_PRECISION else None)
                   for bits, product in products.items() for out in (fp8, fp4, lut, FULL_PRECISION)},
        )
        # The three counted setup issues configure bias, input and weight DMA.
        self.issue.emits("LOOP_CONV_WS", "CONFIG.load")

    def matrix_loop(self, op: MxGemminiEncoding) -> None:
        command = self.matrix
        command(op.LOOP_WS, "Launch the configured weight-stationary loop.")
        command.setting(op.LOOP_WS_CONFIG_BOUNDS, "Set loop padding and tile counts.", port="bounds",
                        requirement="With scales bound by LOOP_WS_CONFIG_SCALES, i, j and k must be below 512.")
        command.setting(op.LOOP_WS_CONFIG_ADDRS_AB, "Set operand base addresses.", port="operands")
        command.setting(op.LOOP_WS_CONFIG_ADDRS_DC, "Set bias and result addresses.", port="result")
        command.setting(op.LOOP_WS_CONFIG_STRIDES_AB, "Set operand row pitches.", port="operand_strides")
        command.setting(op.LOOP_WS_CONFIG_STRIDES_DC, "Set bias and result row pitches.", port="result_stride")

    def convolution_loop(self, op: MxGemminiEncoding) -> None:
        command = self.convolution
        command(op.LOOP_CONV_WS, "Launch the configured convolution.")
        command(op.LOOP_CONV_WS_CONFIG_1, "Set input and output geometry.", port="image")
        command(op.LOOP_CONV_WS_CONFIG_2, "Set pooling, kernel and output tile extents.", port="kernel")
        command(op.LOOP_CONV_WS_CONFIG_3, "Set kernel tile extents and padding.", port="padding")
        command(op.LOOP_CONV_WS_CONFIG_4, "Set output bounds, kernel dilation and strides.", port="strides")
        command(op.LOOP_CONV_WS_CONFIG_5, "Set weights and output addresses.", port="arrays")
        command(op.LOOP_CONV_WS_CONFIG_6, "Set bias and input addresses.", port="io")

    def scratchpad_commands(self, op: MxGemminiEncoding) -> None:
        command = self.command
        @command.behavior(op.STORE_SPAD, requirement="Standalone stores are ignored by the MX Spike model.")
        def store_spad(source: Operand, destination: Local, stride: Value, mx_chunk_id: Value, reuse_tiled: Value) -> None:
            """The BF16 bypass uses the loop's absolute scratchpad row step."""
            assume(source.is_accumulator and source.bf16 and not source.garbage)
            assume(not stride <= 0x7fffffff)
            values = Tile("accumulator", source.row, source.rows, source.columns)
            rows = Tile("scratchpad", destination.row, source.rows, stride=stride.low(31), format="bf16")
            rows[:] = Result(None, values, mx_chunk_id, reuse_tiled, identity="bf16_bypass")

        self.matrix.setting(op.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.", port="local")

        self.matrix(op.LOOP_WS_CONFIG_SPAD_C, "Consume the selector without updating the loop configuration.",
                  availability="reserved",
                  requirement="The selected loop controller has no payload for this selector.")

    def scale_memory(self, op: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command
        command.setting(op.CONFIG_SCALE_MEM, "Select scale windows, tile bounds and LUT granularity.",
                requirement="Bits 19 to 24 of rs2 are set by LOOP_WS in the config it issues. A host command that "
                            "sets them selects the loop's layouts; leave them 0 in a flat program. managed makes the "
                            "command wait for gated MX_LOAD_SCALES of its two halves, which must be directly next "
                            "to it.")
        command(op.MX_LOAD_SCALES,
                "Load rows of scale bytes into the weight window (select 1) or the activation window (select 0), at "
                "byte offset destination; bit 12 of the offset is the half.",
                requirement=f"dram, pitch, row_bytes and destination are multiples of {SCALE_WORD_BYTES} bytes. "
                            "rows 0 means one row.")
        self.issue.on("MX_LOAD_SCALES", LoadPlane(
            planes=("activation_scales", "weight_scales"), selector="select", base="dram",
            width="row_bytes", pitch="pitch", rows="rows", start="destination", gated="gated",
            capacity=2 * cfg.scale_elements_per_half, alignment=SCALE_WORD_BYTES, banks=2,
            acquire=Acquire(setting="config_scale_mem", enabled="managed", wait="wait",
                            selectors=("act_half", "weight_half"), resident=("act_in_place", None),
                            unsupported=("act_codebooks_in_half", "weight_codebooks_in_half")),
        ))
        command(op.MX_READ_SMEM, "Drain BF16 values to host memory.",
                availability="disabled",
                requirement="The pinned RTL neither names nor decodes funct 28.")
        @command.behavior(op.MX_LOAD_LUT, bank="bank",
                 requirement="Full loads have at most 64 tables. Gated half loads use bank 0 or 1.")
        def mx_load_lut(half_mode: Value, gated: Value, entry_bits: Value) -> None:
            "Load a bank of packed little-endian tables. A full load selects codebook mode."
            assume(not half_mode and not gated and entry_bits == FP6_LUT.operand.bits)

        command(op.MX_LUT_DISABLE,
                "Turn the codebook flag off. While it is on (after an MX_LOAD_LUT without gated), a store with "
                "output format 0 and a plain SPAD_REQUANT write 4-bit codebook indices; this configuration has no "
                "E4M3 finder, so issue this command between such a load and E4M3 output.")

        self.issue.on("MX_LOAD_LUT", enables="codebook_enabled")
        self.issue.on("MX_LUT_DISABLE", ClearFlag("codebook_enabled"))

    def mixed_precision_loop(self, op: MxGemminiEncoding) -> None:
        command = self.matrix
        command.setting(op.LOOP_WS_CONFIG_SCALES, "Bind scale planes to the loop.", port="bind_scales",
                        requirement=f"Addresses are multiples of {SCALE_WORD_BYTES} bytes. "
                                    "0 means the loop does not manage scales.")
        command.setting(op.LOOP_WS_CONFIG_SCALE_STRIDES, "Bind scale byte pitches.", port="bind_scale_strides",
                        requirement=f"Pitches are multiples of {SCALE_WORD_BYTES} bytes.")
        command.setting(op.LOOP_WS_CONFIG_LUTS, "Bind activation and weight codebooks.", port="bind_weight_codebooks",
                        requirement="Needs loop-managed scales bound by LOOP_WS_CONFIG_SCALES.")

        command.setting(op.LOOP_WS_CONFIG_KMIX, "Select alternate B and direct FP6 subformat.",
                requirement="Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 "
                            "low-precision K blocks.")
        command.setting(op.LOOP_WS_CONFIG_KMASK, f"Select low precision per {SCALE_BLOCK}-element K block.")

        self.command(op.MX_SCALE_FMT, "Select scale codecs and signed exponent-base byte patterns.",
                     availability="disabled",
                     requirement="The selected RTL is built without mx_flex_scales: the command is accepted and ignored, "
                                 "and scales are E8M0.")
        command.setting(op.LOOP_WS_CONFIG_KMIX_A, "Select alternate A using the primary row stride.",
                requirement="Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose "
                            "and no row padding.")

    def control(self, op: MxGemminiEncoding) -> None:
        command = self.command
        command(op.QUEUE_FREE, "Return free raw command queue entries in rd.")
        command(op.COUNTER_OP, "Read the selected live or snapshotted counter in rd and apply requested updates.")

    def vector_commands(self, codes: MxGemminiEncoding, cfg: MxGemminiConfig) -> None:
        command = self.command

        @command.behavior(codes.VPU_EXEC)
        def vpu_exec(src1: Value, dst: Value, rows: Value, op: Value, broadcast: Value, immediate: Value) -> None:
            """Operate on BF16 scratchpad rows. Immediate is a BF16 scalar for operations 3 and 4.
            For operation 13 its low 14 bits name the row for sums. Row length zero means 1,024.
            """
            assume(not broadcast)

            def vector(row: Value) -> Tile:
                return Tile("scratchpad", row, rows=rows, format="bf16")

            rounding = SCALAR_VPU_ARITHMETIC.rounding
            if op == VPU_OPS.index("adds"):
                vector(dst)[:] = Result("adds", vector(src1), immediate,
                                           numerical=dict(operations=["add"], rounding=rounding))
            else:
                assume(op == VPU_OPS.index("muls"))
                vector(dst)[:] = Result("muls", vector(src1), immediate,
                                           numerical=dict(operations=["multiply"], rounding=rounding))

        writer = BlockWriter(
            memory="scratchpad", storage=cfg.scratchpad, source=BF16, source_format="bf16",
            scale=E8M0_SCALE, scale_format="scale_byte", multiple=SCALE_DMA_BYTES, limit=2048,
            mode_flag="codebook_enabled",
        )

        @command.behavior(codes.SPAD_REQUANT, name="spad_requant",
                requirement=f"M*N/{writer.scale.elements} must be a multiple of {writer.multiple} and at most {writer.limit}. "
                            "With lut set, this configuration has "
                            "a finder only for fp6 1 and alt 0. The command reads the live codebook flag (see "
                            "MX_LUT_DISABLE).")
        def requant(src: Value, dst: Value, scale_dram: Value, m: Value, n: Value, tiled: Value, fp4: Value,
                    fp6: Value, lut: Value, alt: Value, resident: Value, lut_log2_rows: Value) -> None:
            "Convert BF16 to block-scaled codes. Packed codes share bytes across adjacent rows."
            assume(not alt)
            table = None
            if lut:
                assume(fp6 and not fp4)
                book = last.mx_load_lut[2]
                table = dict(base=book.dram, count=book.books, bits=book.entry_bits,
                             log_rows=lut_log2_rows)
                encoding, codec = FP6_LUT, "e3m2_index"
            else:
                assume(not fp6)
                encoding, codec = (FP4_QUAD, "e2m1_via_e3m1") if fp4 else (FP8_SINGLE, "e4m3fn")

            writer.write(
                src, dst, scale_dram, shape=(m, n), encoding=encoding, codec=codec, table=table,
                code_format="operand" if encoding.elements_per_byte == 1 else "packed_byte",
                tile=cfg.dim if tiled else None, mirror="activation_scales" if resident else None,
            )


CATALOG = MxGemminiISA(CONFIG)
STATE = record({"mesh": CATALOG.mesh})
ISA = CATALOG.build()
UNRESOLVED = (
    "Loop slots describe configuration lifetimes. Internal command effects and optional-feature legality are not bound to public executable equations.",
)
