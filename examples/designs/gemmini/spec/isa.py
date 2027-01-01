"""Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, Unpack

from merlin.contracts.formulas import Symbols, all_of, negate, select
from merlin.contracts.isa import operands, rocc
from merlin.contracts.isa.control import CounterAccess, TranslationFlush
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import ProductMode
from merlin.contracts.isa.operands import Operand, Tile, Value, assume, last, own, pool
from merlin.contracts.isa.rocc import InstructionCatalog, InstructionFamily, family
from merlin.contracts.isa.rotations import rotate
from merlin.contracts.isa.row_interface import LocalAddress

from .config import CONFIG as cfg
from .isa_encoding import GemminiEncoding
from .nums import IDENTITY_SCALE, MATRIX

WEIGHTS_STAY = 1  # CONFIG.execute.dataflow
RELU = 1          # CONFIG.store.activation


class GemminiISA(InstructionCatalog):
    configuration = cfg
    encoding = GemminiEncoding
    padding = Padding()
    mesh = operands.Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")

    @family(encoding.Config, forms=encoding.CONFIG)
    def configure(command: rocc.Instruction, config: type[GemminiEncoding.Config]) -> None:
        @command(config.execute)
        def execute(
            dataflow: Value, transpose_a: Value, transpose_b: Value,
            strides_only: Value, a_stride: Value, c_stride: Value,
        ) -> None:
            "Set dataflow, transpose, shifts and row strides."
            if strides_only:
                operands.update_only(a_stride, c_stride)
            else:
                assume(dataflow == WEIGHTS_STAY and not (transpose_a and transpose_b))

        @command(config.load, bank="state")
        def load(shrink: Value, scale_bits: Value, pixel_repeats: Value) -> None:
            "Configure one of three move-in contexts."
            assume(pixel_repeats <= 1 and (scale_bits == IDENTITY_SCALE or not shrink))

        @command(config.store)
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Set store stride, scale and pooling window. A size without a stride is another kind of store."
            assume(bool(pool_stride) == bool(pool_size))

        command.fields(
            "normalization", "Set normalization constants.", config.normalization,
            availability="disabled", requirement="Normalization is unavailable in this ISA profile.",
        )

    @family(encoding.Tiles)
    def transfers(command: InstructionFamily, tiles: type[GemminiEncoding.Tiles]) -> None:
        # Decode priority and load context are independent.
        @command.variants((tiles.MVIN2, last.load[1]), (tiles.MVIN, last.load[0]), (tiles.MVIN3, last.load[2]))
        def move_in(host: Host, destination: Local) -> None:
            "Load a host tile into local rows. The accumulator can widen bytes and add to what is there, and never scales it."
            context = destination.setting
            widens = destination.is_accumulator and context.shrink
            assert not (widens and host.address == 0), (
                "a load of zeros reports more bytes than a widening load waits for"
            )
            # Accumulation across two bus words loses the carry between halves.
            rows = host.tile(null_is_zero=True, aligned=destination.adds, format="operand" if widens else None)
            plain = destination.is_accumulator or context.scale_bits == IDENTITY_SCALE
            # Beyond one mesh width the load continues block_stride rows further on.
            target = destination.tile(block_stride=context.block_stride)
            target[:] = rows if plain else operands.rescale(rows, context.scale_bits, to="operand")

        @command.instruction(tiles)
        def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
            "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
            store = host.setting
            source.check_store(store)
            rows = source.tile(block_stride=cfg.mesh_dim)
            if source.read_full or not source.is_accumulator:
                host[:] = rows
                return

            scaled = operands.rescale(rows, store.accumulator_scale_bits, to="operand", relu=store.activation == RELU)
            if store.pool_stride:
                # The reservation station stops checking addresses at the first bank boundary.
                scaled = pool(
                    scaled, size=store.pool_size, stride=store.pool_stride,
                    image=(store.out_rows, store.out_columns), out=(store.pool_out_rows, store.pool_out_columns),
                    line=store.pool_out_dim, zero_padding=(store.upper_padding, store.left_padding),
                    bank=cfg.accumulator.bank_rows,
                )
            host[:] = scaled

        command(tiles.STORE_SPAD, "Store to local scratchpad.", availability="disabled",
                requirement="STORE_SPAD is unavailable in this ISA profile.")

    @family(encoding.Tiles)
    def products(command: InstructionFamily, tiles: type[GemminiEncoding.Tiles]) -> None:
        mode = last.execute
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        sums = Local("destination", last.preload)

        def multiply(a: Local, b: Local) -> None:
            assume(LOCAL.absent(b))
            assume(not a.is_accumulator)
            assume(sums.is_accumulator and not LOCAL.absent(sums))
            lhs = a.tile(stride=mode.a_stride, transposed=mode.transpose_a)
            sums.tile(stride=mode.c_stride)[:] = lhs @ mesh

        @command.instruction(tiles, name="compute")
        def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            assume(not weights.is_accumulator)
            mesh[:] = weights.tile(transposed=mode.transpose_b)
            multiply(a, b)

        @command.instruction(tiles)
        def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
            "Multiply by the weights that are already in the mesh."
            assume(LOCAL.absent(weights))
            multiply(a, b)

        @command.instruction(tiles, then=(tiles.COMPUTE_PRELOADED, tiles.COMPUTE_ACCUMULATE))
        def PRELOAD() -> None:
            "Name the weights to load and the rows that receive the next product."

    # Each launch rotates two slots. Address, stride and geometry words persist.
    # LOOP_WS_CONFIG_SPAD_AB sets local bounds. LOOP_WS_CONFIG_SPAD_C is reserved.
    Matrix = encoding.MatrixLoop
    v = Symbols()
    all_skipped = all_of(v.skip_load_a, v.skip_load_b, v.skip_load_d, v.skip_execute, v.skip_store)

    # D advances only for host output. Compute and store can also advance locally.
    host_output = v.LOOP_WS_CONFIG_ADDRS_DC.c_address != 0
    advance_c = select(v.scratchpad_only, v.advance_accumulator, host_output)
    accumulators = rotate(
        "accumulator", rows=cfg.accumulator.rows,
        seed=all_of(negate(v.skip_load_d), host_output),
        product=all_of(negate(v.skip_execute), advance_c),
        store=all_of(negate(v.skip_store), advance_c),
    )

    matrix_loop = rocc.sequencer(
        Matrix, launch=Matrix.LOOP_WS, slots=2,
        progress=negate(all_skipped), rotation=accumulators,
    )
    Conv = encoding.ConvolutionLoop
    convolution_loop = rocc.sequencer(Conv, launch=Conv.LOOP_CONV_WS, slots=2)

    @family(encoding.Control)
    def control(command: InstructionFamily, op: type[GemminiEncoding.Control]) -> None:
        @command.instruction(op)
        def FLUSH() -> None:
            "Invalidate frontend translations."

        command(op.CLKGATE_EN, "Set clock enable while idle.", availability="disabled",
                requirement="Clock control is unavailable in this ISA profile.")
        command(op.COUNTER_OP, "Read and update a selected counter.")

    def issue_rules(self) -> None:
        raw = ProductMode(MATRIX, "raw")
        scaled = ProductMode(MATRIX, "scaled")
        pooled = ProductMode(MATRIX, "scaled", "byte_pool")
        self.issue.reductions("LOOP_WS", select=(own.full_c,), cases={(0,): scaled, (1,): raw})
        self.issue.reductions("LOOP_CONV_WS", select=(own.no_pool,), cases={(0,): pooled, (1,): scaled})
        self.issue.on("FLUSH", TranslationFlush())
        self.issue.on("COUNTER_OP", CounterAccess(
            bank="performance", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", read="before", after_update_drivers=("spike",),
        ))


class Host(Operand):
    def tile(self, **reads: Unpack[operands.HostOptions]) -> Tile:
        return Tile("host", self.address, stride=self.setting.host_stride_bytes, **reads)


# The comparator ignores the normalization command.
LOCAL = LocalAddress.from_tiles(
    GemminiEncoding.Tiles.base, row="row", select="is_accumulator", tags=("garbage", "read_full", "accumulate"),
)


class Local(Operand):
    @property
    def adds(self) -> Value:
        return self.is_accumulator and self.accumulate

    def tile(self, **layout: Unpack[operands.TileOptions]) -> Tile:
        memory = "accumulator" if self.is_accumulator else "scratchpad"
        return Tile(memory, self.row, self.rows, self.columns, accumulate=self.adds, **layout)

    def check_store(self, store: operands.Setting) -> None:
        fits = self.columns <= cfg.mesh_dim
        assert not self.read_full or fits, "a store of full numbers must not be wider than the mesh"
        assert not store.pool_stride or fits, "a store that pools must not be wider than the mesh"
        # Normalization can suppress writes. Both normalization and IGELU
        # need a different accumulator equation even on full-width reads.
        assume(not self.norm_command and store.activation <= RELU)
        assume(not store.pool_stride or self.is_accumulator and not self.read_full)


CATALOG = GemminiISA()
STATE = {"mesh": CATALOG.mesh}
ISA = CATALOG.build()
UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
