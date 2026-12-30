"""Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from typing import Annotated, Unpack

from merlin.contracts.formulas import Symbols, all_of, negate, select
from merlin.contracts.isa.control import CounterAccess, TranslationFlush
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import ProductMode
from merlin.contracts.isa.operands import (
    HostOptions,
    Operand,
    Registers,
    Result,
    Tile,
    TileOptions,
    Value,
    assume,
    last,
    own,
    pool,
    record,
    rescale,
    update_only,
)
from merlin.contracts.isa.rocc import (
    Instruction,
    InstructionCatalog,
    InstructionFamily,
    family,
    sequencer,
)
from merlin.contracts.isa.rotations import rotate
from merlin.contracts.isa.row_interface import LocalAddress

from .config import CONFIG as cfg
from .isa_encoding import ROW_BITS, GemminiEncoding
from .nums import MATRIX

ONE = 0x3F800000  # binary32
WEIGHTS_STAY, RELU = 1, 1  # values of CONFIG.execute's dataflow and CONFIG.store's activation


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, **reads: Unpack[HostOptions]) -> Tile:
        return Tile("host", self.address, stride=self.setting.host_stride_bytes, **reads)


LOCAL = LocalAddress.tagged(
    "row", "is_accumulator",
    row=(1 << ROW_BITS) - 1, garbage=1, read_full=1, accumulate=1, is_accumulator=1,
)


class Local(Operand):
    """The address selects scratchpad or accumulator and controls accumulation and readout."""

    @property
    def absent(self) -> Value:
        """The address that names no tile. The RTL compares every one of these bits."""
        return LOCAL.absent(self)

    @property
    def adds(self) -> Value:
        return self.is_accumulator and self.accumulate

    def tile(self, **layout: Unpack[TileOptions]) -> Tile:
        memory = "accumulator" if self.is_accumulator else "scratchpad"
        return Tile(memory, self.row, self.rows, self.columns, accumulate=self.adds, **layout)

    def write(self, value: Operand | Tile | Result) -> None:
        """A load that is wider than the mesh continues `block_stride` rows further on."""
        self.tile(block_stride=self.setting.block_stride)[:] = value

    def read(self) -> Tile | Result:
        """What a store sends. The accumulator's numbers are wider, and are scaled unless `read_full` is set."""
        store = last.store
        assert not self.read_full or self.columns <= cfg.mesh_dim, (
            "a store of full numbers must not be wider than the mesh"
        )
        assert not store.pool_stride or self.columns <= cfg.mesh_dim, (
            "a store that pools must not be wider than the mesh"
        )
        # A normalization command may suppress the write. IGELU and normalization
        # require a different accumulator equation even on a full-width readout.
        assume(not self.norm_command and store.activation <= RELU)
        assume(not store.pool_stride or self.is_accumulator and not self.read_full)
        rows = self.tile(block_stride=cfg.mesh_dim)
        if self.read_full or not self.is_accumulator:
            return rows
        scaled = rescale(rows, store.accumulator_scale_bits, to="operand", relu=store.activation == RELU)
        if not store.pool_stride:
            return scaled
        # The reservation station compares addresses only up to the end of the bank that the first row is in.
        return pool(
            scaled,
            size=store.pool_size,
            stride=store.pool_stride,
            image=(store.out_rows, store.out_columns),
            out=(store.pool_out_rows, store.pool_out_columns),
            line=store.pool_out_dim,
            zero_padding=(store.upper_padding, store.left_padding),
            bank=cfg.accumulator.bank_rows,
        )


class Scratchpad(Local):
    def tile(self, **layout: Unpack[TileOptions]) -> Tile:
        assume(not self.is_accumulator)
        return super().tile(**layout)


class Accumulator(Local):
    def tile(self, **layout: Unpack[TileOptions]) -> Tile:
        assume(self.is_accumulator and not self.absent)
        return super().tile(**layout)


class GemminiISA(InstructionCatalog):
    """RoCC commands in decode order for the selected tile and memory sizes."""

    # gemmini.h passes GARBAGE_ADDR for an absent mesh operand. LocalAddr.is_garbage
    # ignores the gap inside this exact address. Other address and extent gaps stay zero.
    padding = Padding(all_ones={
        (name, form, reg): 0xFFFFFFFF
        for name, form in (("PRELOAD", "preload"), ("COMPUTE_PRELOADED", "compute"),
                           ("COMPUTE_ACCUMULATE", "compute_accumulate"))
        for reg in ("rs1", "rs2")
    })

    encoding = GemminiEncoding
    mesh = Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")

    @family(encoding.Config, forms=encoding.CONFIG)
    @staticmethod
    def configure(configure: Instruction, config: type[GemminiEncoding.Config]) -> None:
        @configure(config.execute)
        def execute(dataflow: Value, transpose_a: Value, transpose_b: Value, strides_only: Value,
                    a_stride: Value, c_stride: Value) -> None:
            "Set dataflow, transpose, shifts and row strides."
            if strides_only:
                update_only(a_stride, c_stride)
            else:
                assume(dataflow == WEIGHTS_STAY and not (transpose_a and transpose_b))

        @configure(config.load, bank="state")
        def load(shrink: Value, scale_bits: Value, pixel_repeats: Value) -> None:
            "Configure one of three move-in contexts."
            assume(pixel_repeats <= 1 and (scale_bits == ONE or not shrink))

        @configure(config.store)
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Set store stride, scale and pooling window. A size without a stride is another kind of store."
            if pool_stride:
                assume(pool_size)
            else:
                assume(not pool_size)

        configure.fields(
            "normalization", "Set normalization constants.", config.normalization,
            availability="disabled",
            requirement="Normalization is unavailable in this ISA profile.",
        )

    @family(encoding.Tiles)
    @staticmethod
    def transfers(command: InstructionFamily, tiles: type[GemminiEncoding.Tiles]) -> None:
        # Decode priority and load context are independent.
        @command.variants(
            (tiles.MVIN2, last.load[1]),
            (tiles.MVIN, last.load[0]),
            (tiles.MVIN3, last.load[2]),
        )
        def move_in(host: Host, destination: Local) -> None:
            "Load a host tile into local rows. The accumulator can widen bytes and add to what is there, and never scales it."
            # The bus adds each half of a number that crosses two words by itself, and loses the carry.
            context = destination.setting
            widens = destination.is_accumulator and context.shrink
            assert not (widens and host.address == 0), (
                "a load of zeros reports more bytes than a widening load waits for"
            )
            rows = host.tile(null_is_zero=True, aligned=destination.adds, format="operand" if widens else None)
            plain = destination.is_accumulator or context.scale_bits == ONE
            destination[:] = rows if plain else rescale(rows, context.scale_bits, to="operand")

        @command.behavior(tiles.MVOUT)
        def mvout(host: Annotated[Host, last.store], source: Local) -> None:
            "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
            host[:] = source

        command(
            tiles.STORE_SPAD, "Store to local scratchpad.",
            availability="disabled",
            requirement="STORE_SPAD is unavailable in this ISA profile.",
        )

    @family(encoding.Tiles)
    @staticmethod
    def products(command: InstructionFamily, tiles: type[GemminiEncoding.Tiles]) -> None:
        mesh = Tile("mesh")
        weights = Scratchpad("preload", last.preload)
        sums = Accumulator("destination", last.preload)

        def multiply(a: Scratchpad, b: Local) -> None:
            assume(b.absent)
            lhs = a.tile(stride=last.execute.a_stride, transposed=last.execute.transpose_a)
            sums.tile(stride=last.execute.c_stride)[:] = lhs @ mesh

        @command.behavior(tiles.COMPUTE_PRELOADED)
        def compute(a: Scratchpad, b: Local) -> None:
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            mesh[:] = weights.tile(transposed=last.execute.transpose_b)
            multiply(a, b)

        @command.behavior(tiles.COMPUTE_ACCUMULATE)
        def compute_accumulate(a: Scratchpad, b: Local) -> None:
            "Multiply by the weights that are already in the mesh."
            assume(weights.absent)
            multiply(a, b)

        @command.behavior(tiles.PRELOAD, then=(tiles.COMPUTE_PRELOADED, tiles.COMPUTE_ACCUMULATE))
        def preload() -> None:
            "Name the weights to load and the rows that receive the next product."

    # Each launch rotates two slots. Address, stride and geometry words persist.
    Matrix = encoding.MatrixLoop
    flags = Symbols()
    host_output = flags.LOOP_WS_CONFIG_ADDRS_DC.c_address != 0
    next_output = select(flags.scratchpad_only, flags.advance_accumulator, host_output)
    matrix_loop = sequencer(
        Matrix, launch=Matrix.LOOP_WS, slots=2,
        # LoopMatmul can retire only after at least one stage accepts a request.
        progress=negate(all_of(flags.skip_load_a, flags.skip_load_b, flags.skip_load_d,
                               flags.skip_execute, flags.skip_store)),
        # Each stage advances its own accumulator base only on an accepted request.
        rotation=rotate(
            "accumulator", rows=cfg.accumulator.rows,
            seed=all_of(negate(flags.skip_load_d), host_output),
            product=all_of(negate(flags.skip_execute), next_output),
            store=all_of(negate(flags.skip_store), next_output),
        ),
        bounds=Matrix.LOOP_WS_CONFIG_BOUNDS,
        operands=Matrix.LOOP_WS_CONFIG_ADDRS_AB, results=Matrix.LOOP_WS_CONFIG_ADDRS_DC,
        input_strides=Matrix.LOOP_WS_CONFIG_STRIDES_AB, output_strides=Matrix.LOOP_WS_CONFIG_STRIDES_DC,
    )

    Conv = encoding.ConvolutionLoop
    convolution_loop = sequencer(
        Conv, launch=Conv.LOOP_CONV_WS, slots=2,
        image=Conv.LOOP_CONV_WS_CONFIG_1, tile=Conv.LOOP_CONV_WS_CONFIG_2,
        kernel=Conv.LOOP_CONV_WS_CONFIG_3, strides=Conv.LOOP_CONV_WS_CONFIG_4,
        outputs=Conv.LOOP_CONV_WS_CONFIG_5, inputs=Conv.LOOP_CONV_WS_CONFIG_6,
    )

    @family(encoding.Control)
    @staticmethod
    def control(command: InstructionFamily, op: type[GemminiEncoding.Control]) -> None:
        @command.behavior(op.FLUSH)
        def flush() -> None:
            "Invalidate frontend translations."

        command(
            op.CLKGATE_EN, "Set clock enable while idle.",
            availability="disabled",
            requirement="Clock control is unavailable in this ISA profile.",
        )
        command(op.COUNTER_OP, "Read and update a selected counter.")

    def issue_rules(self) -> None:
        # The sequencers change data movement and readout. Both use the same signed array.
        self.issue.reductions(
            "LOOP_WS", select=(own.full_c,),
            cases={(0,): ProductMode(MATRIX, "scaled"), (1,): ProductMode(MATRIX, "raw")},
        )
        self.issue.reductions(
            "LOOP_CONV_WS", select=(own.no_pool,),
            cases={(0,): ProductMode(MATRIX, "scaled", "byte_pool"), (1,): ProductMode(MATRIX, "scaled")},
        )
        self.issue.on("FLUSH", TranslationFlush(skip="skip"))
        self.issue.on("COUNTER_OP", CounterAccess(
            bank="performance", index="index", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", configure="configure", event="event", external="external",
            read="before", after_update_drivers=("spike",),
        ))


CATALOG = GemminiISA()
STATE = record({"mesh": CATALOG.mesh})
ISA = CATALOG.build()
UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
