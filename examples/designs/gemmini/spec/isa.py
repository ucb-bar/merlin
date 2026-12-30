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
from .nums import IDENTITY_SCALE, MATRIX

WEIGHTS_STAY = 1  # CONFIG.execute.dataflow
RELU = 1          # CONFIG.store.activation


class GemminiISA(InstructionCatalog):
    """RoCC commands in decode order for the selected tile and memory sizes."""

    configuration = cfg
    encoding = GemminiEncoding
    padding = Padding()
    mesh = Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")

    @family(encoding.Config, forms=encoding.CONFIG)
    @staticmethod
    def configure(command: Instruction, config: type[GemminiEncoding.Config]) -> None:
        @command(config.execute)
        def execute(
            dataflow: Value, transpose_a: Value, transpose_b: Value,
            strides_only: Value, a_stride: Value, c_stride: Value,
        ) -> None:
            "Set dataflow, transpose, shifts and row strides."
            if strides_only:
                update_only(a_stride, c_stride)
            else:
                assume(dataflow == WEIGHTS_STAY and not (transpose_a and transpose_b))

        @command(config.load, bank="state")
        def load(shrink: Value, scale_bits: Value, pixel_repeats: Value) -> None:
            "Configure one of three move-in contexts."
            assume(pixel_repeats <= 1 and (scale_bits == IDENTITY_SCALE or not shrink))

        @command(config.store)
        def store(pool_stride: Value, pool_size: Value) -> None:
            "Set store stride, scale and pooling window. A size without a stride is another kind of store."
            # A pooling store needs both fields. An ordinary store clears both.
            if pool_stride:
                assume(pool_size)
            else:
                assume(not pool_size)

        command.fields(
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
            # Accumulation across two bus words loses the carry between halves.
            context = destination.setting
            widens = destination.is_accumulator and context.shrink
            assert not (widens and host.address == 0), (
                "a load of zeros reports more bytes than a widening load waits for"
            )
            rows = host.tile(null_is_zero=True, aligned=destination.adds, format="operand" if widens else None)
            plain = destination.is_accumulator or context.scale_bits == IDENTITY_SCALE
            destination[:] = rows if plain else rescale(rows, context.scale_bits, to="operand")

        @command.instruction(tiles)
        def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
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

        @command.instruction(tiles, name="compute")
        def COMPUTE_PRELOADED(a: Scratchpad, b: Local) -> None:
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            mesh[:] = weights.tile(transposed=last.execute.transpose_b)
            multiply(a, b)

        @command.instruction(tiles)
        def COMPUTE_ACCUMULATE(a: Scratchpad, b: Local) -> None:
            "Multiply by the weights that are already in the mesh."
            assume(weights.absent)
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

    matrix_loop = sequencer(
        Matrix, launch=Matrix.LOOP_WS, slots=2,
        progress=negate(all_skipped), rotation=accumulators,
        bounds=Matrix.LOOP_WS_CONFIG_BOUNDS,
        operands=Matrix.LOOP_WS_CONFIG_ADDRS_AB,
        result=Matrix.LOOP_WS_CONFIG_ADDRS_DC,
        operand_strides=Matrix.LOOP_WS_CONFIG_STRIDES_AB,
        result_stride=Matrix.LOOP_WS_CONFIG_STRIDES_DC,
    )

    Conv = encoding.ConvolutionLoop
    convolution_loop = sequencer(
        Conv, launch=Conv.LOOP_CONV_WS, slots=2,
        image=Conv.LOOP_CONV_WS_CONFIG_1,
        tile=Conv.LOOP_CONV_WS_CONFIG_2,
        kernel=Conv.LOOP_CONV_WS_CONFIG_3,
        strides=Conv.LOOP_CONV_WS_CONFIG_4,
        outputs=Conv.LOOP_CONV_WS_CONFIG_5,
        inputs=Conv.LOOP_CONV_WS_CONFIG_6,
    )

    @family(encoding.Control)
    @staticmethod
    def control(command: InstructionFamily, op: type[GemminiEncoding.Control]) -> None:
        @command.instruction(op)
        def FLUSH() -> None:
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


# Operand access rules shared by the instructions above.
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
        """Scratchpad and full-width stores bypass both scaling and pooling."""
        self.check_store()
        rows = self.tile(block_stride=cfg.mesh_dim)
        if self.read_full or not self.is_accumulator:
            return rows

        store = last.store
        scaled = rescale(rows, store.accumulator_scale_bits, to="operand", relu=store.activation == RELU)
        return self.pooled(scaled) if store.pool_stride else scaled

    def check_store(self) -> None:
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

    def pooled(self, scaled: Result) -> Result:
        # The reservation station stops checking addresses at the first bank boundary.
        store = last.store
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


CATALOG = GemminiISA()
STATE = record({"mesh": CATALOG.mesh})
ISA = CATALOG.build()
UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
