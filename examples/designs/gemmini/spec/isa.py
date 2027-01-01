"""Gemmini RoCC instructions. The encoding determines decode order."""

from typing import Annotated, Unpack

from merlin.contracts.formulas import Symbols, select
from merlin.contracts.isa import operands
from merlin.contracts.isa.control import CounterAccess, TranslationFlush
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import ProductMode, disabled
from merlin.contracts.isa.operands import Payload, Tile, Value, assume, last, own, pool
from merlin.contracts.isa.rocc import InstructionCatalog, family
from merlin.contracts.isa.rotations import rotate

from .config import CONFIG as cfg
from .isa_encoding import GemminiEncoding
from .nums import IDENTITY_SCALE, MATRIX

WEIGHTS_STAY = 1  # CONFIG.execute.dataflow
RELU = 1          # CONFIG.store.activation


class GemminiISA(InstructionCatalog, encoding=GemminiEncoding):
    configuration = cfg
    padding = Padding()
    STORE_SPAD = disabled("STORE_SPAD is unavailable in this ISA profile.", effect="Store to local scratchpad.")
    CLKGATE_EN = disabled("Clock control is unavailable in this ISA profile.", effect="Set clock enable while idle.")
    mesh = operands.Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")

    class CONFIG(Payload):
        def execute(cmd: Payload) -> None:
            "Set dataflow, transpose, shifts and row strides."
            if cmd.strides_only:
                operands.update_only(cmd.a_stride, cmd.c_stride)
            else:
                assume(cmd.dataflow == WEIGHTS_STAY)
                assume(not (cmd.transpose_a and cmd.transpose_b))

        @operands.form(bank="state")
        def load(cmd: Payload) -> None:
            "Configure one of three move-in contexts."
            assume(cmd.pixel_repeats <= 1 and (cmd.scale_bits == IDENTITY_SCALE or not cmd.shrink))

        def store(cmd: Payload) -> None:
            "Set store stride, scale and pooling window. A size without a stride is another kind of store."
            assume(bool(cmd.pool_stride) == bool(cmd.pool_size))

        normalization = disabled("Normalization is unavailable in this ISA profile.", effect="Set normalization constants.")

    @family
    def transfers(self, op: GemminiEncoding) -> None:
        command = self.command

        @command.variants(op.MVIN, op.MVIN2, op.MVIN3, bank=last.load, name="move_in")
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

        @command.instruction()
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

    @family
    def products(self, op: GemminiEncoding) -> None:
        command = self.command
        command.latch(op.PRELOAD, "Name the weights to load and the rows that receive the next product.",
                      then=(op.COMPUTE_PRELOADED, op.COMPUTE_ACCUMULATE))
        mode = last.execute
        mesh = Tile("mesh")
        weights = Local("preload", last.preload)
        destination = Local("destination", last.preload)

        def multiply(a: Local, b: Local) -> None:
            assume(op.rocc.local.absent(b))
            assume(not a.is_accumulator)
            assume(destination.is_accumulator and not op.rocc.local.absent(destination))
            A = a.tile(stride=mode.a_stride, transposed=mode.transpose_a)
            C = destination.tile(stride=mode.c_stride)
            C[:] = A @ mesh

        @command.instruction(name="compute")
        def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            assume(not weights.is_accumulator)
            mesh[:] = weights.tile(transposed=mode.transpose_b)
            multiply(a, b)

        @command.instruction()
        def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
            "Multiply by the weights that are already in the mesh."
            assume(op.rocc.local.absent(weights))
            multiply(a, b)

    @family
    def loop_controllers(self, op: GemminiEncoding) -> None:
        # Each launch rotates two slots. Address, stride and geometry words persist.
        # LOOP_WS_CONFIG_SPAD_AB sets local bounds. LOOP_WS_CONFIG_SPAD_C is reserved.
        v, flag = Symbols(), Symbols(flags=True)
        all_skipped = flag.skip_load_a & flag.skip_load_b & flag.skip_load_d & flag.skip_execute & flag.skip_store

        # D advances only for host output. Compute and store can also advance locally.
        host_output = v.LOOP_WS_CONFIG_ADDRS_DC.c_address != 0
        advance_c = select(flag.scratchpad_only, flag.advance_accumulator, host_output)
        accumulators = rotate(
            "accumulator", rows=cfg.accumulator.rows,
            seed=~flag.skip_load_d & host_output,
            product=~flag.skip_execute & advance_c,
            store=~flag.skip_store & advance_c,
        )

        matrix, conv = op.MatrixLoop, op.ConvolutionLoop
        self.sequencer(
            matrix, launch=matrix.LOOP_WS, slots=2, fields_only=True, progress=~all_skipped, rotation=accumulators,
        )
        self.sequencer(conv, launch=conv.LOOP_CONV_WS, slots=2, fields_only=True)

    @family
    def control(self, op: GemminiEncoding) -> None:
        command = self.command
        @command.instruction(issue=TranslationFlush())
        def FLUSH() -> None:
            "Invalidate frontend translations."

        command(op.COUNTER_OP, "Read and update a selected counter.", issue=CounterAccess(
            bank="performance", reset="reset_counters", release="reset_snapshot",
            capture="snapshot", read="before", after_update_drivers=("spike",),
        ))

        raw = ProductMode(MATRIX, "raw")
        scaled = ProductMode(MATRIX, "scaled")
        pooled = ProductMode(MATRIX, "scaled", "byte_pool")
        self.issue.reductions("LOOP_WS", select=(own.full_c,), cases={(0,): scaled, (1,): raw})
        self.issue.reductions("LOOP_CONV_WS", select=(own.no_pool,), cases={(0,): pooled, (1,): scaled})


class Host(operands.Operand):
    def tile(self, **reads: Unpack[operands.HostOptions]) -> Tile:
        return Tile("host", self.address, stride=self.setting.host_stride_bytes, **reads)


class Local(operands.Operand):
    @property
    def adds(self) -> Value:
        return self.is_accumulator and self.accumulate

    def tile(self, **layout: Unpack[operands.TileOptions]) -> Tile:
        memory = "accumulator" if self.is_accumulator else "scratchpad"
        return Tile(memory, self.row, self.rows, self.columns, accumulate=self.adds, **layout)

    def check_store(self, store: Payload) -> None:
        fits = self.columns <= cfg.mesh_dim
        assert not self.read_full or fits, "a store of full numbers must not be wider than the mesh"
        assert not store.pool_stride or fits, "a store that pools must not be wider than the mesh"
        # Normalization can suppress writes. Both normalization and IGELU
        # need a different accumulator equation even on full-width reads.
        assume(not self.norm_command and store.activation <= RELU)
        assume(not store.pool_stride or self.is_accumulator and not self.read_full)


UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
