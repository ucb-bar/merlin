"""Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from merlin.contracts.isa.operands import (
    Operand,
    Registers,
    Tile,
    assume,
    last,
    matches,
    pool,
    record,
    rescale,
)
from merlin.contracts.isa.policy import forbid
from merlin.contracts.isa.rocc import InstructionCatalog
from merlin.contracts.isa.rocc_binding import (
    Fields,
    Formula,
    RoCCBinding,
    all_of,
    negate,
)

from .config import CONFIG as cfg
from .isa_encoding import GemminiEncoding

ONE = 0x3F800000  # binary32
WEIGHTS_STAY, RELU = 1, 1  # values of CONFIG.execute's dataflow and CONFIG.store's activation

# Whether a compiler for this design may emit the hardware loops.
HARDWARE_LOOP = forbid(
    "LOOP_WS and LOOP_CONV_WS hand tiling, local addressing and command order to the "
    "accelerator's own loop unrollers, which then issue MVIN, PRELOAD, COMPUTE and MVOUT "
    "commands no compiler planned or checked. A compiler for this design issues those "
    "commands itself. The loop instructions and their configuration commands stay in the ISA "
    "so programs that use them can be recognized."
)


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, **reads):
        return Tile("host", self.address, stride=self.setting.host_stride_bytes, **reads)


class Local(Operand):
    """The address selects scratchpad or accumulator and controls accumulation and readout."""

    @property
    def absent(self):
        """The address that names no tile. The RTL compares every one of these bits."""
        last_row = (1 << (cfg.scratchpad.rows - 1).bit_length()) - 1
        return matches(self, row=last_row, garbage=1, read_full=1, accumulate=1, is_accumulator=1)

    @property
    def adds(self):
        return self.is_accumulator and self.accumulate

    def tile(self, **layout):
        memory = "accumulator" if self.is_accumulator else "scratchpad"
        return Tile(memory, self.row, self.rows, self.columns, accumulate=self.adds, **layout)

    def write(self, value):
        """A load that is wider than the mesh continues `block_stride` rows further on."""
        self.tile(block_stride=self.setting.block_stride)[:] = value

    def read(self):
        """What a store sends. The accumulator's numbers are wider, and are scaled unless `read_full` is set."""
        store = last.store
        assert not self.read_full or self.columns <= cfg.mesh_dim, (
            "a store of full numbers must not be wider than the mesh"
        )
        assert not store.pool_stride or self.columns <= cfg.mesh_dim, (
            "a store that pools must not be wider than the mesh"
        )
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
            bank=cfg.accumulator.bank_rows,
        )


class Scratchpad(Local):
    def tile(self, **layout):
        assume(not self.is_accumulator)
        return super().tile(**layout)


class Accumulator(Local):
    def tile(self, **layout):
        assume(self.is_accumulator and not self.absent)
        return super().tile(**layout)


class GemminiISA(InstructionCatalog):
    """RoCC commands in decode order for the selected tile and memory sizes."""

    def __init__(self):
        super().__init__(encoding=GemminiEncoding, hardware_control=HARDWARE_LOOP)
        self.mesh = Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")  # holds the weights
        encoding = GemminiEncoding
        self.command = self.family(encoding.rocc)
        self.loop = self.family(encoding.rocc, hw_ctrl=True)

        self.configure(encoding.Config)
        self.transfers(encoding.Tiles)
        self.products(encoding.Tiles)
        self.matrix_loop(encoding.MatrixLoop)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.control(encoding.Control)

    def configure(self, config):
        configure = self.command(GemminiEncoding.CONFIG)

        @configure(config.execute)
        def execute(dataflow, transpose_a, transpose_b, strides_only):
            "Set dataflow, transpose, shifts and row strides."
            assume(dataflow == WEIGHTS_STAY and not transpose_a and not transpose_b and not strides_only)

        @configure(config.load, bank="state")
        def load(shrink, scale_bits, pixel_repeats):
            "Configure one of three move-in contexts."
            assume(pixel_repeats <= 1 and (scale_bits == ONE or not shrink))

        @configure(config.store)
        def store(pool_stride, pool_size, upper_padding, left_padding):
            "Set store stride, scale and pooling window. A size without a stride is another kind of store."
            if pool_stride:
                assume(pool_size and not upper_padding and not left_padding)
            else:
                assume(not pool_size)

        configure.fields(
            "normalization", "Set normalization constants.", config.normalization,
            availability="disabled",
            requirement="Normalization is unavailable in this ISA profile.",
        )

    def transfers(self, tiles):
        command = self.command
        # Decode priority and load context are independent.
        streams = (
            (tiles.MVIN2, last.load[1]),
            (tiles.MVIN, last.load[0]),
            (tiles.MVIN3, last.load[2]),
        )
        for instruction, stream in streams:
            @command(instruction)
            def move_in(host: Host[stream], destination: Local[stream]):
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

        @command(tiles.MVOUT)
        def mvout(host: Host[last.store], source: Local):
            "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
            host[:] = source

        command(
            tiles.STORE_SPAD, "Store to local scratchpad.",
            availability="disabled",
            requirement="STORE_SPAD is unavailable in this ISA profile.",
        )

    def products(self, tiles):
        command = self.command
        mesh = Tile("mesh")
        weights = Scratchpad("preload", last.preload)
        sums = Accumulator("destination", last.preload)

        def multiply(a, b):
            assume(b.absent)
            sums.tile(stride=last.execute.c_stride)[:] = a.tile(stride=last.execute.a_stride) @ mesh

        @command(tiles.COMPUTE_PRELOADED)
        def compute(a: Scratchpad, b: Local):
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            mesh[:] = weights.tile()
            multiply(a, b)

        @command(tiles.COMPUTE_ACCUMULATE)
        def compute_accumulate(a: Scratchpad, b: Local):
            "Multiply by the weights that are already in the mesh."
            assume(weights.absent)
            multiply(a, b)

        @command(tiles.PRELOAD, then=(tiles.COMPUTE_PRELOADED.name, tiles.COMPUTE_ACCUMULATE.name))
        def preload():
            "Name the weights to load and the rows that receive the next product."

    def matrix_loop(self, op):
        loop = self.loop
        loop(op.LOOP_WS, "Launch a weight-stationary matrix or residual loop.")
        loop(op.LOOP_WS_CONFIG_BOUNDS, "Set matrix tile counts and padding.")
        loop(op.LOOP_WS_CONFIG_ADDRS_AB, "Set a_address and b_address.")
        loop(op.LOOP_WS_CONFIG_ADDRS_DC, "Set d_address and c_address.")
        loop(op.LOOP_WS_CONFIG_STRIDES_AB, "Set a_stride and b_stride.")
        loop(op.LOOP_WS_CONFIG_STRIDES_DC, "Set d_stride and c_stride.")
        loop(op.LOOP_WS_CONFIG_SPAD_AB, "Set local A start and exclusive B end.")
        loop(
            op.LOOP_WS_CONFIG_SPAD_C, "Consume the selector.",
            availability="reserved",
            requirement="This selector has no payload or configuration update.",
        )

    def convolution_loop(self, op):
        loop = self.loop
        loop(op.LOOP_CONV_WS, "Launch a weight-stationary convolution.")
        loop(op.LOOP_CONV_WS_CONFIG_1, "Set tensor geometry.")
        loop(op.LOOP_CONV_WS_CONFIG_2, "Set pooling geometry and loop bounds.")
        loop(op.LOOP_CONV_WS_CONFIG_3, "Set kernel bounds and input padding.")
        loop(op.LOOP_CONV_WS_CONFIG_4, "Set bounds, dilation and tensor strides.")
        loop(op.LOOP_CONV_WS_CONFIG_5, "Set weight_address and output_address.")
        loop(op.LOOP_CONV_WS_CONFIG_6, "Set bias_address and input_address.")

    def control(self, op):
        command = self.command

        @command(op.FLUSH)
        def flush():
            "Invalidate frontend translations."

        command(
            op.CLKGATE_EN, "Set clock enable while idle.",
            availability="disabled",
            requirement="Clock control is unavailable in this ISA profile.",
        )
        command(op.COUNTER_OP, "Read and update a selected counter.")


gemmini = GemminiISA()
STATE = record({"mesh": gemmini.mesh})
ISA = gemmini.build()


def bind_products(binding):
    """Only unit-stride weight-stationary products have checked row effects."""
    execute = Fields(GemminiEncoding.Config.execute, scope="CONFIG_CMD.execute")
    preload = GemminiEncoding.Tiles.PRELOAD.registers
    dest = Fields(preload, operand="destination")
    prior = Fields(preload, scope="PRELOAD_CMD", operand="destination")
    ws = execute.dataflow == WEIGHTS_STAY
    unit = execute.c_stride == 1

    binding.command("PRELOAD_CMD", reads=("preload",), requires=all_of(ws, unit, dest.is_accumulator))
    binding.operation(
        "matmul",
        extra_reads=("b",),
        requires=all_of(
            ws, negate(execute.transpose_a), negate(execute.strides_only), unit, prior.is_accumulator,
        ),
    )


def bind_loads(binding):
    """Each move uses the last settings of its own load context."""
    load = Fields.bank(GemminiEncoding.Config.load)
    dest = Fields(GemminiEncoding.Tiles.load, operand="destination")
    binding.transfer(
        "move_in",
        requires=all_of(load.pixel_repeats <= 1, dest.rows <= Formula.symbol("sw.mesh_dim")),
        address_bits=Formula.symbol("config.DMA_ADDRESS_BITS"),
        broadcast_zero_stride=True,
        copy_when=all_of(negate(dest.is_accumulator), negate(dest.accumulate)),
        copy_fields=(load.shrink, load.scale_bits),
    )


def bind_stores(binding):
    """A zero row count encodes a full counter period. Pooling needs its own footprint."""
    store = Fields(GemminiEncoding.Config.store, scope="CONFIG_CMD.store")
    source = Fields(GemminiEncoding.Tiles.MVOUT.registers, operand="source")
    plain = all_of(store.pool_stride == 0, store.pool_size == 0)
    full = all_of(source.is_accumulator, source.read_full)
    binding.command("STORE_CMD", requires=plain)

    # Complete blocks use operand bytes. Only the last block can use full-width elements.
    period = 1 << GemminiEncoding.Tiles.rows.width
    width = Formula.symbol("sw.mesh_dim")
    blocks = (source.columns - 1) // width
    tail = (source.columns - 1) % width + 1
    prefix_bytes = blocks * width * Formula.symbol("bytes.operand")
    element_bytes = Formula.symbol("element_bytes")
    binding.write_rows(
        "STORE_CMD",
        when=plain,
        requires=source.columns > 0,
        rows=(source.rows + (period - 1)) % period + 1,
        row_bytes=prefix_bytes + tail * element_bytes,
        formats=((full, "accumulator"), (None, "operand")),
    )


def command_binding():
    """Match decoded instructions to RTL traffic for scheduling checks and CCA."""
    binding = RoCCBinding(
        word=GemminiEncoding.rocc,
        port="io_cmd_bits",
        object_base=0x80000000,
        extensions="imafdc",
        skip_calls=("printf", "putchar", "printMatrix", "printhex", "printstr", "sprintf", "vprintfmt"),
        stop_calls=("exit", "abort", "tohost_exit"),
    )
    binding.local_addresses(cfg.memories(), row="_row", select="_is_accumulator", garbage="_garbage")
    binding.roles(control=("FLUSH_CMD", "CLKGATE_EN", "COUNTER_OP"), move=("STORE_SPAD_CMD",))
    bind_products(binding)
    bind_loads(binding)
    bind_stores(binding)
    return binding.record()
