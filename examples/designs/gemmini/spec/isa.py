"""Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from merlin.contracts.isa.operands import Operand, Registers, Tile, assume, last, matches, pool, record, rescale
from merlin.contracts.isa.rocc import InstructionCatalog

from .config import GemminiConfig
from .isa_encoding import GemminiEncoding

cfg = GemminiConfig()
ONE = 0x3F800000  # binary32
WEIGHTS_STAY, RELU = 1, 1  # values of CONFIG.execute's dataflow and CONFIG.store's activation

# Whether a compiler for this design may emit the hardware loops.
HARDWARE_LOOP = {
    "policy": "forbidden",
    "reason": "LOOP_WS and LOOP_CONV_WS hand tiling, local addressing and command order to the "
              "accelerator's own loop unrollers, which then issue MVIN, PRELOAD, COMPUTE and MVOUT "
              "commands no compiler planned or checked. A compiler for this design issues those "
              "commands itself. The loop instructions and their configuration commands stay in the ISA "
              "so programs that use them can be recognized.",
}


class Host(Operand):
    """Rows in host memory. The last CONFIG of the stream says how far apart they are."""

    def tile(self, **reads):
        return Tile("host", self.address, stride=self.setting.host_stride_bytes, **reads)


class Local(Operand):
    """Rows of the scratchpad or the accumulator. The flags in the address say which, and how the accumulator is used."""

    @property
    def absent(self):
        """The address that names no tile. The RTL compares every one of these bits."""
        return matches(self, row=(1 << (cfg.scratchpad_rows - 1).bit_length()) - 1, garbage=1, read_full=1, accumulate=1,
                       is_accumulator=1)

    @property
    def adds(self):
        return self.is_accumulator and self.accumulate

    def tile(self, **layout):
        return Tile("accumulator" if self.is_accumulator else "scratchpad", self.row, self.rows, self.columns,
                    accumulate=self.adds, **layout)

    def write(self, value):
        """A load that is wider than the mesh continues `block_stride` rows further on."""
        self.tile(block_stride=self.setting.block_stride)[:] = value

    def read(self):
        """What a store sends. The accumulator's numbers are wider, and are scaled unless `read_full` is set."""
        store = last.store
        assert not self.read_full or self.columns <= cfg.mesh_dim, "a store of full numbers must not be wider than the mesh"
        assert not store.pool_stride or self.columns <= cfg.mesh_dim, "a store that pools must not be wider than the mesh"
        assume(not store.pool_stride or self.is_accumulator and not self.read_full)
        rows = self.tile(block_stride=cfg.mesh_dim)
        if self.read_full or not self.is_accumulator:
            return rows
        scaled = rescale(rows, store.accumulator_scale_bits, to="operand", relu=store.activation == RELU)
        if not store.pool_stride:
            return scaled
        # The reservation station compares addresses only up to the end of the bank that the first row is in.
        return pool(scaled, size=store.pool_size, stride=store.pool_stride, image=(store.out_rows, store.out_columns),
                    out=(store.pool_out_rows, store.pool_out_columns), line=store.pool_out_dim,
                    bank=cfg.accumulator_rows // cfg.accumulator_banks)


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

    def __init__(self, cfg):
        super().__init__()
        self.mesh = Registers(1, cfg.mesh_dim, cfg.mesh_dim, "operand")  # holds the weights
        encoding = GemminiEncoding(cfg.mesh_dim, cfg.scratchpad_rows, cfg.accumulator_rows)
        self.command = self.family(encoding.rocc)
        self.config_and_tiles(encoding.config, encoding.tiles)
        self.matrix_loop(encoding.matrix)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.control(encoding.Control)
        self.compiler_policy(HARDWARE_LOOP, *(i.name for i in self.instructions if i.name.startswith("LOOP_")))

    def register_pair(self, mnemonic, funct, rs1, rs2):
        self.command(mnemonic, f"Set {rs1} and {rs2}.", funct=funct, operands=GemminiEncoding.host_pair(rs1, rs2))

    def config_and_tiles(self, config, tiles):
        command, mesh = self.command, Tile("mesh")
        configure = command("CONFIG", funct=0)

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
            assume(pool_size and not upper_padding and not left_padding if pool_stride else not pool_size)

        configure.fields("normalization", "Set normalization constants.", config.normalization, availability="disabled",
                         requirement="Normalization is unavailable in this ISA profile.")

        for mnemonic, funct, stream in (("MVIN2", 1, last.load[1]), ("MVIN", 2, last.load[0]), ("MVIN3", 14, last.load[2])):
            @command(mnemonic, funct=funct, operands=tiles.move_in)
            def move_in(host: Host[stream], destination: Local[stream]):
                "Load a host tile into local rows. The accumulator can widen bytes and add to what is there, and never scales it."
                # The bus adds each half of a number that crosses two words by itself, and loses the carry.
                widens = destination.is_accumulator and stream.shrink
                assert not (widens and host.address == 0), "a load of zeros reports more bytes than a widening load waits for"
                rows = host.tile(null_is_zero=True, aligned=destination.adds, format="operand" if widens else None)
                plain = destination.is_accumulator or stream.scale_bits == ONE
                destination[:] = rows if plain else rescale(rows, stream.scale_bits, to="operand")

        @command("MVOUT", funct=3, operands=tiles.move_out)
        def mvout(host: Host[last.store], source: Local):
            "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
            host[:] = source

        command("STORE_SPAD", "Store to local scratchpad.", funct=23, operands=tiles.store_scratchpad,
                availability="disabled", requirement="STORE_SPAD is unavailable in this ISA profile.")

        weights, sums = Scratchpad("preload", last.preload), Accumulator("destination", last.preload)

        def multiply(a, b):
            assume(b.absent)
            sums.tile(stride=last.execute.c_stride)[:] = a.tile(stride=last.execute.a_stride) @ mesh

        @command("COMPUTE_PRELOADED", funct=4, operands=tiles.compute)
        def compute(a: Scratchpad, b: Local):
            "Load the weights PRELOAD named into the mesh, then multiply by them."
            mesh[:] = weights.tile()
            multiply(a, b)

        @command("COMPUTE_ACCUMULATE", funct=5, operands=tiles.compute)
        def compute_accumulate(a: Scratchpad, b: Local):
            "Multiply by the weights that are already in the mesh."
            assume(weights.absent)
            multiply(a, b)

        @command("PRELOAD", funct=6, operands=tiles.preload, then=("COMPUTE_PRELOADED", "COMPUTE_ACCUMULATE"))
        def preload():
            "Name the weights to load and the rows that receive the next product."

    def matrix_loop(self, encoding):
        command = self.command
        command("LOOP_WS", "Launch a weight-stationary matrix or residual loop.", funct=8, operands=encoding.launch)
        command("LOOP_WS_CONFIG_BOUNDS", "Set matrix tile counts and padding.", funct=9, operands=encoding.bounds)
        self.register_pair("LOOP_WS_CONFIG_ADDRS_AB", 10, "a_address", "b_address")
        self.register_pair("LOOP_WS_CONFIG_ADDRS_DC", 11, "d_address", "c_address")
        self.register_pair("LOOP_WS_CONFIG_STRIDES_AB", 12, "a_stride", "b_stride")
        self.register_pair("LOOP_WS_CONFIG_STRIDES_DC", 13, "d_stride", "c_stride")
        command("LOOP_WS_CONFIG_SPAD_AB", "Set local A start and exclusive B end.", funct=24,
                operands=encoding.scratchpad_bounds)
        command("LOOP_WS_CONFIG_SPAD_C", "Consume the selector.", funct=25, operands=GemminiEncoding.none,
                availability="reserved", requirement="This selector has no payload or configuration update.")

    def convolution_loop(self, encoding):
        command = self.command
        command("LOOP_CONV_WS", "Launch a weight-stationary convolution.", funct=15, operands=encoding.launch)
        command("LOOP_CONV_WS_CONFIG_1", "Set tensor geometry.", funct=16, operands=encoding.tensor_shape)
        command("LOOP_CONV_WS_CONFIG_2", "Set pooling geometry and loop bounds.", funct=17,
                operands=encoding.pool_bounds)
        command("LOOP_CONV_WS_CONFIG_3", "Set kernel bounds and input padding.", funct=18,
                operands=encoding.kernel_bounds)
        command("LOOP_CONV_WS_CONFIG_4", "Set bounds, dilation and tensor strides.", funct=19,
                operands=encoding.tensor_strides)
        self.register_pair("LOOP_CONV_WS_CONFIG_5", 20, "weight_address", "output_address")
        self.register_pair("LOOP_CONV_WS_CONFIG_6", 21, "bias_address", "input_address")

    def control(self, encoding):
        command = self.command

        @command("FLUSH", funct=7, operands=encoding.flush)
        def flush():
            "Invalidate frontend translations."

        command("CLKGATE_EN", "Set clock enable while idle.", funct=22, operands=encoding.clock_gate,
                availability="disabled", requirement="Clock control is unavailable in this ISA profile.")
        command("COUNTER_OP", "Read and update a selected counter.", funct=126, operands=encoding.counter)


gemmini = GemminiISA(cfg)
STATE = record({"mesh": gemmini.mesh})
ISA = gemmini.build()
