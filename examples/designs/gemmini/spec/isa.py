"""Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from dataclasses import dataclass

from merlin.contracts.isa.encoding import validate_modes

from . import isa_operations as state
from .config import GemminiConfig
from .isa_encoding import GemminiEncoding, SourceRegisters
from .nums import ACCUMULATOR_BITS, OPERAND_BITS

# Whether a compiler for this design may emit the hardware loops.
HARDWARE_LOOP = {
    "policy": "forbidden",
    "reason": "LOOP_WS and LOOP_CONV_WS hand tiling, local addressing and command order to the "
              "accelerator's own loop unrollers, which then issue MVIN, PRELOAD, COMPUTE and MVOUT "
              "commands no compiler planned or checked. A compiler for this design issues those "
              "commands itself. The loop instructions and their configuration commands stay in the ISA "
              "so programs that use them can be recognized.",
}


@dataclass(frozen=True)
class Form:
    """One interpretation of the source registers."""
    name: str
    effect: str
    registers: SourceRegisters
    availability: str | None = None
    requirement: str | None = None
    writes: tuple = ()  # the CSR fields it sets

    def record(self):
        row = {"name": self.name, "effect": self.effect, "registers": self.registers.records(),
               "selector": self.registers.selector_record(), "requirement": self.requirement}
        if self.writes:
            row["csr_writes"] = list(self.writes)
        if self.availability:
            row["availability"] = self.availability
        return row


@dataclass(frozen=True)
class Instruction:
    name: str
    form: object
    funct: int
    payloads: tuple

    def record(self, priority, compiler_use=None):
        mask, match = self.form.word(self.funct)
        row = {
            "id": self.name, "priority": priority, "encoding": "word", "width": 32, "mask": mask, "match": match,
            "operands": [field.record() for field in self.form.operands()], "operand_domains": [],
            "register_operands": [register.record() for register in self.form.registers],
            "payloads": [payload.record() for payload in self.payloads],
        }
        if compiler_use is not None:
            row["compiler_use"] = dict(compiler_use)
        return row


class InstructionFamily:
    """Commands sharing one word layout. Calling the family declares the next one."""

    def __init__(self, form, *, catalog):
        self.form, self.catalog = form, catalog

    def __call__(self, mnemonic, effect, *, funct, operands, payload=None, availability=None, requirement=None):
        """A command with one form, named after the mnemonic unless `payload` names it."""
        return self.forms(mnemonic, Form(payload or mnemonic.lower(), effect, operands, availability, requirement),
                          funct=funct)

    def forms(self, mnemonic, *forms, funct):
        """A command whose forms are told apart by a selector field."""
        instruction = Instruction(mnemonic, self.form, funct, forms)
        self.catalog.append(instruction)
        return instruction


class InstructionCatalog:
    """Instructions in first-match decode order."""

    def __init__(self):
        self.instructions, self.compiler_use = [], {}

    def family(self, form):
        return InstructionFamily(form, catalog=self.instructions)

    def compiler_policy(self, policy, *mnemonics):
        """Whether compilers may emit these instructions. They stay decodable either way."""
        for mnemonic in mnemonics:
            self.compiler_use[mnemonic] = policy

    def build(self):
        rows = [instruction.record(priority, self.compiler_use.get(instruction.name))
                for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows


class GemminiISA(InstructionCatalog):
    """RoCC commands in decode order for the selected tile and memory sizes."""

    def __init__(self, cfg):
        super().__init__()
        # One DMA request carries one row of a move, so its size bounds the columns.
        self.move_columns = 8 * cfg.dma_max_bytes // OPERAND_BITS
        self.wide_move_columns = 8 * cfg.dma_max_bytes // ACCUMULATOR_BITS
        encoding = GemminiEncoding(cfg.mesh_dim, cfg.scratchpad_rows, cfg.accumulator_rows,
                                   move_columns=self.move_columns, accumulator_bits=ACCUMULATOR_BITS)
        self.csrs = state.csrs(encoding.config)
        self.operations = state.operations(cfg.mesh_dim)
        self.command = self.family(encoding.rocc)
        self.config_and_tiles(encoding.config, encoding.tiles)
        self.matrix_loop(encoding.matrix)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.control(encoding.Control)
        self.compiler_policy(HARDWARE_LOOP, *(i.name for i in self.instructions if i.name.startswith("LOOP_")))

    def register_pair(self, mnemonic, funct, rs1, rs2):
        self.command(mnemonic, f"Set {rs1} and {rs2}.", funct=funct, operands=GemminiEncoding.host_pair(rs1, rs2))

    def config_and_tiles(self, config, tiles):
        command = self.command
        command.forms(
            "CONFIG",
            Form("execute", "Set dataflow, transpose, shifts and row strides.", config.execute,
                 writes=state.CONFIG_EXECUTE),
            Form("load", "Configure one of three move-in contexts.", config.load, writes=state.CONFIG_LOAD),
            Form("store", "Set store stride, scale and pooling window. An all-ones scale keeps the previous one.",
                 config.store, writes=state.CONFIG_STORE),
            Form("normalization", "Set normalization constants.", config.normalization, availability="disabled",
                 requirement="Normalization is unavailable in this ISA profile."),
            funct=0,
        )
        wide_load = (f"A row loaded into the accumulator at full width (the shrink bit of the load context clear) has at "
                     f"most {self.wide_move_columns} columns: the DMA reads {self.move_columns} bytes for a row and writes "
                     "one block of accumulator elements.")
        for mnemonic, funct in {"MVIN2": 1, "MVIN": 2, "MVIN3": 14}.items():
            command(mnemonic, "Load a host tile into local rows.", funct=funct, operands=tiles.move_in,
                    payload="move_in", requirement=wide_load)
        command("MVOUT", "Store local rows to host.", funct=3, operands=tiles.move_out)
        command("STORE_SPAD", "Store to local scratchpad.", funct=23, operands=tiles.store_scratchpad,
                availability="disabled", requirement="STORE_SPAD is unavailable in this ISA profile.")
        command("COMPUTE_PRELOADED", "Compute with newly loaded state.", funct=4, operands=tiles.compute,
                payload="compute")
        command("COMPUTE_ACCUMULATE", "Compute with resident state.", funct=5, operands=tiles.compute)
        command("PRELOAD", "Set the stationary operand and result window.", funct=6, operands=tiles.preload)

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
        command("FLUSH", "Invalidate frontend translations.", funct=7, operands=encoding.flush)
        command("CLKGATE_EN", "Set clock enable while idle.", funct=22, operands=encoding.clock_gate,
                availability="disabled", requirement="Clock control is unavailable in this ISA profile.")
        command("COUNTER_OP", "Read and update a selected counter.", funct=126, operands=encoding.counter)


gemmini = GemminiISA(GemminiConfig())
ISA = gemmini.build()
CSRS, OPERATIONS = gemmini.csrs, gemmini.operations
