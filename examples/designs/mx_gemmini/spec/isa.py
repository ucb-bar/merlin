"""MX-Gemmini RoCC instructions in decode order. Each declaration adds one command to its family."""

from dataclasses import dataclass

from merlin.contracts.isa.encoding import validate_modes

from .config import MxGemminiConfig
from .isa_encoding import MxGemminiEncoding, SourceRegisters

# Whether a compiler for this design may emit the hardware loops.
HARDWARE_LOOP = {
    "policy": "allowed",
    "reason": "MX-Gemmini issues a projection as one native weight-stationary loop: the loop unrollers "
              "sequence the scale and codebook bindings with the moves and computes, and the projection "
              "mapping in sw.py is written with LOOP_WS and its configuration commands. A compiler for this "
              "design may emit the loop instructions and their configuration commands.",
}


@dataclass(frozen=True)
class Form:
    """One interpretation of the source registers."""
    name: str
    effect: str
    registers: SourceRegisters
    availability: str | None = None
    requirement: str | None = None

    def record(self):
        row = {"name": self.name, "effect": self.effect, "registers": self.registers.records(),
               "selector": self.registers.selector_record(), "requirement": self.requirement}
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


class MxGemminiISA(InstructionCatalog):
    """Gemmini command families and MX extensions in the native catalog order."""

    def __init__(self, cfg):
        super().__init__()
        encoding = MxGemminiEncoding(cfg.row_bits, cfg.dim, cfg.scratchpad_rows)
        self.command = self.family(encoding.rocc)
        self.config_and_tiles(encoding.Config, encoding.tiles)
        self.command("FLUSH", "Flush translation state.", funct=7, operands=encoding.Control.flush)
        self.matrix_loop(encoding.MatrixLoop)
        self.convolution_loop(encoding.ConvolutionLoop)
        self.command("CLKGATE_EN", "Select clock gating.", funct=22, operands=encoding.Control.clock_gate,
                     availability="disabled",
                     requirement="The selected RTL has no clock gate (clock_gate is false): the command changes "
                                 "nothing.")
        self.scratchpad_commands(encoding)

        # Keep the upstream first-match order across the MX extensions.
        self.scale_memory(encoding.ScaleMemory)
        self.mixed_precision_loop(encoding.MixedPrecisionLoop, encoding.ScaleMemory)
        self.control(encoding.Control)
        self.vector_commands(encoding.vector)
        self.compiler_policy(HARDWARE_LOOP, *(i.name for i in self.instructions if i.name.startswith("LOOP_")))

    def register_pair(self, mnemonic, funct, rs1, rs2, effect, *, requirement=None):
        self.command(mnemonic, effect, funct=funct, operands=MxGemminiEncoding.host_pair(rs1, rs2),
                     requirement=requirement)

    def config_and_tiles(self, config, tiles):
        command = self.command
        command.forms(
            "CONFIG",
            Form("execute", "Configure the mesh dataflow, operand formats and strides.", config.execute),
            Form("load", "Configure one load stream.", config.load),
            Form("store", "Configure output layout, pooling and scale.", config.store),
            Form("norm", "Configure normalization statistics.", config.normalization, availability="disabled",
                 requirement="The selected RTL has no normalizer (has_normalizations is false): the store "
                             "controller runs this payload as a host store."),
            funct=0,
        )
        for mnemonic, funct in (("MVIN2", 1), ("MVIN", 2), ("MVOUT", 3), ("MVIN3", 14)):
            layout = tiles.move_out if mnemonic == "MVOUT" else tiles.move_in
            command(mnemonic, "Transfer a tile using the configured load or store stream.", funct=funct,
                    operands=layout)
        command("COMPUTE_PRELOADED", "Compute with newly preloaded operands.", funct=4, operands=tiles.compute)
        command("COMPUTE_ACCUMULATE", "Compute with the resident operands.", funct=5, operands=tiles.compute)
        command("PRELOAD", "Preload mesh operands and select output.", funct=6, operands=tiles.preload)

    def matrix_loop(self, encoding):
        command, pair = self.command, self.register_pair
        command("LOOP_WS", "Launch the configured weight-stationary loop.", funct=8, operands=encoding.launch)
        command("LOOP_WS_CONFIG_BOUNDS", "Set loop padding and tile counts.", funct=9, operands=encoding.bounds)
        pair("LOOP_WS_CONFIG_ADDRS_AB", 10, "a", "b", "Set operand base addresses.")
        pair("LOOP_WS_CONFIG_ADDRS_DC", 11, "d", "c", "Set bias and result addresses.")
        pair("LOOP_WS_CONFIG_STRIDES_AB", 12, "a_stride", "b_stride", "Set operand row pitches.")
        pair("LOOP_WS_CONFIG_STRIDES_DC", 13, "d_stride", "c_stride", "Set bias and result row pitches.")

    def convolution_loop(self, encoding):
        command, pair = self.command, self.register_pair
        command("LOOP_CONV_WS", "Launch the configured convolution.", funct=15, operands=encoding.launch)
        command("LOOP_CONV_WS_CONFIG_1", "Set input and output geometry.", funct=16, operands=encoding.tensor_shape)
        command("LOOP_CONV_WS_CONFIG_2", "Set pooling, kernel and output tile extents.", funct=17,
                operands=encoding.pool_bounds)
        command("LOOP_CONV_WS_CONFIG_3", "Set kernel tile extents and padding.", funct=18,
                operands=encoding.kernel_bounds)
        command("LOOP_CONV_WS_CONFIG_4", "Set output bounds, kernel dilation and strides.", funct=19,
                operands=encoding.tensor_strides)
        pair("LOOP_CONV_WS_CONFIG_5", 20, "weights", "output", "Set weights and output addresses.")
        pair("LOOP_CONV_WS_CONFIG_6", 21, "bias", "input", "Set bias and input addresses.")

    def scratchpad_commands(self, encoding):
        command = self.command
        command("STORE_SPAD", "Store to scratchpad.", funct=23, operands=encoding.tiles.store_scratchpad)
        command("LOOP_WS_CONFIG_SPAD_AB", "Set local A start and exclusive B end.", funct=24,
                operands=encoding.scratchpad_bounds)
        command("LOOP_WS_CONFIG_SPAD_C", "Consume the selector without updating the loop configuration.", funct=25,
                operands=MxGemminiEncoding.none, availability="reserved",
                requirement="The selected loop controller has no payload for this selector.")

    def scale_memory(self, encoding):
        command = self.command
        command("CONFIG_SCALE_MEM", "Select scale windows, tile bounds and LUT granularity.", funct=26,
                operands=encoding.configure)
        command("MX_LOAD_SCALES", "DMA scale rows into the selected scale window.", funct=27,
                operands=encoding.load_scales)
        command("MX_READ_SMEM", "Drain BF16 values to host memory.", funct=28, operands=encoding.read_bf16,
                availability="disabled",
                requirement="The selected RTL decodes no funct 28: GemminiISA.scala names it, but no controller "
                            "compares against it and the reservation station accepts no such command.")
        command("MX_LOAD_LUT", "Load little-endian packed 16-entry codebooks.", funct=29, operands=encoding.load_lut)
        command("MX_LUT_DISABLE", "Disable runtime LUT use.", funct=30, operands=MxGemminiEncoding.none)

    def mixed_precision_loop(self, encoding, scales):
        command, pair = self.command, self.register_pair
        pair("LOOP_WS_CONFIG_SCALES", 31, "a", "b", "Bind scale planes to the loop.")
        pair("LOOP_WS_CONFIG_SCALE_STRIDES", 32, "a_stride", "b_stride", "Bind scale byte pitches.")
        pair("LOOP_WS_CONFIG_LUTS", 35, "a", "b", "Bind activation and weight codebooks.",
             requirement="Needs loop-managed scales bound by LOOP_WS_CONFIG_SCALES.")
        command("LOOP_WS_CONFIG_KMIX", "Select alternate B and direct FP6 subformat.", funct=36,
                operands=encoding.select_b,
                requirement="Mixed-K execution needs DIM >= 16, supported operand formats and at most 16 "
                            "low-precision K blocks.")
        pair("LOOP_WS_CONFIG_KMASK", 37, "low64", "high64", "Select low precision per 32-element K block.")
        command("MX_SCALE_FMT", "Select scale codecs and signed exponent-base byte patterns.", funct=38,
                operands=scales.format, availability="disabled",
                requirement="The four decoder mesh profiles use fixed E8M0 scale decoding.")
        command("LOOP_WS_CONFIG_KMIX_A", "Select alternate A using the primary row stride.", funct=39,
                operands=encoding.select_a,
                requirement="Mixed-K execution needs DIM >= 16, loop-managed activation scales, no A transpose "
                            "and no row padding.")

    def control(self, encoding):
        command = self.command
        command("QUEUE_FREE", "Return free raw command queue entries in rd.", funct=125,
                operands=MxGemminiEncoding.none)
        command("COUNTER_OP", "Read the selected live or snapshotted counter in rd and apply requested updates.",
                funct=126, operands=encoding.counter)

    def vector_commands(self, encoding):
        command = self.command
        command("VPU_EXEC", "Operate on BF16 scratchpad rows.", funct=33, operands=encoding.execute)
        command("SPAD_REQUANT", "Convert BF16 rows to packed operands and block scales.", funct=34,
                operands=encoding.requantize)


mx_gemmini = MxGemminiISA(MxGemminiConfig())
ISA = mx_gemmini.build()
