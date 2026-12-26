"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from dataclasses import dataclass

from merlin.contracts.isa.encoding import validate_modes
from merlin.contracts.isa.operands import OPS, Result, Tile, behavior, last, own, record, undescribed

from .isa_encoding import STATE as REGISTERS
from .isa_encoding import XLEN, AtlasEncoding, RegisterOperand, RV32I


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    form: object
    operands: tuple
    selectors: dict
    body: object = None  # the function that says what it does

    def record(self, priority, bypass=()):
        mask, match = self.form.word(self.selectors)
        row = {
            "id": self.name, "priority": priority, "encoding": "word", "width": XLEN, "mask": mask, "match": match,
            "operands": [field for operand in self.operands for field in operand.fields()],
            "operand_domains": [domain for operand in self.operands for domain in operand.domains()],
            "effect": self.effect,
        }
        row |= behavior(self.body)
        row["fixed"] = self.selectors
        parts = [part for operand in self.operands for part in getattr(operand, "parts", (operand,))]
        registers = [part.record() for part in parts if isinstance(part, RegisterOperand)]
        for register in registers:
            if register["register_file"] in bypass:
                register["wait_for_readers"] = False
        if registers:
            row["register_operands"] = registers
        return row


class InstructionFamily:
    """Instructions sharing one word layout. Calling the family declares the next one."""

    def __init__(self, form, *, note=None, catalog=None):
        self.form, self.note, self.catalog = form, note, catalog
        self.instructions = []

    def __call__(self, mnemonic, effect=None, *, body=None, operands=None, **selectors):
        """Declare an instruction. Without an effect, the function below it says what it does."""
        if effect is None:
            return lambda body: self(mnemonic, body.__doc__, body=body, operands=operands, **selectors)
        effect = f"{effect} {self.note}" if self.note else effect
        instruction = Instruction(mnemonic, effect, self.form,
                                  self.form.operands if operands is None else operands, selectors, body)
        self.instructions.append(instruction)
        if self.catalog is not None:
            self.catalog.append(instruction)
        return instruction


class InstructionCatalog:
    """Instructions in first-match decode order."""

    def __init__(self):
        self.instructions, self.bypass = [], {}

    def family(self, form, *, note=None):
        return InstructionFamily(form, note=note, catalog=self.instructions)

    def derive(self, form, family, *, inherit, **names):
        """Declare new mnemonics on another layout, keeping each base effect and the inherited selectors."""
        base = {instruction.name: instruction for instruction in family.instructions}
        derived = self.family(form)
        for name, source in names.items():
            selected = base[source]
            derived(name, selected.effect, **{key: selected.selectors[key] for key in inherit})
        return derived.instructions

    def variants(self, family, selector, **suffixes):
        """Repeat a family once per selector value, appending the suffix to every mnemonic."""
        declared = []
        for suffix, value in suffixes.items():
            for instruction in family.instructions:
                variant = Instruction(instruction.name + suffix, instruction.effect, instruction.form,
                                      instruction.operands, {**instruction.selectors, selector.name: value},
                                      instruction.body)
                self.instructions.append(variant)
                declared.append(variant)
        return declared

    def bypass_pending_readers(self, register_file, *mnemonics):
        """These writes may overwrite registers that earlier instructions are still reading."""
        for mnemonic in mnemonics:
            self.bypass.setdefault(mnemonic, set()).add(register_file)

    def __getitem__(self, name):
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def build(self):
        rows = [instruction.record(priority, self.bypass.get(instruction.name, ()))
                for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows


def mreg(register):
    return Tile("mreg", register)


def pair(register):
    """Two registers in a row, which hold one BF16 tile."""
    return Tile("mreg", register, format="accumulator")


def weights(slot, engine, **view):
    return Tile("mxu_weight_slot", slot, copy=engine, **view)


def sums(slot, engine):
    return Tile("mxu_accumulator_slot", slot, copy=engine)


def lanewise(op, destination, **sources):
    """The same operation on every lane. Each operand is one register or a pair."""
    def body():
        destination(own.destination)[:] = Result(op if op in OPS else None, *(shape(getattr(own, name)) for name, shape in sources.items()))
    return body


class AtlasISA(InstructionCatalog):
    """Software-visible instructions in first-match decode order."""

    def __init__(self):
        super().__init__()
        self.scalar_instructions()
        self.memory_instructions()
        self.dma_commands()
        self.matrix_commands()
        self.vector_instructions()
        # A VLOAD write to an MREG does not wait for pending readers of that register.
        self.bypass_pending_readers("mreg", "VLOAD")

    def scalar_instructions(self):
        encoding = AtlasEncoding.Scalar
        alu = self.family(encoding.alu)
        for name, effect, funct3, funct7 in RV32I.register_arithmetic:
            alu(name, effect, funct3=funct3, funct7=funct7)

        self.register_arithmetic = alu.instructions
        self.immediate_arithmetic = self.derive(encoding.immediate, alu, inherit=("funct3",), **RV32I.immediate_alu_names)
        self.immediate_shifts = self.derive(encoding.shift, alu, inherit=("funct3", "funct7"), **RV32I.immediate_shift_names)

        # Branches have one delay slot. Offsets count instruction words.
        branch = self.family(encoding.branch)
        for name, effect, funct3 in RV32I.branches:
            branch(name, effect, funct3=funct3)

        jump = self.family(encoding.jump)
        jump("JAL", "Jump relative and link.", opcode=0x6F, operands=encoding.jump_relative)
        jump("JALR", "Jump indirect and link.", opcode=0x67, funct3=0, operands=encoding.jump_register)
        jump("DELAY", "Delay the next scalar instruction by the encoded cycle count.", opcode=0x67, funct3=1,
             operands=encoding.delay)
        upper = self.family(encoding.upper)
        upper("LUI", "Load the upper immediate.", opcode=0x37)
        upper("AUIPC", "Add the upper immediate to the word PC.", opcode=0x17)

        # Control and status registers
        csr = self.family(encoding.csr_register,
                          note="Return the old value in rd. Status and illegal PC are read-only. Unknown CSRs read the cycle counter.")
        csr("CSRRW", "Read then replace.", action=1)
        csr("CSRRS", "Read then set bits.", action=2)
        csr("CSRRC", "Read then clear bits.", action=3)

        self.derive(encoding.csr_literal, csr, inherit=("action",), CSRRWI="CSRRW", CSRRSI="CSRRS", CSRRCI="CSRRC")
        trap = self.family(encoding.trap)
        trap("ECALL", "Halt without retiring this instruction, reason 2.", word=0x00000073)
        trap("EBREAK", "Halt without retiring this instruction, reason 3.", word=0x00100073)
        fence = self.family(encoding.fence)
        fence("FENCE", "Advance scalar execution without waiting for accelerator completion.", funct3=0)

    def memory_instructions(self):
        encoding = AtlasEncoding.Memory
        byte_range = "Use the low 21 bits of (rs1 + signed byte displacement). The address must be within VMEM."
        load = self.family(encoding.load, note=byte_range)
        load("LB", "Load signed byte.", funct3=0)
        load("LH", "Load signed halfword.", funct3=1)
        load("LW", "Load word.", funct3=2)
        load("LBU", "Load unsigned byte.", funct3=4)
        load("LHU", "Load unsigned halfword.", funct3=5)
        load("SELD", "Load the low byte into a scale register.", funct3=6, operands=encoding.load_scale)
        scale = self.family(encoding.scale_immediate)
        scale("SELI", "Write the low byte to a scale register.", funct3=7)
        store = self.family(encoding.store, note=byte_range)
        store("SB", "Store byte.", funct3=0)
        store("SH", "Store halfword.", funct3=1)
        store("SW", "Store word.", funct3=2)
        self.loads, self.stores = load.instructions, store.instructions

        vector_move = self.family(encoding.vector_word,
                                  note="Start at bits 18:3 of the VMEM word address. Stay within one aligned 256 KiB VMEM window.")

        @vector_move("VLOAD", function=0, operands=encoding.load_vector)
        def vload(destination, rs1, offset):
            "Load VMEM lines into MREG rows."
            mreg(destination)[:] = Tile("vmem", rs1 + offset)

        @vector_move("VSTORE", function=1, operands=encoding.store_vector)
        def vstore(source, rs1, offset):
            "Store MREG rows into VMEM lines."
            Tile("vmem", rs1 + offset)[:] = mreg(source)

    def dma_commands(self):
        encoding = AtlasEncoding.DMA
        dma = self.family(encoding.transfer,
                          note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")

        def host(low, size):
            high = last.DMA_CONFIG_ANY.host_base_register
            return Tile("host", (high << 32) + low, rows=1, columns=size.low(13))

        @dma("DMA_LOAD_ANY", funct7=0, operands=encoding.load)
        def dma_load(local_address_register, host_address_register, size_register):
            "Transfer host bytes to VMEM."
            Tile("vmem", local_address_register)[:] = host(host_address_register, size_register)

        @dma("DMA_STORE_ANY", funct7=1, operands=encoding.store)
        def dma_store(local_address_register, host_address_register, size_register):
            "Transfer VMEM bytes to the host."
            host(host_address_register, size_register)[:] = Tile("vmem", local_address_register)

        dma_control = self.family(encoding.control)

        @dma_control("DMA_CONFIG_ANY", immediate=0, operands=encoding.set_base)
        def dma_config():
            "Set the shared upper host address."

        @dma_control("DMA_WAIT_ANY", immediate=0x20, rs1=0, operands=encoding.wait)
        def dma_wait():
            "Wait for all earlier transfers on the selected channel to complete."

    def matrix_commands(self):
        encoding = AtlasEncoding.MXU
        matrix = InstructionFamily(encoding.command)

        @matrix("VMATPUSH_W", function=encoding.OP_PUSH_WEIGHT, operands=encoding.push_weight)
        def push_weights(source, weight_slot, engine):
            "Load a resident column of weights."
            weights(weight_slot, engine)[:] = mreg(source)

        @matrix("VMATPUSH_AFP8", function=encoding.OP_PUSH_FP8, operands=encoding.push_fp8)
        def push_fp8(source, accumulator, engine):
            "Seed from FP8."
            sums(accumulator, engine)[:] = undescribed(mreg(source))

        @matrix("VMATPUSH_ABF16", function=encoding.OP_PUSH_BF16, operands=encoding.push_bf16)
        def push_bf16(source, accumulator, engine):
            "Seed from a wrapped MREG pair."
            sums(accumulator, engine)[:] = pair(source)

        @matrix("VMATPOP_FP8", function=encoding.OP_POP_FP8, operands=encoding.pop_fp8)
        def pop_fp8(destination, accumulator, engine):
            "Scale and narrow the accumulator."
            mreg(destination)[:] = undescribed(sums(accumulator, engine))

        @matrix("VMATPOP_BF16", function=encoding.OP_POP_BF16, operands=encoding.pop_bf16)
        def pop_bf16(destination, accumulator, engine):
            "Write a wrapped MREG pair."
            pair(destination)[:] = sums(accumulator, engine)

        @matrix("VMATMUL", function=encoding.OP_MATMUL, operands=encoding.matmul)
        def multiply(activation, weight_slot, accumulator, engine):
            "Replace the accumulator."
            sums(accumulator, engine)[:] = mreg(activation) @ weights(weight_slot, engine, transposed=True)

        @matrix("VMATMUL_ACC", function=encoding.OP_MATMUL_ACC, operands=encoding.matmul_accumulate)
        def multiply_accumulate(activation, weight_slot, accumulator, engine):
            "Include the resident accumulator."
            result = sums(accumulator, engine)
            result += mreg(activation) @ weights(weight_slot, engine, transposed=True)

        self.matrix_instructions = self.variants(matrix, encoding.engine, _MXU0=0, _MXU1=1)

    def vector_family(self, layout, *, suffix="", **shapes):
        """Associate the encoded mnemonic with its architectural operation."""
        family = self.family(layout)

        def declare(op, effect, *, mnemonic=None, shapes=shapes, **encoding):
            instruction = family(mnemonic or f"V{op.upper()}{suffix}", effect, body=lanewise(op, **shapes), **encoding)
            self.vector_operations[instruction.name] = op

        return declare

    def vector_instructions(self):
        self.vector_operations = {}
        encoding = AtlasEncoding.VPU
        binary = self.vector_family(encoding.binary, suffix="_BF16", destination=pair, lhs=pair, rhs=pair)
        binary("add", "Lane sum.", funct7=0x00)
        binary("sub", "Lane difference.", funct7=0x02)
        binary("mul", "Lane product.", funct7=0x03)
        binary("minimum", "Lane minimum.", funct7=0x04, mnemonic="VMIN_BF16")
        binary("maximum", "Lane maximum.", funct7=0x06, mnemonic="VMAX_BF16")

        unary = self.vector_family(encoding.unary, destination=pair, source=pair)

        def reduction(axis, op, function, effect):
            suffix = "_ROW_BF16" if axis == "row" else "_BF16"
            unary(f"{axis}_{op}", effect, funct7=function, mnemonic=f"VRED{op.upper()}{suffix}")

        reduction("column", "sum", 0x01, "Sum down columns in FP32, truncate to BF16.")
        reduction("column", "min", 0x05, "Column minimum.")
        reduction("column", "max", 0x07, "Column maximum.")
        reduction("row", "sum", 0x21, "Pairwise FP32 sum rounded to BF16.")
        reduction("row", "min", 0x24, "Row minimum.")
        reduction("row", "max", 0x26, "Row maximum.")
        unary("move", "Copy every BF16 encoding.", mnemonic="VMOV", funct7=0x40)
        unary("reciprocal", "Reciprocal.", mnemonic="VRECIP_BF16", funct7=0x41)
        unary("exp", "Exponential.", funct7=0x42)
        unary("exp2", "Base-two exponential.", funct7=0x43)
        unary("square", "Square.", mnemonic="VSQUARE_BF16", funct7=0x46)
        unary("cube", "Cube.", mnemonic="VCUBE_BF16", funct7=0x47)

        convert = self.vector_family(encoding.command)
        convert("fp8_pack", "Scale and pack BF16 to FP8.", mnemonic="VFP8PACK", funct7=0x44, operands=encoding.pack,
                shapes=dict(destination=mreg, source=pair))
        convert("fp8_unpack", "Widen and scale FP8.", mnemonic="VFP8UNPACK", funct7=0x45, operands=encoding.unpack,
                shapes=dict(destination=pair, source=mreg))

        activation = self.vector_family(encoding.unary, destination=pair, source=pair)
        activation("relu", "Clear sign-set BF16 lanes.", funct7=0x48)
        activation("sin", "Sine.", funct7=0x49)
        activation("cos", "Cosine.", funct7=0x4A)
        activation("tanh", "Hyperbolic tangent.", funct7=0x4B)
        activation("log2", "Base-two logarithm.", funct7=0x4C)
        activation("sqrt", "Square root.", funct7=0x4D)

        fill = self.vector_family(encoding.fill, destination=pair)
        one = dict(destination=mreg)
        fill("fill_all", "Fill both registers.", mnemonic="VLI_ALL", function=0)
        fill("fill_row", "Fill row zero of both registers.", mnemonic="VLI_ROW", function=1)
        fill("fill_col", "Fill lane zero in each row.", mnemonic="VLI_COL", function=2, operands=encoding.fill_single, shapes=one)
        fill("fill_one", "Fill lane zero in row zero.", mnemonic="VLI_ONE", function=3, operands=encoding.fill_single, shapes=one)
        transpose = self.family(AtlasEncoding.transpose)
        transpose("VTRPOSE_XLU", "Transpose an FP8 tile.", body=lanewise("transpose", mreg, source=mreg), funct7=0x00)


# Redirects take effect after one delay slot. Offsets count words, and MREG pairs stay aligned.
STREAM = {
    "delay_slots": 1, "redirect_offset_unit": "instruction_word",
    "aligned_register_files": ["mreg"],
    "register_access": {
        "index_unit": "csr_index",
        "writable": [0xC00, 0xC01, 0xC10, 0xC11], "read_only": [0xC02, 0xC03],
        "zero_source_reads": {"CSRRS": "rs1", "CSRRC": "rs1", "CSRRSI": "immediate", "CSRRCI": "immediate"},
    },
}

STATE = record(REGISTERS)
atlas = AtlasISA()
ISA = atlas.build()
