"""Schedule physical tiles and encode a verified Atlas machine stream."""

from struct import pack

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin, IntegerAttr, ModuleOp
from xdsl.parser import Parser

from ...dialect.isa.machine import Machine, Start, State, U64, catalog, verify_stream
from ...dialect.tile import tile

PASS = "lower-atlas-tile-to-atlas-isa"
ABI = "atlas.capsules.tiled"

MREG_BYTES = 1024
DMA_BEAT = 32
VMEM_WINDOW = 256 * 1024
WORD_BYTES = 4
VECTOR_IMMEDIATE_BYTES = 32 * WORD_BYTES
TILE_BYTES = {tile.FP8: 1024, tile.BF16: 2048, tile.FP32: 4096}
VECTOR_MEMORY_DELAY = 128
VECTOR_COMPUTE_DELAY = 256
MXU_COMPUTE_DELAY = 512
SCALAR_MEMORY_DELAY = 8

# Separate register banks for the two operands and the result.
LHS, RHS, RESULT, TRANSPOSED = 0, 8, 16, 24
HOST, LOCAL, SIZE, HOST_HIGH = 1, 2, 3, 4


class MachineBuilder:
    instructions = {op.name.removeprefix("atlas_isa."): op for op in Machine.operations}

    def __init__(self):
        self.ops = [Start.build(result_types=[State()])]
        self.host_high = None
        self.next_address = 0
        self.addresses = {}
        self.resident_weight = None

    def inst(self, name, **fields):
        op = self.instructions[name].create(
            operands=[self.ops[-1].results[0]],
            result_types=[State()],
            attributes={f"word_{key}": IntegerAttr(value, U64)
                        for key, value in fields.items()},
        )
        self.ops.append(op)

    def delay(self, cycles):
        self.inst("delay", cycles=cycles)

    def imm(self, rd, value):
        value &= 0xffffffff
        lo = value & 0xfff
        hi = ((value + 0x800) >> 12) & 0xfffff
        if hi:
            self.inst("lui", rd=rd, upper_immediate=hi)
        if lo or not hi:
            self.inst("addi", rd=rd, rs1=rd if hi else 0, immediate=lo)

    def dma(self, direction, host, local, size):
        if host % DMA_BEAT or local % DMA_BEAT or size % DMA_BEAT or not 0 < size <= 4096:
            raise ValueError("invalid capsule DMA transfer")
        high = host >> 32
        if high != self.host_high:
            self.imm(HOST_HIGH, high)
            self.inst("dma_config_any", channel=0, host_base_register=HOST_HIGH)
            self.host_high = high
        self.imm(HOST, host)
        self.imm(LOCAL, local // WORD_BYTES)
        self.imm(SIZE, size)
        self.inst("dma_" + direction + "_any", channel=0, host_address_register=HOST,
                  local_address_register=LOCAL, size_register=SIZE)
        self.inst("dma_wait_any", channel=0)

    def memory(self, direction, reg, local, size):
        # One MREG per command. Use an immediate in 32-word units within the
        # VMEM window, with a scalar base for further windows.
        base, offset = divmod(local, VMEM_WINDOW)
        base_reg = 0
        if base:
            base_reg = LOCAL
            self.imm(base_reg, base * VMEM_WINDOW // WORD_BYTES)
        key = "destination" if direction == "load" else "source"
        for half in range(size // MREG_BYTES):
            self.inst("v" + direction, rs1=base_reg,
                      immediate=(offset + half * MREG_BYTES) // VECTOR_IMMEDIATE_BYTES,
                      **{key: reg + half})
            self.delay(VECTOR_MEMORY_DELAY)

    def allocate(self, size):
        # Align each tile to its own size so a register group stays within a
        # single VMEM window.
        address = (self.next_address + size - 1) // size * size
        self.next_address = address + size
        if self.next_address > 6 * VMEM_WINDOW:
            raise ValueError("tile working set exceeds VMEM")
        return address

    def product(self, operands, address, *, reuse_weight=False):
        for panel in range(0, len(operands), 2):
            self.memory("load", LHS, self.addresses[operands[panel]], MREG_BYTES)
            weight = operands[panel + 1]
            if not reuse_weight or self.resident_weight is not weight:
                self.memory("load", RHS, self.addresses[weight], MREG_BYTES)
                self.inst("vmatpush_w_mxu0", source=RHS, weight_slot=0)
                self.delay(VECTOR_COMPUTE_DELAY)
                self.resident_weight = weight
            opcode = "vmatmul_acc_mxu0" if panel else "vmatmul_mxu0"
            self.inst(opcode, activation=LHS, accumulator=0, weight_slot=0)
            self.delay(MXU_COMPUTE_DELAY)
        self.inst("vmatpop_bf16_mxu0", destination=RESULT, accumulator=0)
        self.delay(VECTOR_COMPUTE_DELAY)
        if address is not None:
            self.memory("store", RESULT, address, TILE_BYTES[tile.BF16])

    def scalar_load(self, name, rd, base, offset=0):
        self.inst(name, rd=rd, rs1=base, immediate=offset & 0xfff)
        self.delay(SCALAR_MEMORY_DELAY)

    def scalar_store(self, name, src, base, offset=0):
        self.inst(name, rs1=base, rs2=src, immediate_low=offset & 31,
                  immediate_high=(offset >> 5) & 127)

    def alu(self, name, rd, lhs, rhs):
        self.inst(name, rd=rd, rs1=lhs, rs2=rhs)

    def alu_imm(self, name, rd, src, immediate):
        self.inst(name, rd=rd, rs1=src, immediate=immediate & 0xfff)

    def shift(self, name, rd, src, amount):
        self.inst(name, rd=rd, rs1=src, shift=amount)

    def loop(self, start, cursor, end):
        displacement = start - len(self.ops)
        if not -2048 <= displacement < 2048:
            raise ValueError("loop body exceeds branch range")
        # Atlas branches use instruction words even though the field names
        # follow the RISC-V byte-displacement bit positions.
        self.inst("bne", rs1=cursor, rs2=end, immediate_4_1=displacement & 15,
                  immediate_10_5=(displacement >> 4) & 63,
                  immediate_11=(displacement >> 10) & 1,
                  immediate_12=(displacement >> 11) & 1)
        self.delay(0)  # Atlas executes one delay slot.

    def copy_words(self, source, target, size, *, clear=False):
        self.imm(5, source)
        self.imm(6, target)
        self.imm(7, target + size)
        start = len(self.ops)
        if not clear:
            self.scalar_load("lw", 8, 5)
            self.alu_imm("addi", 5, 5, 4)
        self.scalar_store("sw", 0 if clear else 8, 6)
        self.alu_imm("addi", 6, 6, 4)
        self.loop(start, 6, 7)
        self.delay(64)

    def stitch(self, op, address):
        ranges = list(op.ranges.iter_values())
        row = 0
        for value, start, count in zip(op.parts, ranges[::2], ranges[1::2], strict=True):
            for half in (0, MREG_BYTES):
                self.copy_words(self.addresses[value] + half + start * DMA_BEAT,
                                address + half + row * DMA_BEAT, count * DMA_BEAT)
            row += count
        if row < 32:
            for half in (0, MREG_BYTES):
                self.copy_words(0, address + half + row * DMA_BEAT,
                                (32 - row) * DMA_BEAT, clear=True)

    def preserve_relu_negative_zero(self, source, destination):
        self.imm(5, source)
        self.imm(6, destination)
        self.imm(7, destination + TILE_BYTES[tile.BF16])
        self.imm(9, 0x8000)
        start = len(self.ops)
        self.scalar_load("lhu", 8, 5)
        self.alu("xor", 8, 8, 9)
        self.alu_imm("sltiu", 8, 8, 1)
        self.shift("slli", 8, 8, 15)
        self.scalar_load("lhu", 10, 6)
        self.alu("or", 10, 10, 8)
        self.scalar_store("sh", 10, 6)
        self.alu_imm("addi", 5, 5, 2)
        self.alu_imm("addi", 6, 6, 2)
        self.loop(start, 6, 7)
        self.delay(64)

    def quantize(self, op, address):
        source = self.addresses[op.source]
        self.imm(5, source)
        self.imm(6, address)
        self.imm(7, source + TILE_BYTES[tile.FP32])
        self.imm(8, op.limit_bits.value.data)
        self.imm(9, op.threshold_bits.value.data)
        self.imm(10, 0x7ffff)
        self.imm(11, 0x3c800000)  # FP32 encoding of the smallest normal E4M3.
        start = len(self.ops)
        self.scalar_load("lw", 12, 5)
        self.shift("srli", 13, 12, 31)
        self.shift("slli", 13, 13, 7)
        self.shift("slli", 12, 12, 1)
        self.shift("srli", 12, 12, 1)
        self.alu("sltu", 14, 12, 9)
        self.alu_imm("addi", 14, 14, -1)  # Keep the magnitude only at/above the cutoff.
        # Clamp the magnitude into the normal FP8 range before RNE. The
        # cutoff still decides whether the final byte is signed zero.
        for bound, low in ((8, False), (11, True)):
            self.alu("sltu", 15, 12 if low else bound, bound if low else 12)
            self.alu("sub", 15, 0, 15)
            self.alu("xor", 16, 12, bound)
            self.alu("and", 16, 16, 15)
            self.alu("xor", 12, 12, 16)
        self.shift("srli", 15, 12, 20)
        self.alu_imm("andi", 15, 15, 1)
        self.alu("add", 12, 12, 10)
        self.alu("add", 12, 12, 15)
        self.shift("srli", 12, 12, 20)
        self.alu_imm("addi", 12, 12, -(127 - 7) * 8)
        self.alu("and", 12, 12, 14)
        self.alu("or", 12, 12, 13)
        self.scalar_store("sb", 12, 6)
        self.alu_imm("addi", 5, 5, 4)
        self.alu_imm("addi", 6, 6, 1)
        self.loop(start, 5, 7)
        self.delay(64)

    def lower(self, op):
        if isinstance(op, tile.Store):
            self.dma("store", op.address.value.data, self.addresses[op.value],
                     TILE_BYTES[op.value.type])
            return

        value, = op.results
        size = TILE_BYTES[value.type]
        address = self.addresses[value] = self.allocate(size)
        if isinstance(op, tile.Load):
            self.dma("load", op.address.value.data, address, size)
        elif isinstance(op, tile.Transpose):
            self.memory("load", RHS, self.addresses[op.source], size)
            self.inst("vtrpose_xlu", destination=TRANSPOSED, source=RHS)
            self.delay(VECTOR_COMPUTE_DELAY)
            self.memory("store", TRANSPOSED, address, size)
        elif isinstance(op, (tile.OrderedProduct, tile.Tile_mxu0_matmul)):
            self.product(tuple(op.operands), address)
        elif isinstance(op, tile.VectorBinary):
            self.memory("load", LHS, self.addresses[op.lhs], size)
            self.memory("load", RHS, self.addresses[op.rhs], size)
            self.inst(op.opcode.data, destination=RESULT, lhs=LHS, rhs=RHS)
            self.delay(VECTOR_COMPUTE_DELAY)
            self.memory("store", RESULT, address, size)
        elif isinstance(op, tile.Relu):
            source = self.addresses[op.source]
            self.memory("load", LHS, source, size)
            self.inst("vrelu", destination=RESULT, source=LHS)
            self.delay(VECTOR_COMPUTE_DELAY)
            self.memory("store", RESULT, address, size)
            if op.preserve_negative_zero.value.data:
                self.preserve_relu_negative_zero(source, address)
        elif isinstance(op, tile.Stitch):
            self.stitch(op, address)
        elif isinstance(op, tile.Quantize):
            self.quantize(op, address)
        else:
            raise ValueError(f"unsupported tile operation {op.name}")


def parse(text, dialect):
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(dialect)
    return Parser(ctx, text).parse_module()


def convert(text: str) -> str:
    module = parse(text, tile.Tile)
    module.verify()
    machine = MachineBuilder()
    for op in module.ops:
        machine.lower(op)
    machine.inst("ebreak")
    result = ModuleOp(machine.ops)
    verify_stream(result, catalog)
    return str(result)


def emit(text, out):
    module = parse(text, Machine)
    verify_stream(module, catalog)
    image = bytearray()
    for op in module.ops:
        if isinstance(op, Start):
            continue
        encoded = op.encoded()
        if encoded.keys() != {"word"}:
            raise ValueError("expected one encoded Atlas instruction word")
        image.extend(pack("<I", encoded["word"]))
    if len(image) > 128 * 1024:
        raise ValueError("machine program exceeds IMEM")
    name = "program.bin"
    (out / name).write_bytes(image)
    return name
