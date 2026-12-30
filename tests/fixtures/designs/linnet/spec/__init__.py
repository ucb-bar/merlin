"""Linnet. Direct host transfers and a rectangular signed dot unit."""

from merlin.contracts import Design
from merlin.contracts.applications import Matmul, workloads
from merlin.contracts.hardware.configuration import configuration_record
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.operands import Registers, Tile, record
from merlin.contracts.isa.rv32 import Commands, InstructionCatalog, RegisterBankEncoding, RV32I
from merlin.contracts.model import assemble
from merlin.contracts.numerics.integer import Readout, equation, signed_reduction
from merlin.contracts.numerics.quantizer import SymmetricQuantization
from merlin.contracts.programming import (
    MatrixCapability, MatrixOperands, Mover, PRODUCT_INDEXING, RegisterFile,
    SoftwareTarget, Step, TransferLimit, signed_result,
)

NAME = "linnet"
M, N, K = 2, 3, 3
left = RegisterBankEncoding("panel", holds=Registers(4, M, K, "operand"))
right = RegisterBankEncoding("coefficient", holds=Registers(2, K, N, "operand"))
total = RegisterBankEncoding("sum", holds=Registers(2, M, N, "accumulator"))


@equation
def combine(a: 8, b: 8, previous: 17) -> 17:
    return previous + a * b


@equation
def merge(a: 32, b: 32) -> 32:
    return a + b


@equation
def expose(x: 32) -> 32:
    return x


def build() -> Design:
    isa = InstructionCatalog()
    isa.padding = Padding()
    command = isa.family(Commands.by(
        RV32I.custom(0x5B, function=(31, 28)), "function",
        FETCH=9, PRIME=4, START=12, EXTEND=6, SEND=1,
    ))
    address = bits("address", 27, 11, unit="byte")

    @command("FETCH", operands=(address, left.write(8, 7)))
    def fetch(address, panel):
        """Read two packed activation rows."""
        Tile("panel", panel)[:] = Tile("host", address, M, K, stride=K, format="operand")

    @command("PRIME", operands=(address, right.write(9)))
    def prime(address, coefficient):
        """Read three packed coefficient rows."""
        Tile("coefficient", coefficient)[:] = Tile("host", address, K, N, stride=N, format="operand")

    sources = (left.read(8, 7), right.read(9))

    @command("START", operands=(*sources, total.write(10)))
    def start(panel, coefficient, sum):
        """Replace the selected sum with a fresh product."""
        Tile("sum", sum)[:] = Tile("panel", panel) @ Tile("coefficient", coefficient)

    @command("EXTEND", operands=(*sources, total.update(10)))
    def extend(panel, coefficient, sum):
        """Add a second or later product to the selected sum."""
        destination = Tile("sum", sum)
        destination += Tile("panel", panel) @ Tile("coefficient", coefficient)

    @command("SEND", operands=(address, total.read(10)))
    def send(address, sum):
        """Store two packed rows of signed 32-bit results."""
        Tile("host", address, M, N, stride=4 * N, format="result")[:] = Tile("sum", sum)

    files = tuple(RegisterFile(b.register_file, b.holds) for b in (left, right, total))
    unit = MatrixCapability(
        "contraction", (M, N, K), MatrixOperands(*files), "three_terms", signed_result(32),
        load_weights=Step.selecting(prime, *files),
        first_product=Step.selecting(start, *files),
        next_product=Step.selecting(extend, *files),
        readout=Step.selecting(send, *files),
        indexing=PRODUCT_INDEXING, retained=("lhs", "rhs"),
    )
    software = SoftwareTarget(
        NAME, isa, (), (unit,),
        (Mover("port", TransferLimit(3, 1, 1), TransferLimit(12, 1, 1)),),
        programming=dict(
            ingress="command_word", issue_order="in_order", hazard_policy="interlocked",
            retirement="synchronous", wait_instructions=[],
        ),
        unresolved=(),
    )
    numerical = signed_reduction(
        target=NAME, name="three_terms", mac=combine, add=merge, readout=expose,
        exits={"full": Readout.RAW}, elementwise={}, unresolved=(),
        quantization=SymmetricQuantization(("minmax",), ("channel",)),
    )
    case = Matmul(
        "two_panels", m=M, k=2 * K, n=N, seed=29, input_bound=3, mapping=unit.name,
        generator="shake256-small-integers-v1",
    )
    application = workloads(
        NAME, matmuls=(case,), probes=(), unresolved=(),
        acceptance=dict(kind="exact_integer", scope="Every signed result must match exactly."),
    )
    config = configuration_record(
        NAME, parameters=dict(rows=M, columns=N, depth=K), domains={}, unresolved=(), xlen=32,
    )
    views = assemble(
        config=config, instructions=isa.build(), numerics=numerical, software=software,
        state=record({f.name: f.holds for f in files}), application=application, unresolved=(),
    )
    return Design(views["sw"], views["nums"], views["isa"], views["app"], {}, config)


if __name__ == "__main__":
    design = build()
    # Hand-worked inputs use the same shape and bound as the declared seeded case.
    a = ((2, -1, 0, 1, 3, -1), (-1, 0, 3, 2, -2, 1))
    b = ((1, 0, 2), (-2, 3, 1), (0, -1, 2), (3, 1, -1), (-1, 2, 0), (2, -2, 1))
    expected = ((2, 6, 1), (9, -7, 3))
    for i, row in enumerate(a):
        for j, col in enumerate(zip(*b)):
            acc = 0
            for base in (0, K):
                partial = 0
                for k in range(base, base + K):
                    partial = combine(row[k], col[k], partial)
                acc = merge(acc, partial)
            assert expose(acc) == expected[i][j] == sum(x * y for x, y in zip(row, col))
    print(design.name, expected)
