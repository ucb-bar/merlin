from merlin.contracts.applications import Matmul, workloads
from merlin.contracts.isa.operands import Tile
from merlin.contracts.isa.rocc import InstructionCatalog, packed, whole, word
from merlin.contracts.isa.rocc import SourceRegisters
from merlin.contracts.model import Design
from merlin.contracts.numerics.integer import Readout, equation, signed_reduction
from merlin.contracts.numerics.quantizer import SymmetricQuantization
from merlin.contracts.programming import (
    PRODUCT_INDEXING, Memory, Mover, TransferLimit, signed_result,
)

TARGET = "finch5"


@equation
def mac(a: 8, b: 8, previous: 15) -> 15:
    return previous + a * b


@equation
def add(lhs: 16, rhs: 16) -> 16:
    return lhs + rhs


@equation
def raw(value: 16) -> 16:
    return value


def build():
    catalog = InstructionCatalog()
    issue = catalog.family(word(0x5B, xlen=64))

    @issue("PERCH", funct=9,
           operands=SourceRegisters(whole("pointer"), packed(slot=1)))
    def perch(pointer, slot):
        """Replace one of the two five-byte rows."""
        Tile("pair", slot, 1, 5, stride=1)[:] = Tile(
            "host", pointer, 1, 5, stride=5, format="operand"
        )

    @issue("PECK", funct=37, operands=SourceRegisters(rs1=packed(extend=1)))
    def peck(extend):
        """Dot the two rows, replacing or extending the latched sum."""
        a = Tile("pair", 0, 1, 5, stride=1)
        b = Tile("pair", 1, 1, 5, stride=1, transposed=True)
        Tile("total", 0, 1, 1, stride=1, accumulate=extend)[:] = a @ b

    @issue("CHIRP", funct=68, operands=SourceRegisters(rs1=whole("pointer")))
    def chirp(pointer):
        """Store the signed latch as one aligned halfword."""
        Tile("host", pointer, 1, 1, stride=2, format="accumulator",
             aligned=True)[:] = Tile("total", 0, 1, 1, stride=1)

    isa = dict(schema="merlin.design.isa", target=TARGET, xlen=64,
               instructions=catalog.build(), unresolved=[])
    nums = signed_reduction(
        target=TARGET, name="shortdot", mac=mac, add=add, readout=raw,
        exits=dict(raw=Readout.RAW), elementwise={}, unresolved=(),
        quantization=SymmetricQuantization(("minmax",), ("channel",)),
    )
    stages = [
        catalog.step("PERCH", slot=0).record("load_input"),
        catalog.step("PERCH", slot=1).record("load_weights"),
        catalog.step("PECK", extend=0).record("first_product"),
        catalog.step("PECK", extend=1).record("next_product"),
        catalog.step("CHIRP").record("readout"),
    ]
    mapping = dict(
        operation="matmul", tile=[1, 1, 5], reduction="shortdot",
        operand_storage="pair", result_storage="total", stages=stages,
        transpose_weights=True, weight_slots=1, result=signed_result(16),
        indexing=PRODUCT_INDEXING, retained_inputs=["lhs", "rhs"],
    )
    pair = Memory("pair", 10, 5, 5, "operand", banks=2,
                  bank_mapping="contiguous_rows")
    total = Memory("total", 2, 2, 1, "accumulator", banks=1)
    dma = Mover("port", TransferLimit(5, 5, 1), TransferLimit(2, 2, 2),
                channels=1)
    sw = dict(
        schema="merlin.design.sw", target=TARGET, unresolved=[],
        configuration=dict(lanes=5, partial_bits=15, latch_bits=16),
        memories={m.name: m.record() for m in (pair, total)},
        address_spaces=dict(
            host=dict(unit="byte", bytes_per_unit=1),
            pair=dict(unit="local_row", bytes_per_unit=5),
            total=dict(unit="local_row", bytes_per_unit=2),
        ),
        mappings=dict(matmul=mapping), transfers=dict(port=dma.record()),
        programming=dict(ingress="rocc_ready_valid", issue_order="in_order",
                         hazard_policy="blocking", retirement="completion",
                         wait_instructions=[]),
    )
    app = workloads(
        TARGET, matmuls=(Matmul("five_taps", m=1, k=5, n=1, seed=73,
                                input_bound=11),),
        probes=(), acceptance=dict(kind="exact_integer",
                                   scope="bounded five-tap dot"),
        unresolved=(),
    )
    return Design(sw, nums, isa, app, source_hashes={})


if __name__ == "__main__":
    print(build().sha256)
