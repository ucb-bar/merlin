"""Register-backed products and local vector transfers derived from decoded operands."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, all_of, bits, sext
from ..hardware.families import MatrixProduct
from ..programming import (
    IssueTiming,
    MatrixCapability,
    MatrixOperands,
    RegisterFile,
    Step,
    register_state,
)
from ..views import Record
from .operands import Value
from .rv32 import (
    Commands,
    Instruction,
    InstructionCatalog,
    SignedOperand,
)


class RegisterProducts:
    """Bind a register product once, then use the same equations for placement and traffic."""

    def __init__(self, isa: InstructionCatalog, layout: Commands, *, conversions: tuple[str, ...] = ()) -> None:
        if layout.variants is None:
            raise ValueError("expected a replicated matrix register interface")
        selector, engines = layout.variants
        self.engines = dict(engines)
        # Infer register roles from the first copy. Check every copy against it below.
        suffix = next(iter(engines))
        commands = {base: isa[base + suffix] for base in layout.selectors}
        product = next((op.tile for op in commands.values() if op.tile.operation == "matmul"), None)
        if product is None or len(product.sources) != 2 or not isinstance(product.sources[1].at, Value):
            raise ValueError("expected a two-input matrix product with a weight slot")
        self.slot = product.sources[1].at.field()
        a, b, c = (tile.memory for tile in (*product.sources, product.destination))
        state = register_state(isa)
        if len({a, b, c}) != 3 or not {a, b, c} <= state.keys():
            raise ValueError("expected three distinct declared matrix register files")
        self.activation, self.weights, self.sums = (RegisterFile(name, state[name]) for name in (a, b, c))
        transfers = {(a, b): "weights", (a, c): "seed", (c, a): "readout"}
        self.roles: dict[str, str] = {}
        if type(product.sources[1].transposed) is not bool:
            raise ValueError("expected a fixed weight orientation")
        self.transpose = product.sources[1].transposed
        for base, op in commands.items():
            eq = op.tile
            dst, sources = eq.destination, eq.sources
            if dst.transposed is not False:
                raise ValueError(f"{op.name}: expected a direct destination")
            if eq.operation == "matmul":
                if (len(eq.value.reads) != 2 or [x.memory for x in sources] != [a, b] or dst.memory != c
                        or sources[0].transposed is not False
                        or sources[1].transposed is not self.transpose or type(dst.accumulate) is not bool):
                    raise ValueError(f"{op.name}: inconsistent matrix product")
                role = "next" if dst.accumulate else "first"
            else:
                if len(sources) != 1 or dst.accumulate is not False or sources[0].transposed is not False:
                    raise ValueError(f"{op.name}: expected a matrix transfer")
                role = transfers.get((sources[0].memory, dst.memory), "")
                if eq.operation in conversions and eq.operation != "move" and role in ("seed", "readout"):
                    continue
                if not role or eq.operation != "move" or len(eq.value.reads) != 1:
                    raise ValueError(f"{op.name}: unexpected matrix transfer")
            if role in self.roles:
                raise ValueError(f"{op.name}: ambiguous {role} command")
            self.roles[role] = base
        if not {"weights", "first", "next", "readout"} <= self.roles.keys():
            raise ValueError("incomplete register product interface")

        # The traffic view follows selector order, even if decode groups commands by engine.
        self.instructions: dict[str, Instruction] = {}
        self.products: list[str] = []
        self.moves: list[str] = []
        self.reads: dict[str, int] = {}
        self.writes: dict[str, int] = {}
        for base, op in commands.items():
            multiply = op.tile.operation == "matmul"
            access = "write" if base == self.roles["weights"] else "read" if multiply else None
            slots = [(p.name, p.access) for p in op.registers if p.register_file == b]
            if slots != ([(self.slot, access)] if access else []):
                raise ValueError(f"{op.name} has an inconsistent weight slot")
            for suffix, number in engines.items():
                key = base + suffix
                member = isa[key]
                if (member.form != layout.form or member.operands != layout.ports(base) or member.tile is not op.tile
                        or member.selectors != {**layout.selectors[base], selector.name: number}):
                    raise ValueError(f"{key} disagrees with the replicated instruction")
                self.instructions[key] = member
                (self.products if multiply else self.moves).append(key)
                if access:
                    (self.writes if access == "write" else self.reads)[key] = number

    def unit(self, name: str, *, suffix: str, product: MatrixProduct, result: Record, timing: IssueTiming) -> MatrixCapability:
        if suffix not in self.engines:
            raise ValueError(f"unknown matrix engine {suffix}")
        steps = {role: Step.selecting(self.instructions[base + suffix], self.weights, self.sums)
                 for role, base in self.roles.items()}
        return MatrixCapability(
            name, product.tile, MatrixOperands(self.activation, self.weights, self.sums), product.arithmetic, result,
            family=product.family, load_weights=steps["weights"], load_seed=steps.get("seed"),
            first_product=steps["first"], next_product=steps["next"], readout=steps["readout"],
            tracker=timing, transpose_weights=self.transpose,
        )


@dataclass(frozen=True, kw_only=True)
class VectorTransfer:
    """One aligned register per transfer, entirely within a single bank."""

    memory: str
    row: Formula
    rows: Formula
    row_bytes: Formula
    capacity: Formula
    bank_rows: Formula

    @staticmethod
    def line(base: Formula, offset: SignedOperand, line_slice: tuple[int, int]) -> Formula:
        (immediate,) = offset.parts
        displacement = sext(Formula.symbol(immediate.name), immediate.bit_width) * offset.step
        return bits(base + displacement, *line_slice)

    def bind(self, effects: dict[str, Record], *, load: str, store: str) -> Record:
        if load == store or load not in effects or store not in effects:
            raise ValueError("expected distinct register load and store effects")
        row, count, bank = self.row, self.rows, self.bank_rows
        fits = all_of(row % count == 0, row + count <= self.capacity, row % bank + count <= bank)
        span = {"memory": self.memory, "row": row, "rows": count, "columns": self.row_bytes}
        effects[load].update(reads=[span], requires=fits)
        effects[store].update(writes=[span], requires=fits, host_write=False)
        return {store: {"regions": [{"address": row * self.row_bytes, "row_bytes": count * self.row_bytes}]}}
