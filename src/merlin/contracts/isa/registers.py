"""Register-backed products and local vector transfers derived from decoded operands."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..formulas import Formula, all_of, bits, sext
from ..hardware.families import MatrixProduct
from ..programming import (
    IssueTiming,
    MatrixCapability,
    MatrixOperands,
    RegisterFile,
    Step,
)
from ..views import Record
from .rv32 import InstructionCatalog, RegisterBankEncoding, SignedOperand


@dataclass(frozen=True, kw_only=True)
class RegisterProducts:
    """A family of matrix engines with a common register interface."""

    activation: RegisterBankEncoding
    weights: RegisterBankEncoding
    sums: RegisterBankEncoding
    push: str
    first: str
    accumulate: str
    pop: str
    seed: str | None = None
    transpose_weights: bool = False

    def unit(
        self,
        isa: InstructionCatalog,
        name: str,
        *,
        suffix: str,
        product: MatrixProduct,
        result: Record,
        timing: IssueTiming,
    ) -> MatrixCapability:
        def file(bank: RegisterBankEncoding) -> RegisterFile:
            return RegisterFile(bank.register_file, bank.storage)

        weights, sums = file(self.weights), file(self.sums)

        def step(command: str) -> Step:
            return Step.selecting(isa[command + suffix], weights, sums)

        return MatrixCapability(
            name,
            product.tile,
            MatrixOperands(file(self.activation), weights, sums),
            product.arithmetic,
            result,
            family=product.family,
            load_weights=step(self.push),
            load_seed=step(self.seed) if self.seed else None,
            first_product=step(self.first),
            next_product=step(self.accumulate),
            readout=step(self.pop),
            tracker=timing,
            transpose_weights=self.transpose_weights,
        )

    def commands(
        self,
        instructions: Record,
        *,
        selector: str,
        engines: Mapping[str, int],
        variants: Mapping[str, object],
        conversions: tuple[str, ...] = (),
    ) -> ProductCommands:
        """Check the encoded selector, mathematical operation and slot access for every engine."""
        if not engines or len(set(engines.values())) != len(engines):
            raise ValueError("expected distinct matrix engine selectors")
        products = {self.first, self.accumulate}
        required = {self.push, self.pop, *products, *((self.seed,) if self.seed else ())}
        if required - variants.keys() or not self.weights.name:
            raise ValueError("incomplete register product interface")
        result = ProductCommands(self.weights.name, [], [], {}, {})
        for base in variants:
            for suffix, number in engines.items():
                key = base + suffix
                command = instructions[key]
                if command["fixed"].get(selector) != number:
                    raise ValueError(f"{key} disagrees with the engine selector")
                meaning = {case.get("identity") or case["op"] for case in command["cases"]}
                if base in products and meaning == {"matmul"}:
                    result.products.append(key)
                elif base not in products and len(meaning) == 1 and meaning <= {"move", *conversions}:
                    result.moves.append(key)
                else:
                    raise ValueError(f"{key} has an unexpected matrix operation")
                slots = [
                    operand
                    for operand in command.get("register_operands", ())
                    if operand["register_file"] == self.weights.register_file
                ]
                expected = "write" if base == self.push else "read" if base in products else None
                if slots or expected:
                    if (
                        len(slots) != 1
                        or slots[0]["field"] != result.slot
                        or slots[0]["access"] != expected
                        or expected is None
                    ):
                        raise ValueError(f"{key} has an inconsistent weight slot")
                    (result.writes if expected == "write" else result.reads)[key] = number
        return result


@dataclass(frozen=True)
class ProductCommands:
    slot: str
    products: list[str]
    moves: list[str]
    reads: dict[str, int]
    writes: dict[str, int]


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
