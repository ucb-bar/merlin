"""An array that latches a weight tile and an accumulation destination before issue."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from ..formulas import all_of, negate
from ..programming import (
    PRODUCT_INDEXING,
    MatrixCapability,
    MatrixOperands,
    Memory,
    RegisterFile,
    RowTransfer,
    Step,
)
from ..views import Record
from .operands import Registers
from .rocc import Form, InstructionCatalog
from .rocc_binding import Fields
from .row_interface import ProductPort
from .traversal import ProductStages


def sentinel(case: Record, operand: str) -> dict[str, int]:
    """A required match on one entire operand supplies its unused-address encoding."""
    matches = []
    for expression, truth in case["when"]:
        if not truth or expression[0] != "all":
            continue
        terms = expression[1:]
        controls = {
            field[1]: value
            for field, value in terms
            if field[0] == "this" and field[1].startswith(operand + "_") and type(value) is int
        }
        if controls:
            if len(controls) != len(terms):
                raise ValueError("ambiguous sentinel match across operands")
            matches.append(controls)
    if len(matches) != 1:
        raise ValueError("expected a single required unused operand match")
    return matches[0]


def _previous(reference: object, form: str) -> str:
    match reference:
        case ["last", str(owner), str(field)] if owner == form:
            return field
    raise ValueError(f"expected a persistent field from {form}")


@dataclass(frozen=True, kw_only=True)
class PreloadedRows:
    """Fixed row addressing, with a selected result bank and a preloaded right operand."""

    isa: InstructionCatalog
    stages: ProductStages
    config: str
    execute: str
    unused: str
    destination_flag: str

    def _form(self, command: str, name: str | None = None) -> Form:
        forms = [
            f
            for f in self.isa[self.isa.aliases.get(command, command)].payloads
            if (name is None or name == f.name) and f.availability not in ("disabled", "reserved")
        ]
        if len(forms) != 1:
            raise ValueError(f"expected one active form for {command}")
        return forms[0]

    @cached_property
    def product(self) -> Record:
        setup = self._form(self.stages.setup)
        first = self._form(self.stages.first)
        cases = first.behavior["cases"]
        if len(cases) != 1 or cases[0]["op"] != "matmul":
            raise ValueError("expected one matrix product with a preloaded right operand")
        case: Record = cases[0]
        if [["last", setup.name, self.destination_flag], True] not in case["when"]:
            raise ValueError("the product must select its destination from the setup command")
        return case

    def mapping(
        self,
        name: str,
        *,
        tile: tuple[int, int, int],
        registers: Registers,
        operand: Memory,
        accumulator: Memory,
        equation: str,
        result: Record,
        accumulate: str,
        readout: Step,
    ) -> MatrixCapability:
        lhs, rhs = self.product["reads"]
        (dest,) = self.product["writes"]
        if (
            lhs["memory"] != operand.name
            or rhs["memory"] != operand.name
            or dest["memory"] != accumulator.name
            or not rhs.get("through")
        ):
            raise ValueError("row stores or weight register disagree with the matrix equation")
        flag = _previous(dest["accumulate"], self._form(self.stages.setup).name)
        setup, first, _ = (self.isa.aliases.get(key, key) for key in self.stages.order)
        controls: dict[str, int | str] = {flag: accumulate, self.destination_flag: 1}
        load = self.isa.step(setup, None, **controls)
        multiply = self.isa.step(first, None, **sentinel(self.product, self.unused))
        operands = MatrixOperands(operand, RegisterFile(rhs["through"], registers), accumulator)
        return MatrixCapability(
            name,
            tile,
            operands,
            equation,
            result,
            retained=("rhs",),
            indexing=PRODUCT_INDEXING,
            load_weights=load,
            first_product=multiply,
            next_product=multiply,
            readout=readout,
        )

    def rows(
        self,
        *,
        flush: str,
        load: str,
        store: str,
        host_pitch: str,
        gain: str,
        repeat: str,
    ) -> RowTransfer:
        read = self.isa.step(self.config, load)
        write = self.isa.step(self.config, store)
        work = self.isa.step(self.config, self.execute)
        lhs, _ = self.product["reads"]
        (dest,) = self.product["writes"]
        return RowTransfer(
            flush=self.isa[flush].name,
            host_pitch=read.field(host_pitch, write),
            input_pitch=work.field(_previous(lhs["stride"], self.execute)),
            output_pitch=work.field(_previous(dest["stride"], self.execute)),
            gain=work.field(gain, write),
            repeat=read.field(repeat),
            unused_operand=self.unused,
        )

    def port(self, *, preload: str, mode: tuple[str, int], require_clear: tuple[str, ...]) -> ProductPort:
        """A contiguous projection applies only to a full configuration with unit output pitch."""
        setup = self._form(self.stages.setup)
        config = self._form(self.config, self.execute)
        rtl = next(
            (key for key, name in self.isa.aliases.items() if name == self.config),
            self.config,
        )
        settings = Fields(config.registers, scope=f"{rtl}.{config.name}")
        (dest,) = self.product["writes"]
        unit = getattr(settings, _previous(dest["stride"], self.execute)) == 1
        active = getattr(settings, mode[0]) == mode[1]
        current = getattr(Fields(setup.registers), self.destination_flag)
        prior = getattr(Fields(setup.registers, scope=self.stages.setup), self.destination_flag)
        return ProductPort(
            stages=self.stages,
            preload=preload,
            preload_requires=all_of(active, unit, current),
            product_requires=all_of(
                active,
                *(negate(getattr(settings, key)) for key in require_clear),
                unit,
                prior,
            ),
        )
