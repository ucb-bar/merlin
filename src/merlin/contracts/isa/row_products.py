"""An array that latches a weight tile and an accumulation destination before issue."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from ..formulas import Formula, all_of, any_of, negate
from ..hardware.families import MatrixProduct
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
from .access import WindowCopies
from .operands import Registers
from .projections import LoadPort
from .rocc import Form, InstructionCatalog
from .rocc_binding import Fields
from .row_interface import BankedDMA, ProductPort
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


def _enabled(form: Form, settings: Fields) -> Formula:
    """Translate the complete configuration cases from the ISA to physical field predicates."""
    alternatives = []
    for case in form.behavior["cases"]:
        if case["op"] != "config" or "updates" in case:
            continue
        terms: list[Formula] = []
        for test, truth in case["when"]:
            match test:
                case ["this", str(name)]:
                    flag: Formula = getattr(settings, name)
                case ["==", ["this", str(name)], int(expected)]:
                    flag = getattr(settings, name) == expected
                case _:
                    raise ValueError(f"unsupported product setting predicate {test}")
            terms.append(flag if truth else negate(flag))
        if not terms:
            return Formula.constant(1)
        alternatives.append(terms[0] if len(terms) == 1 else all_of(*terms))
    if not alternatives:
        raise ValueError("expected a complete product setting")
    return alternatives[0] if len(alternatives) == 1 else any_of(*alternatives)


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
        product: MatrixProduct,
        registers: Registers,
        operand: Memory,
        accumulator: Memory,
        result: Record,
        accumulate: str,
        readout: Step,
    ) -> MatrixCapability:
        if product.family.stationary not in (None, "rhs"):
            raise ValueError("a preloaded right operand cannot use a different stationary operand")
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
            product.tile,
            operands,
            product.arithmetic,
            result,
            family=product.family,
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

    def _config_scope(self, form: str) -> str:
        physical = next((key for key, name in self.isa.aliases.items() if name == self.config), self.config)
        return f"{physical}.{form}"

    def port(self, *, preload: str, mode: tuple[str, int] | None = None,
             require_clear: tuple[str, ...] = ()) -> ProductPort:
        """The ISA provides both row strides and the condition for reading the previous result."""
        setup = self._form(self.stages.setup)
        config = self._form(self.config, self.execute)
        settings = Fields(config.registers, scope=self._config_scope(config.name))
        active = _enabled(config, settings) if mode is None else getattr(settings, mode[0]) == mode[1]
        transpose = self.product["reads"][1].get("transposed")
        orientation: Formula | None = None
        if transpose:
            orientation = Formula.constant(1) if transpose is True else getattr(settings, _previous(transpose, self.execute))
        current = getattr(Fields(setup.registers), self.destination_flag)
        prior = getattr(Fields(setup.registers, scope=self.stages.setup), self.destination_flag)
        return ProductPort(
            stages=self.stages,
            preload=preload,
            transpose=orientation,
            preload_requires=all_of(active, current),
            product_requires=all_of(
                active,
                *(negate(getattr(settings, key)) for key in require_clear),
                prior,
            ),
        )


@dataclass(frozen=True, kw_only=True)
class ScaledRows(PreloadedRows):
    """Banked row loads and accumulator stores sharing a host pitch and scale setting.

    Each port names an instruction and its configuration form. A scaled write
    reads the gain and activation selector from that form. The raw case selects
    the same memory and flips only the width control.
    """

    load: tuple[str, str]
    store: tuple[str, str]
    source_flag: str
    full: str

    @cached_property
    def _readout(self) -> tuple[str, str, int, str]:
        opcode, form = self.store
        cases = self._form(opcode).behavior["cases"]
        scaled = [case for case in cases if case["op"] == "rescale"]
        if len(scaled) != 1 or self.source_flag == self.full:
            raise ValueError("expected a single scaled store and two distinct readout controls")
        (case,) = scaled
        source, factor, activation = case["reads"]
        (dest,) = case["writes"]
        (result,) = self.product["writes"]
        if (
            source["memory"] != result["memory"]
            or dest["memory"] != "host"
            or [["this", self.full], False] not in case["when"]
            or [["this", self.source_flag], True] not in case["when"]
        ):
            raise ValueError("scaled readout must select the accumulator with the full-width flag clear")
        match activation:
            case ["==", selector, int(value)] if type(value) is int:
                return _previous(factor, form), _previous(selector, form), value, _previous(dest["stride"], form)
        raise ValueError("expected activation selected by equality with a constant")

    @property
    def raw(self) -> Step:
        return self.isa.step(self.store[0], None, **{self.source_flag: 1, self.full: 1})

    def scaled(self, unit: MatrixCapability) -> Record:
        gain, activation, value, _ = self._readout
        if unit.readout is None or unit.readout.instruction is not self.raw.instruction or unit.readout != self.raw:
            raise ValueError("expected the raw readout of this array")
        controls: dict[str, int | str] = {activation: value, gain: "scale"}
        return unit.scaled_readout(
            full=self.full,
            bias=self.isa.step(self.load[0], None, **{self.destination_flag: 1}),
            setting=self.isa.step(self.config, self.store[1], **controls),
            scale=gain,
            relu=activation,
            columns=unit.tile[1],
        )

    def transfer(self, *, flush: str, repeat: str) -> RowTransfer:
        gain, _, _, pitch = self._readout
        return self.rows(
            flush=flush, load=self.load[1], store=self.store[1], host_pitch=pitch, gain=gain, repeat=repeat
        )

    @property
    def store_pitch(self) -> Formula:
        form = self._form(self.config, self.store[1])
        if form.behavior.get("bank"):
            raise ValueError("expected a single store context")
        return Fields(form.registers, scope=self._config_scope(form.name))[self._readout[3]]

    def load_port(self, command: str) -> LoadPort:
        """Use the same bank, pitch field and bounds as a direct load."""
        config = self._form(self.config, self.load[1])
        return LoadPort.resolve(self.isa, command, shared_pitch=(config, self._readout[3]))

    def load_ports(self, *commands: str) -> tuple[LoadPort, ...]:
        return tuple(self.load_port(command) for command in commands)

    def load_pitch(self, command: str) -> Formula:
        return self.load_port(command).pitch

    def load_settings(self, command: str) -> Fields:
        return self.load_port(command).fields

    def dma(
        self,
        *,
        width: Formula,
        address_bits: Formula,
        copy_fields: tuple[str, ...],
        broadcast_zero_stride: bool,
        zero_is_period: bool,
        window: WindowCopies | None = None,
    ) -> BankedDMA:
        return BankedDMA(
            config=self.isa[self.config],
            load=self.isa[self.load[0]],
            load_mode=self.load[1],
            store_mode=self.store[1],
            selector=self.destination_flag,
            copy_fields=copy_fields,
            width=width,
            address_bits=address_bits,
            broadcast_zero_stride=broadcast_zero_stride,
            zero_is_period=zero_is_period, window=window,
        )
