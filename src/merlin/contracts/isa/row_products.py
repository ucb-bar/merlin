"""An array that latches a weight tile and an accumulation destination before issue."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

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
    register_state,
)
from ..views import Record
from .operands import InstructionCase, OperandMatch, Tile, Value
from .projections import LoadPort, load_context
from .rocc import Form, InstructionCatalog
from .rocc_binding import Fields, RoCCBinding
from .traversal import ProductStages


def _retained(reference: object, form: str | None = None) -> tuple[str, str]:
    match reference.node if isinstance(reference, Value) else reference:
        case ["last", str(owner), str(field)] if form is None or owner == form:
            return owner, field
    raise ValueError("expected a persistent field" + (f" from {form}" if form else ""))


def _previous(reference: object, form: str) -> str:
    return _retained(reference, form)[1]


def _enabled(form: Form, settings: Fields) -> Formula:
    """Translate the complete configuration cases from the ISA to physical field predicates."""
    alternatives = []
    for case in form.cases:
        if case.writes or case.updates:
            continue
        terms: list[Formula] = []
        for test, truth in case.conditions:
            match test.node:
                case ["this", str(name)]:
                    flag = settings[name]
                case ["==", Value() as field, int(expected)]:
                    flag = settings[field.field()] == expected
                case _:
                    raise ValueError(f"unsupported product setting predicate {test}")
            terms.append(flag if truth else negate(flag))
        if not terms:
            return Formula.constant(1)
        alternatives.append(terms[0] if len(terms) == 1 else all_of(*terms))
    if not alternatives:
        raise ValueError("expected a complete product setting")
    return alternatives[0] if len(alternatives) == 1 else any_of(*alternatives)


class _Readout(NamedTuple):
    mode: Form
    gain: str
    activation: str
    value: int
    pitch: str


@dataclass(frozen=True, kw_only=True)
class ScaledRows:
    """Host loads, a preloaded right operand and raw or scaled accumulator stores.

    Pitches in the tile equations identify the three retained configuration forms.
    """

    isa: InstructionCatalog
    setup: str
    config: str
    load: str
    store: str
    flush: str
    repeat: str
    destination_flag: str
    source_flag: str
    full: str

    @cached_property
    def stages(self) -> ProductStages:
        return ProductStages.resident(self.isa, self.setup)

    def form(self, command: str, name: str | None = None) -> Form:
        return self.isa[self.isa.aliases.get(command, command)].payload(name)

    @cached_property
    def product(self) -> InstructionCase:
        setup = self.form(self.stages.setup)
        first = self.form(self.stages.first)
        cases = first.cases
        if len(cases) != 1 or cases[0].result.op != "matmul" or len(cases[0].result.reads) != 2:
            raise ValueError("expected one matrix product with a preloaded right operand")
        case = cases[0]
        if (["last", setup.name, self.destination_flag], True) not in case.tests:
            raise ValueError("the product must select its destination from the setup command")
        return case

    @property
    def unused(self) -> OperandMatch:
        patterns = [test for test, required in self.product.conditions
                    if required and isinstance(test, OperandMatch) and test.current]
        if len(patterns) != 1:
            raise ValueError("expected a single required unused operand match")
        return patterns[0]

    @property
    def weights(self) -> RegisterFile:
        _, rhs = self.product.result.tiles
        state = register_state(self.isa)
        if not rhs.through or rhs.through not in state:
            raise ValueError("the product must name a declared weight register")
        return RegisterFile(rhs.through, state[rhs.through])

    def mapping(
        self,
        name: str,
        *,
        product: MatrixProduct,
        operand: Memory,
        accumulator: Memory,
        result: Record,
        accumulate: str,
    ) -> MatrixCapability:
        if product.family.stationary not in (None, "rhs"):
            raise ValueError("a preloaded right operand cannot use a different stationary operand")
        weights = self.weights
        if product.tile[1:] != (weights.holds.lanes, weights.holds.rows):
            raise ValueError("weight register dimensions disagree with the product")
        result_write = self.product.result
        lhs, rhs = result_write.tiles
        dest = result_write.destination
        if (
            lhs.memory != operand.name
            or rhs.memory != operand.name
            or dest.memory != accumulator.name
        ):
            raise ValueError("row stores or weight register disagree with the matrix equation")
        flag = _previous(dest.accumulate, self.form(self.stages.setup).name)
        setup, first, _ = (self.isa.aliases.get(key, key) for key in self.stages.order)
        controls: dict[str, int | str] = {flag: accumulate, self.destination_flag: 1}
        load = self.isa.step(setup, None, **controls)
        multiply = self.isa.step(first, None, **self.unused.controls)
        operands = MatrixOperands(operand, weights, accumulator)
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
            readout=self.raw,
        )

    @property
    def load_mode(self) -> Form:
        name, _, _ = load_context(self.form(self.load).cases)
        return self.form(self.config, name)

    @cached_property
    def transfer(self) -> RowTransfer:
        output = self._readout
        read = self.isa.step(self.config, self.load_mode.name)
        write = self.isa.step(self.config, output.mode.name)
        lhs, _ = self.product.result.tiles
        execute, stride = _retained(lhs.stride)
        work = self.isa.step(self.config, execute)
        return RowTransfer(
            flush=self.isa[self.flush].name,
            host_pitch=read.field(output.pitch, write),
            input_pitch=work.field(stride),
            output_pitch=work.field(_previous(self.product.result.destination.stride, execute)),
            gain=work.field(output.gain, write),
            repeat=read.field(self.repeat),
            unused_operand=self.unused.operand,
        )

    def _config_scope(self, form: str) -> str:
        return f"{self.isa.signals[self.config]}.{form}"

    def bind_product(self, binding: RoCCBinding, *, preload: str) -> None:
        """The full execute mode gates both the preload and its consumer."""
        execute, _ = _retained(self.product.result.tiles[0].stride)
        config = self.form(self.config, execute)
        settings = Fields(config.registers, scope=self._config_scope(execute))
        active = _enabled(config, settings)
        source: str | Record = preload
        transpose = self.product.result.tiles[1].transposed
        if transpose is not False:
            flag = Formula.constant(1) if transpose is True else settings[_previous(transpose, execute)]
            source = {"field": preload, "row_stride": 1, "transposed": str(flag)}
        setup = self.stages.setup
        registers = self.form(setup).registers
        current = Fields(registers)[self.destination_flag]
        prior = Fields(registers, scope=setup)[self.destination_flag]
        binding.command(setup, reads=(source,), requires=all_of(active, current))
        binding.operation("matmul", extra_reads=(self.unused.operand,), requires=all_of(active, prior))

    @cached_property
    def _readout(self) -> _Readout:
        cases = self.form(self.store).cases
        scaled = [case for case in cases if case.result.op == "rescale"]
        if len(scaled) != 1 or self.source_flag == self.full:
            raise ValueError("expected a single scaled store and two distinct readout controls")
        (case,) = scaled
        _, (source, factor, activation), dest = case.result
        result = self.product.result.destination
        if (
            not isinstance(source, Tile) or source.memory != result.memory
            or dest.memory != "host"
            or (["this", self.full], False) not in case.tests
            or (["this", self.source_flag], True) not in case.tests
        ):
            raise ValueError("scaled readout must select the accumulator with the full-width flag clear")
        match activation.node if isinstance(activation, Value) else None:
            case ["==", selector, int(value)] if type(value) is int:
                form, pitch = _retained(dest.stride)
                mode = self.form(self.config, form)
                if mode.bank:
                    raise ValueError("expected a single store context")
                return _Readout(mode, _previous(factor, form), _previous(selector, form), value, pitch)
        raise ValueError("expected activation selected by equality with a constant")

    @property
    def raw(self) -> Step:
        return self.isa.step(self.store, None, **{self.source_flag: 1, self.full: 1})

    def readout(self, unit: MatrixCapability) -> Step:
        raw = self.raw
        if unit.readout is None or unit.readout.instruction is not raw.instruction or unit.readout != raw:
            raise ValueError("expected the raw readout of this array")
        return raw

    def scaled(self, unit: MatrixCapability) -> Record:
        self.readout(unit)
        output = self._readout
        controls: dict[str, int | str] = {output.activation: output.value, output.gain: "scale"}
        return unit.scaled_readout(
            full=self.full,
            bias=self.isa.step(self.load, None, **{self.destination_flag: 1}),
            setting=self.isa.step(self.config, output.mode.name, **controls),
            scale=output.gain,
            relu=output.activation,
            columns=unit.tile[1],
        )

    @property
    def store_mode(self) -> Form:
        return self._readout.mode

    @property
    def store_pitch(self) -> Formula:
        form = self.store_mode
        return Fields(form.registers, scope=self._config_scope(form.name))[self._readout.pitch]

    @property
    def load_ports(self) -> tuple[LoadPort, ...]:
        """Use the same bank, pitch field and bounds as a direct load."""
        return LoadPort.banks(self.isa, self.load, shared_pitch=(self.load_mode, self._readout.pitch))
