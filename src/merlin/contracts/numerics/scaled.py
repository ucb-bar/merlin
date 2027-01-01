"""Typed block-scaled dot products and their public numerical records."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field

from ..isa.operands import Result, Tile, Value
from ..views import Numerics, Record
from . import numerical_contract
from .arithmetic import unsigned
from .blocks import BlockScale, PackedFormat
from .declarations import BinaryFloat, Term, external_reduction

# Model identifiers describe the packed ABI. The tile dialect checks the full arithmetic contract.
BYTE_REFERENCE = "mx_fp8_block_reference"
PAIR_REFERENCE = "mx_packed_block_reference"


def _dtype(fmt: BinaryFloat) -> str:
    return fmt.name.removesuffix(".raw")


def _precision(fmt: BinaryFloat | tuple[int, int]) -> tuple[int, int]:
    """The reduction record stores field widths and implies the conventional exponent bias."""
    if isinstance(fmt, BinaryFloat):
        if fmt.bias != (1 << (fmt.exponent_bits - 1)) - 1:
            raise ValueError("field widths cannot represent a custom exponent bias")
        return fmt.exponent_bits, fmt.fraction_bits
    return fmt


@dataclass(frozen=True)
class Truncate:
    """Truncate the product significand, then optionally flush and clamp."""

    fraction_bits: int
    flush_below_exp: int | None = None
    saturate: int | None = None

    def __post_init__(self) -> None:
        if type(self.fraction_bits) is not int or self.fraction_bits < 0:
            raise ValueError("expected a nonnegative fraction width")
        if self.flush_below_exp is not None and type(self.flush_below_exp) is not int:
            raise TypeError("the flush threshold is a binary exponent")
        if self.saturate is not None and (type(self.saturate) is not int or self.saturate < 1):
            raise ValueError("expected a positive saturation magnitude")

    def __call__(self, product: Term) -> Term:
        return Term(self, (product,))

    @property
    def key(self) -> str:
        """Stable model identifier used for exact reference admission."""
        key = f"truncate_to_{self.fraction_bits}_fraction_bits"
        if self.flush_below_exp is not None:
            exponent = str(self.flush_below_exp).replace("-", "minus")
            key += f"_flush_below_2pow_{exponent}"
        return key if self.saturate is None else f"{key}_saturate_at_{self.saturate}"

    def describe(self) -> str:
        names = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")
        width = names[self.fraction_bits] if self.fraction_bits < len(names) else str(self.fraction_bits)
        text = f"truncate to {width} fraction bits"
        if self.flush_below_exp is not None:
            text += f", flush below 2^{self.flush_below_exp}"
        return text if self.saturate is None else f"{text} and saturate at magnitude {self.saturate}"


@dataclass(frozen=True)
class BlockProduct:
    """One externally evaluated reduction. Direct bytes carry trailing scales. Pairs use a scale plane."""

    name: str
    format: PackedFormat
    product: Truncate

    @property
    def operand_name(self) -> str:
        return "operand" if self.format.elements_per_byte == 1 else self.format.name

    def reduction(self, accumulator: BinaryFloat, codec: str) -> Record:
        fmt, result = self.format, _dtype(accumulator)
        if not self.name.isidentifier():
            raise ValueError("expected a named reduction")
        engine = BYTE_REFERENCE if fmt.elements_per_byte == 1 else PAIR_REFERENCE
        policy: Record = {
            "model": {"engine": engine, "version": 1},
            "product": self.product.key,
            "scale_domain": "paired_exponent_in_normal_range",
            "output_domain": f"normal_or_zero_{result}",
        }
        if fmt.elements_per_byte == 1:
            dtype, scale = fmt.operand.layout.lower(), codec.lower()
            reason = ("MX block-scaled arithmetic uses the selected packed block contract. "
                      "The scalar integer reference does not evaluate it.")
            policy.update(
                activation=f"{dtype}_codes_with_final_{scale}_column",
                weight=f"{dtype}_codes_with_final_{scale}_row",
                result=result,
                input_domain=f"finite_{dtype}_codes_and_finite_{scale}_scales",
            )
        elif fmt.elements_per_byte == 2:
            reason = "The block-scaled recurrence is evaluated by the typed tile reference."
            policy.update(
                format=fmt.name + ("_lut" if fmt.tile else ""),
                execute_format=fmt.config_code,
                codebook_bytes_per_pair=fmt.codebook_bytes,
                layout=f"codes_then_{codec.lower()}_then_codebook",
                activation_pairs=fmt.packing.activation,
                weight_pairs=fmt.packing.weight,
            )
            if fmt.tile:
                policy["tile_codebook"] = fmt.tile.record()
        else:
            raise ValueError("expected a direct byte or a pair of codes")
        return external_reduction(
            operand=self.operand_name,
            partial_sum="lane_storage",
            accumulator=result,
            result=result,
            policy=policy,
            unsupported=reason,
        )


@dataclass(frozen=True, kw_only=True)
class BlockRounding:
    """Width before signed distance and the optional lane code for a poisoned result.

    With no override, apply ordinary scalar rounding to the normalized value.
    A poison byte is truncated to the destination precision before lookup or packing.
    """

    magnitude_bits: int
    poison: int | None = None

    def __post_init__(self) -> None:
        if type(self.magnitude_bits) is not int or not 1 <= self.magnitude_bits <= 31:
            raise ValueError("expected a positive magnitude width below 32 bits")
        if self.poison is not None and (type(self.poison) is not int or not 0 <= self.poison <= 255):
            raise ValueError("poison must be a byte")


@dataclass(frozen=True)
class Codes:
    scales: Scales
    encoding: PackedFormat
    storage: str
    codec: str
    table: tuple[Value, Value, Value, Value] | None


@dataclass(frozen=True)
class Scales:
    source: Tile
    scale: BlockScale


@dataclass(frozen=True, kw_only=True)
class ScaledDot:
    """Divide inputs by scale, RNE at each add, restore scale and accumulate rounded tiles."""

    accumulator: BinaryFloat
    scale: BlockScale
    accumulate: Callable[[tuple[Term, ...], tuple[Term, ...], Term, Term, Term, Truncate], Term]
    _lanes: tuple[tuple[BinaryFloat, ...], ...] = field(init=False)
    direct: BlockProduct
    pairs: tuple[BlockProduct, ...] = ()
    intermediate: BinaryFloat | tuple[int, int] | None = None
    mixed_with: PackedFormat | None = None
    alternate_codecs_require: str | None = None
    conversion: Mapping[str, BlockRounding] | None = None
    operation: str | None = None

    def __call__(self, a: Tile, b: Tile, *, scales: tuple[Value, Value, Value]) -> Result:
        """Bind the two panels and their row, column and reduction scale indices."""
        if not self.operation or not self.operation.isidentifier():
            raise ValueError("name the scaled product before using it in an instruction")
        if len(scales) != 3 or not all(isinstance(v, Value) for v in scales):
            raise ValueError("expected three scale indices")
        return Result(None, a, b, *scales, identity=self.operation)

    def _precision_row(self, width: int, truncate: Truncate) -> tuple[BinaryFloat, ...]:
        """Lower a finite dot only if the ordered, rounded reduction represents every step."""
        a = tuple(Term(("lhs", i)) for i in range(width))
        b = tuple(Term(("rhs", i)) for i in range(width))
        sa, sb, seed = Term("scale_a"), Term("scale_b"), Term("previous")
        result = self.accumulate(a, b, sa, sb, seed, truncate)
        if not isinstance(result, Term):
            raise TypeError("expected a rounded dot result")
        add, = result.inputs(self.accumulator)
        previous, scaled = add.inputs("add")
        restored, = scaled.inputs(self.accumulator)
        left, scale_b = restored.inputs("multiply")
        partial, scale_a = left.inputs("multiply")
        if previous is not seed or scale_a is not sa or scale_b is not sb:
            raise ValueError("expected both scales before accumulation")
        row = []
        for x, y in reversed(tuple(zip(a, b, strict=True))):
            fmt = partial.op
            if not isinstance(fmt, BinaryFloat) or fmt.bits > self.accumulator.bits:
                raise ValueError("expected one lane format per term within accumulator precision")
            _precision(fmt)
            update, = partial.inputs(fmt)
            carry, term = update.inputs("add")
            partial, = carry.inputs(fmt)
            product, = term.inputs(fmt)
            raw, = product.inputs(truncate)
            lhs, rhs = raw.inputs("multiply")
            if lhs is not x or rhs is not y:
                raise ValueError("dot operands must be paired in term order")
            row.append(fmt)
        if type(partial.op) is not int or partial.op != 0 or partial.operands or row[0] != self.accumulator:
            raise ValueError("expected a zero seed and accumulator precision in the last lane")
        return tuple(reversed(row))

    def __post_init__(self) -> None:
        if (
            self.direct.format.elements_per_byte != 1
            or self.direct.format.tile
            or any(p.format.elements_per_byte != 2 for p in self.pairs)
        ):
            raise ValueError("expected a direct byte and optional packed pairs")
        for keys in (
            (f.name for f in self.formats),
            (f.config_code for f in self.formats),
            (p.name for p in self.products),
        ):
            if len(set(keys)) != len(self.products):
                raise ValueError("duplicate format, selector or reduction")
        lanes: dict[int, tuple[BinaryFloat, ...]] = {}
        for product in self.products:
            for width in product.format.decoder_meshes:
                row = self._precision_row(width, product.product)
                if lanes.setdefault(width, row) != row:
                    raise ValueError("lane precision must agree across products of the same width")
        object.__setattr__(self, "_lanes", tuple(lanes[w] for w in sorted(lanes)))
        if self.intermediate is not None:
            e, m = _precision(self.intermediate)
            if type(e) is not int or type(m) is not int or e < 1 or m < 0 or e + m + 1 >= self.accumulator.bits:
                raise ValueError("invalid intermediate precision")
        if self.mixed_with is not None and self.mixed_with not in self.formats:
            raise ValueError("undeclared mixed format")
        if self.conversion is not None and (
            not self.conversion or any(
                not isinstance(name, str) or not name.strip() or not isinstance(rule, BlockRounding)
                for name, rule in self.conversion.items()
            )
        ):
            raise ValueError("expected named block conversion models")
        if self.scale.nonfinite_code != 255:
            raise ValueError("expected an eight-bit exponent scale")
        if self.alternate_codecs_require is not None and not self.alternate_codecs_require.isidentifier():
            raise ValueError("expected a named feature for alternate codecs")

    @property
    def products(self) -> tuple[BlockProduct, ...]:
        return self.direct, *self.pairs

    @property
    def formats(self) -> tuple[PackedFormat, ...]:
        return tuple(p.format for p in self.products)

    def select(self, name: str) -> PackedFormat:
        for fmt in self.formats:
            if fmt.name == name:
                return fmt
        raise ValueError(f"unknown projection profile {name!r}")

    def quantizer(self, fmt: PackedFormat, storage: str, *, finite_only: bool = False) -> Callable[..., tuple[Codes, Scales]]:
        """Use the same direct, indexed or intermediate rounding path as the dot product."""
        if not self.conversion or fmt not in self.formats or not storage.isidentifier():
            raise ValueError("expected a declared format, storage and conversion policy")
        if finite_only and fmt != self.direct.format:
            raise ValueError("finite-only output requires the direct format")
        codec = fmt.operand.layout.lower()
        if fmt.tile:
            codec += "_index"
        elif fmt.elements_per_byte > 1 and self.intermediate is not None:
            e, m = _precision(self.intermediate)
            codec += f"_via_e{e}m{m}"
        elif finite_only:
            codec += "fn"

        def convert(source: Tile, *, table: tuple[Value, Value, Value, Value] | None = None) -> tuple[Codes, Scales]:
            if (table is None) != (fmt.tile is None):
                raise ValueError("codebook port and encoding disagree")
            if table is not None and (len(table) != 4 or not all(isinstance(v, Value) for v in table)):
                raise ValueError("expected a table base, count, width and row exponent")
            scales = Scales(source, self.scale)
            return Codes(scales, fmt, storage, codec, table), scales

        return convert

    def reductions(self) -> dict[str, Record]:
        return {op.name: op.reduction(self.accumulator, self.scale.exponent_codec) for op in self.products}

    def contract(
        self, target: str, mesh: int, projection: PackedFormat, *, vector: BinaryFloat,
        lane_bits: int, extra_formats: Mapping[str, BinaryFloat | Record], zero_seed: tuple[BlockProduct, ...] = (),
        unresolved: tuple[str, ...] = (),
        raw_readout: str | None = None, elementwise: Record | None = None,
    ) -> Numerics:
        """Derive the public reduction names and initial conditions from the same products."""
        if len({op.name for op in zero_seed}) != len(zero_seed) or any(op not in self.products for op in zero_seed):
            raise ValueError("expected distinct declared products with a zero seed")
        policy = self.policy(mesh, projection, vector=vector)
        if zero_seed:
            policy["initial_accumulator"] = {op.name: "zero" for op in zero_seed}
        storage = unsigned(lane_bits)
        if lane_bits < self.accumulator.bits:
            raise ValueError("lane storage is narrower than a declared arithmetic lane")
        ports: dict[str, BinaryFloat | Record] = {op.operand_name: op.format.operand for op in self.products}
        ports[_dtype(self.accumulator)] = self.accumulator
        reserved = ports.keys() | {"lane_storage"}
        if len(reserved) != len(self.products) + 2 or reserved & extra_formats.keys():
            raise ValueError("a numerical format would overwrite a reduction port")
        output = _dtype(self.accumulator)
        return numerical_contract(
            target, formats={**ports, **extra_formats, "lane_storage": storage}, functions={},
            reductions=self.reductions(), policy=policy, unresolved=unresolved, elementwise=elementwise,
            readouts={raw_readout: {"input": output, "output": output, "steps": []}} if raw_readout else None,
        )

    def policy(self, mesh: int, projection: PackedFormat, *, vector: BinaryFloat) -> Record:
        if type(mesh) is not int or projection not in self.formats or mesh not in projection.decoder_meshes:
            raise ValueError("decoder projection format and mesh have no upstream workload profile")
        lanes = {str(len(row)): [list(_precision(fmt)) for fmt in row] for row in self._lanes}
        output = _dtype(self.accumulator).upper()
        policy: Record = {
            "selected_projection": projection.name,
            "projection_formats": [f.record() for f in self.formats],
            "scale_block": self.scale.elements,
            "operand_scale": self.scale.record(self.scale.exponent_codec),
            "input_scale_direction": "divide",
            "output_scale_direction": "multiply",
            "product": self.direct.product.describe(),
            "lane_precision_by_mesh": lanes,
            "reduction": "round the incoming sum and the product to lane precision (nearest even), add them, and "
            "round the sum to lane precision (nearest even)",
            "tile_accumulation": f"scale tile sum, round to {output}, accumulate tiles in {output}",
            "vpu_format": vector.name,
            "host_packing": projection.packing.equations(),
        }
        if self.conversion:
            policy["block_conversion"] = {name: asdict(rule) for name, rule in self.conversion.items()}
        for op in self.pairs:
            fmt = op.format
            if fmt.tile:
                policy[f"{fmt.name}_lut_assignment"] = (
                    f"Normalized input to {fmt.operand.layout}, nearest entry in the codebook, "
                    "ties to the lowest original index"
                )
            elif self.intermediate is not None:
                e, m = _precision(self.intermediate)
                policy[f"{fmt.name}_rounding"] = (
                    f"Round {output} to E{e}M{m} ties-to-even, then pack to saturating {fmt.operand.layout}"
                )
        if self.mixed_with is not None:
            policy["mixed_k_mask"] = (
                f"One bit per {self.scale.elements} K values; zero selects plain {self.direct.format.operand.layout} "
                f"or direct {self.mixed_with.name.upper()}, one selects the primary format."
            )
        if self.alternate_codecs_require:
            policy["scale_codec_requirement"] = f"Alternate codecs require {self.alternate_codecs_require}."
            policy["optional_scale_codecs"] = [
                "E8M0",
                "E8M0_RNE",
                *(f"E{x}M{8 - x}_unsigned_relative_base" for x in range(2, 8)),
            ]
        return policy
