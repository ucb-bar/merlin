"""Typed block-scaled dot products and their public numerical records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

from ..views import Numerics, Record
from . import numerical_contract
from .arithmetic import unsigned
from .blocks import BlockScale, PackedFormat
from .declarations import BinaryFloat, external_reduction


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
class LaneSchedule:
    """Every group is (lane count, exponent bits, fraction bits). Fill the tail with the accumulator."""

    meshes: tuple[int, ...]
    groups: tuple[tuple[int, int, int], ...] = ()

    def expand(self, mesh: int, accumulator: BinaryFloat) -> tuple[tuple[int, int], ...]:
        if mesh not in self.meshes or type(mesh) is not int or mesh < 1:
            raise ValueError("unknown mesh width")
        lane_bits = accumulator.exponent_bits, accumulator.fraction_bits
        prefix: list[tuple[int, int]] = []
        for count, exponent, fraction in self.groups:
            if (
                any(type(x) is not int for x in (count, exponent, fraction))
                or count < 1
                or exponent < 1
                or fraction < 0
                or 1 + exponent + fraction > accumulator.bits
            ):
                raise ValueError("invalid lane count or precision")
            if len(prefix) + count >= mesh:
                raise ValueError("the last lane must use accumulator precision")
            prefix.extend([(exponent, fraction)] * count)
        return tuple(prefix) + (lane_bits,) * (mesh - len(prefix))


@dataclass(frozen=True)
class _LaneGroup:
    placement: str
    count: int
    format: BinaryFloat


def first(count: int, fmt: BinaryFloat) -> _LaneGroup:
    return _LaneGroup("first", count, fmt)


def next_(count: int, fmt: BinaryFloat) -> _LaneGroup:
    return _LaneGroup("next", count, fmt)


def remaining(fmt: BinaryFloat) -> _LaneGroup:
    return _LaneGroup("remaining", 0, fmt)


class LanePrecision:
    """An ordered prefix of lane formats followed by accumulator precision."""

    def __init__(self, *groups: _LaneGroup) -> None:
        if (len(groups) < 2 or groups[0].placement != "first" or groups[-1].placement != "remaining"
                or any(g.placement != "next" for g in groups[1:-1])):
            raise ValueError("expected first, optional intermediate groups and remaining lanes")
        self.prefix = tuple((g.count, *_precision(g.format)) for g in groups[:-1])
        self.tail = groups[-1].format

    def schedule(self, *meshes: int, accumulator: BinaryFloat) -> LaneSchedule:
        if accumulator != self.tail:
            raise ValueError("remaining lanes must use the accumulator format")
        result = LaneSchedule(meshes, self.prefix)
        for mesh in meshes:
            result.expand(mesh, accumulator)
        return result


@dataclass(frozen=True)
class BlockProduct:
    """One externally evaluated reduction. Direct bytes carry trailing scales. Pairs use a scale plane."""

    name: str
    format: PackedFormat
    product: Truncate
    engine: str
    unsupported: str

    @property
    def operand_name(self) -> str:
        return "operand" if self.format.elements_per_byte == 1 else self.format.name

    def reduction(self, accumulator: BinaryFloat, codec: str) -> Record:
        fmt, result = self.format, _dtype(accumulator)
        if not self.name.isidentifier() or not self.engine.isidentifier():
            raise ValueError("expected named reduction and evaluator")
        policy: Record = {
            "model": {"engine": self.engine, "version": 1},
            "product": self.product.key,
            "scale_domain": "paired_exponent_in_normal_range",
            "output_domain": f"normal_or_zero_{result}",
        }
        if fmt.elements_per_byte == 1:
            dtype, scale = fmt.operand.layout.lower(), codec.lower()
            policy.update(
                activation=f"{dtype}_codes_with_final_{scale}_column",
                weight=f"{dtype}_codes_with_final_{scale}_row",
                result=result,
                input_domain=f"finite_{dtype}_codes_and_finite_{scale}_scales",
            )
        elif fmt.elements_per_byte == 2:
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
            unsupported=self.unsupported,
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


@dataclass(frozen=True, kw_only=True)
class DecoderStudy:
    """Decoder assignments and numerical comparison criteria for a routed model."""

    attention: PackedFormat
    cache: PackedFormat
    router: PackedFormat
    experts: tuple[PackedFormat, ...]
    weight_shift: tuple[PackedFormat, int]
    quality_metric: str
    missing_bound: str

    def record(self, formats: tuple[PackedFormat, ...], scale: BlockScale, output: BinaryFloat) -> Record:
        shifted, shift = self.weight_shift
        if shifted not in self.experts or any(
            f not in formats for f in (self.attention, self.cache, self.router, *self.experts)
        ):
            raise ValueError("decoder study refers to an undeclared format or expert")
        if not self.missing_bound or not self.quality_metric:
            raise ValueError("expected a metric and an explicit unresolved bound")
        return {
            "attention_format": self.attention.name,
            "kv_cache_format": self.cache.name,
            "moe_router_format": self.router.name,
            "moe_expert_formats": [f.name for f in self.experts],
            f"moe_{shifted.name}_weight_scale": asdict(replace(scale, exponent_shift=shift)),
            "kernel_comparison": f"exact {_dtype(output).upper()} bits against the selected independent kernel golden",
            "screening": ["relative_frobenius_error", "cosine_similarity"],
            "quality_metric": self.quality_metric,
            "quality_bound": {"unresolved": self.missing_bound},
        }


@dataclass(frozen=True, kw_only=True)
class ScaledDot:
    """Divide inputs by scale, RNE at each add, restore scale and accumulate rounded tiles."""

    accumulator: BinaryFloat
    scale: BlockScale
    lanes: tuple[LaneSchedule, ...]
    direct: BlockProduct
    pairs: tuple[BlockProduct, ...] = ()
    intermediate: BinaryFloat | tuple[int, int] | None = None
    mixed_with: PackedFormat | None = None
    alternate_codecs_require: str | None = None
    conversion: Mapping[str, BlockRounding] | None = None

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
        meshes = [m for row in self.lanes for m in row.meshes]
        if (
            not meshes
            or len(set(meshes)) != len(meshes)
            or set(meshes) != {m for f in self.formats for m in f.decoder_meshes}
        ):
            raise ValueError("expected one lane schedule per decoder mesh")
        for row in self.lanes:
            for mesh in row.meshes:
                row.expand(mesh, self.accumulator)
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

    def reductions(self) -> dict[str, Record]:
        return {op.name: op.reduction(self.accumulator, self.scale.exponent_codec) for op in self.products}

    def contract(
        self, target: str, mesh: int, projection: PackedFormat, *, vector: BinaryFloat,
        lane_bits: int, extra_formats: Mapping[str, BinaryFloat | Record], zero_seed: tuple[BlockProduct, ...] = (),
        study: DecoderStudy | None = None, unresolved: tuple[str, ...] = (),
        raw_readout: str | None = None, elementwise: Record | None = None,
    ) -> Numerics:
        """Derive the public reduction names and initial conditions from the same products."""
        if len({op.name for op in zero_seed}) != len(zero_seed) or any(op not in self.products for op in zero_seed):
            raise ValueError("expected distinct declared products with a zero seed")
        policy = self.policy(mesh, projection, vector=vector, study=study)
        if zero_seed:
            policy["initial_accumulator"] = {op.name: "zero" for op in zero_seed}
        storage = unsigned(lane_bits)
        # LaneSchedule guarantees that the final lane is also the widest.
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
            reductions=self.reductions(), policy=policy, unresolved=unresolved,
            readouts={raw_readout: {"input": output, "output": output, "steps": []}} if raw_readout else None,
            elementwise=elementwise,
        )

    def policy(
        self, mesh: int, projection: PackedFormat, *, vector: BinaryFloat, study: DecoderStudy | None = None
    ) -> Record:
        if type(mesh) is not int or projection not in self.formats or mesh not in projection.decoder_meshes:
            raise ValueError("decoder projection format and mesh have no upstream workload profile")
        lanes = {
            str(width): [list(pair) for pair in row.expand(width, self.accumulator)]
            for row in self.lanes
            for width in row.meshes
        }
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
        if study is not None:
            policy.update(study.record(self.formats, self.scale, self.accumulator))
        return policy
