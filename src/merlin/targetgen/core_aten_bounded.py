"""Bounded semantic-partition expansion and exact reduction for Core ATen.

The canonical corpus proves one executable witness per overload.  This module deliberately asks a
different question: within a declared, target-independent input grammar, which dtype, shape, layout,
value, and scalar-control partitions are valid in eager PyTorch, and what is the exact smallest set
of those generated cases covering every witnessed partition and pairwise interaction?

Eager rejection never disappears.  Every rejected single or pair is retained with the exception
type and message.  Consequently ``complete`` means complete over the *witnessed feasible bounded
domain* recorded in the same artifact, not over arbitrary tensor programs or all possible values.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from merlin.targetgen._recipe_quantizer import _TORCH_DTYPE
from merlin.targetgen.core_aten_cases import (
    case_document,
    case_document_from_arguments,
    core_aten_cases,
    decode_arguments,
    resolve_overload,
)
from merlin.targetgen.core_aten_cover import exact_minimum_cover, overload_digest
from merlin.targetgen.core_aten_eqsat import quotient_observational_equivalents
from merlin.targetgen.op_form_regimes import FormBounds, classify_capsule, regimes_for_family, smallest_shape_for
from merlin.targetgen.operation_numerics import integer_split_k_limit


@dataclass(frozen=True)
class BoundedCoverageProfile:
    """The publication boundary; changing any field changes the profile digest."""

    schema_version: int = 1
    name: str = "core-aten-semantic-pairwise-v2-int8"
    ranks: tuple[int, ...] = (0, 1, 2, 3, 4)
    extents: tuple[int, ...] = (0, 1, 2, 3, 5)
    max_tensor_elements: int = 256
    dtypes: tuple[str, ...] = (
        "bool",
        "int8",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "complex64",
    )
    shape_partitions: tuple[str, ...] = (
        "scalar",
        "empty",
        "singleton",
        "prime_vector",
        "rectangular",
        "rank3_singleton",
        "rank4",
        "broadcast_pair",
    )
    layout_partitions: tuple[str, ...] = (
        "contiguous",
        "noncontiguous_padded",
        "sliced_offset",
        "zero_stride",
        "channels_last",
    )
    value_partitions: tuple[str, ...] = (
        "ordinary",
        "zero",
        "sign_mix",
        "finite_extrema",
        "nan",
        "infinity",
        "ties",
        "signed_zero",
    )
    interaction_strength: int = 2
    seed: int = 0
    maximum_candidates_per_overload: int = 384
    # Set only by for_target. A profile without them has the document, and so the digest, it had before they existed.
    pair_only_with_dtype: bool = False
    target: str = ""
    overloads: tuple[str, ...] = ()
    target_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    contraction_shapes: tuple[tuple[str, tuple[int, int, int]], ...] = ()
    missing_bounds: tuple[str, ...] = ()
    # Contractions (m, k, n) that overflow an on-chip store.
    store_shapes: tuple[tuple[str, tuple[int, int, int]], ...] = ()
    # A contraction (m, k, n) too deep for one multiply-accumulate result, and the operand value that overflows it.
    mac_overflow: tuple[int, ...] = ()
    # Calls of captured workloads, each its overload, partition name and arguments as JSON, and their scalar values.
    workload_calls: tuple[tuple[str, str, str], ...] = ()
    workload_scalars: tuple[tuple[str, str, tuple[float, ...]], ...] = ()
    # Workload calls that no case can hold: the reason, how many calls, and their overloads.
    dropped_calls: tuple[tuple[str, int, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not self.target and self.ranks != (0, 1, 2, 3, 4):
            raise ValueError("the v1 bounded profile has fixed ranks 0 through 4")
        if not self.target and self.extents != (0, 1, 2, 3, 5):
            raise ValueError("the v1 bounded profile has fixed extents 0, 1, 2, 3, and 5")
        if not self.target and self.max_tensor_elements != 256:
            raise ValueError("the v1 bounded profile has a fixed 256-element ceiling")
        if self.interaction_strength != 2:
            raise ValueError("the v1 bounded profile has fixed pairwise interaction strength")
        if self.seed != 0:
            raise ValueError("the v1 bounded profile has a fixed deterministic seed of zero")
        named = {name for name, _extents in (*self.target_shapes, *self.contraction_shapes)}
        unknown_shapes = set(self.shape_partitions) - ({"broadcast_pair"} | set(_SHAPE_VALUES) | named)
        if unknown_shapes:
            raise ValueError(f"unknown shape partitions: {sorted(unknown_shapes)}")
        if self.maximum_candidates_per_overload < 1:
            raise ValueError("maximum_candidates_per_overload must be positive")

    def to_dict(self) -> dict[str, Any]:
        document = asdict(self)
        return {name: value for name, value in document.items() if name not in _TARGET_FIELDS or value}

    @classmethod
    def for_target(
        cls,
        software_spec: Mapping[str, Any],
        bounds: FormBounds,
        overloads: Sequence[str],
        workload_calls: tuple[tuple[str, str, str], ...] = (),
        workload_scalars: tuple[tuple[str, str, tuple[float, ...]], ...] = (),
        dropped_calls: tuple[tuple[str, int, tuple[str, ...]], ...] = (),
    ) -> BoundedCoverageProfile:
        """The compiler-test profile of one target: its declared dtypes, shapes that cross its hardware bounds, and
        the calls and scalars its workloads make.

        The canonical case is the one ordinary shape. Every other shape crosses a bound or comes from a workload, except
        an empty input to an operation that still gives a result, such as a sum.

        Tensor values and memory layout never reach a captured program, so every case gets varied values instead. Each
        derived shape is checked in each dtype, and so is each scalar that rounds. An axis, a flag or an exact scalar is
        checked once, on a case that exists for a shape.
        """
        semantics = software_spec["numerical_semantics"]
        # The accumulator dtype comes first because eager converts it to the operand dtype and not the reverse.
        dtypes = tuple(dict.fromkeys(_TORCH_DTYPES[semantics[name]] for name in ("accumulator_dtype", "operand_dtype")))
        shapes, contractions = _shapes_past_bounds(bounds)
        mac_overflow = _shape_past_mac_width(software_spec, bounds)
        missing = [name for name, bound in bounds.bounds().items() if not bound.derived]
        # One operand of the accumulator's own type can already fill it, so a sum of them has no provable bound.
        if dtypes[0].startswith("int"):
            missing.append(f"{dtypes[0]}_operand_default_result")
        extents = [value for _name, value in (*shapes, *contractions)] or [()]
        return cls(
            name="core-aten-target-programs-v1",
            ranks=tuple(sorted({len(value) for value in extents})),
            extents=tuple(sorted({extent for value in extents for extent in value})),
            max_tensor_elements=max(math.prod(value) for value in extents),
            dtypes=dtypes,
            shape_partitions=("broadcast_pair", "empty", *(name for name, _value in (*shapes, *contractions))),
            layout_partitions=("contiguous",),
            value_partitions=("varied",),
            pair_only_with_dtype=True,
            target=bounds.target,
            overloads=tuple(sorted(overloads)),
            target_shapes=shapes,
            contraction_shapes=contractions,
            missing_bounds=(*missing, *(() if mac_overflow else ("mac_result_bits",))),
            store_shapes=tuple(_shapes_past_stores(bounds).items()),
            mac_overflow=mac_overflow,
            workload_calls=workload_calls,
            workload_scalars=workload_scalars,
            dropped_calls=dropped_calls,
        )

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> BoundedCoverageProfile:
        values = dict(document)
        for name in (
            "ranks",
            "extents",
            "dtypes",
            "shape_partitions",
            "layout_partitions",
            "value_partitions",
        ):
            if name in values:
                values[name] = tuple(values[name])
        for name in ("overloads", "missing_bounds", "mac_overflow"):
            values[name] = tuple(values.get(name, ()))
        for name in ("target_shapes", "contraction_shapes", "store_shapes"):
            values[name] = tuple((label, tuple(extents)) for label, extents in values.get(name, ()))
        values["workload_calls"] = tuple(map(tuple, values.get("workload_calls", ())))
        values["workload_scalars"] = tuple(
            (overload, argument, tuple(scalars)) for overload, argument, scalars in values.get("workload_scalars", ())
        )
        values["dropped_calls"] = tuple(
            (reason, count, tuple(overloads)) for reason, count, overloads in values.get("dropped_calls", ())
        )
        return cls(**values)

    def shapes(self) -> dict[str, Any]:
        """What each shape partition stands for: extents, an (m, k, n) mapping, or None for a broadcast pair."""
        contractions = {name: dict(zip("mkn", extents, strict=True)) for name, extents in self.contraction_shapes}
        known = _SHAPE_VALUES | dict(self.target_shapes) | contractions
        return {name: known.get(name) for name in self.shape_partitions}

    def fixed_shapes(self, overload: str) -> dict[str, dict[str, Any]]:
        """Partitions that no control varies: the complete workload calls, and the contractions past a hardware limit.

        Every contraction splits an operand that overflows its store. The accumulator and the multiply-accumulate width
        belong to the hardware and not to an operator, so only the plainest contraction crosses those.
        """
        fixed = {name: json.loads(call) for owner, name, call in self.workload_calls if owner == overload}
        order = list(_CONTRACTION_AXES)
        contractions = [name for name in self.overloads if _packet(name) in order]
        if overload in contractions:
            plainest = overload == min(contractions, key=lambda name: order.index(_packet(name)))
            limits = [*self.store_shapes, *([(_PAST_MAC_WIDTH, self.mac_overflow[:3])] if self.mac_overflow else [])]
            fixed |= {
                name: dict(zip("mkn", extents, strict=True))
                for name, extents in limits
                if plainest or name == _PAST_OPERAND_STORE
            }
        return fixed

    @property
    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        return hashlib.sha256(payload.encode()).hexdigest()


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_word(character: str) -> bool:
    return character.isalnum() or character == "_"


def _mask_hex_addresses(text: str) -> str:
    """Replace each ``0x`` followed by at least ten hex digits with a stable token."""

    pieces: list[str] = []
    position = 0
    while True:
        found = text.find("0x", position)
        if found < 0:
            pieces.append(text[position:])
            return "".join(pieces)
        end = found + 2
        while end < len(text) and text[end] in _HEX_DIGITS:
            end += 1
        if end - (found + 2) >= 10:
            pieces.append(text[position:found])
            pieces.append("0x<runtime-address>")
            position = end
        else:
            pieces.append(text[position : found + 1])
            position = found + 1


def _mask_large_integers(text: str) -> str:
    """Replace each standalone run of at least ten decimal digits (with optional sign) by a token.

    Standalone means the run is neither preceded by a word character or ``.`` nor followed by one.
    A leading ``-`` belongs to the number only when the character before it is not itself a word
    character or ``.``.
    """

    pieces: list[str] = []
    position = 0
    index = 0
    while index < len(text):
        if not text[index].isdecimal():
            index += 1
            continue
        end = index
        while end < len(text) and text[end].isdecimal():
            end += 1
        run_start = index
        index = end
        if end - run_start < 10 or (end < len(text) and (_is_word(text[end]) or text[end] == ".")):
            continue
        start = run_start
        if run_start > 0 and text[run_start - 1] == "-":
            before = text[run_start - 2] if run_start > 1 else ""
            if not before or not (_is_word(before) or before == "."):
                start = run_start - 1
        elif run_start > 0 and (_is_word(text[run_start - 1]) or text[run_start - 1] == "."):
            continue
        if start < position:
            start = run_start
        pieces.append(text[position:start])
        pieces.append("<runtime-large-value>")
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


def mask_runtime_values(message: str) -> str:
    """Remove process-local pointer-sized values so identical builds hash identically."""

    return _mask_large_integers(_mask_hex_addresses(message))


def bounded_suite_digest(document: Mapping[str, Any]) -> str:
    """Digest every bounded-suite byte of meaning except the digest field itself."""

    payload = {key: value for key, value in document.items() if key != "suite_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(encoded.encode()).hexdigest()


_SHAPE_VALUES: dict[str, tuple[int, ...]] = {
    "scalar": (),
    "empty": (0,),
    "singleton": (1,),
    "prime_vector": (5,),
    "rectangular": (2, 3),
    "rank3_singleton": (2, 1, 5),
    "rank4": (1, 2, 3, 5),
}

# Why an expected result cannot show an operand, or that its elements are in the right places.
_NEVER_READ = "no value of it changes the result"
_ACTS_AS_ZERO = "zeros in its place give the same result"
_EQUAL_ALWAYS = "the operation gives equal elements"
_EQUAL_BY_CHANCE = "these operand values give equal elements"

# A 32-bit integer takes at most twelve bytes of JSON, so a stored case stays below one megabyte.
MAX_STORED_ELEMENTS = 1_000_000 // 12

# Grown calls to try for one operator, before it is recorded as an operator that cannot take the shape.
_MAX_GROWTH_ATTEMPTS = 4096

_TARGET_FIELDS = {
    "pair_only_with_dtype",
    "target",
    "overloads",
    "target_shapes",
    "contraction_shapes",
    "missing_bounds",
    "store_shapes",
    "mac_overflow",
    "workload_calls",
    "workload_scalars",
    "dropped_calls",
}

# The contraction past the multiply-accumulate width, and the values of all its operands: the range minimum.
_PAST_MAC_WIDTH = "past_mac_width"
_PAST_OPERAND_STORE = "past_operand_store"
_RANGE_MINIMUM = "range_minimum"

# The control of a call that leaves its result type out, and the partition name of the absent type.
_RESULT_TYPE = "control:dtype"
_LEFT_OUT = "none"

# Factors that make another program out of a case: a result type of its own, a narrower first operand, and groups. Such
# a case shows only that, and never replaces a case without them.
_FIRST_OPERAND = "first_operand"
_GROUPS = "control:groups"
_PROGRAM_VARIANTS = (_RESULT_TYPE, _FIRST_OPERAND, _GROUPS)

# Software-spec element formats and their torch dtypes: those a recipe can quantize to, other spellings, and the
# floating formats a recipe refuses. A format without a torch dtype has no eager reference.
_TORCH_DTYPES = _TORCH_DTYPE | {
    "i32": "int32",
    "fp16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "fp32": "float32",
}

# The axis of the contraction (m, k) x (k, n) that each tensor dimension carries. None keeps the canonical extent.
_CONTRACTION_AXES: dict[str, dict[str, tuple[str | None, ...]]] = {
    "mm": {"self": ("m", "k"), "mat2": ("k", "n")},
    "bmm": {"self": (None, "m", "k"), "mat2": (None, "k", "n")},
    "addmm": {"self": ("m", "n"), "mat1": ("m", "k"), "mat2": ("k", "n")},
    "convolution": {"input": (None, "k", None, None), "weight": ("n", "k", None, None), "bias": ("n",)},
}


def _shapes_past_stores(bounds: FormBounds) -> dict[str, tuple[int, int, int]]:
    """The smallest contractions that overflow each on-chip store; none for a store whose size the facts omit."""
    shapes = {}
    rows, width = bounds.accumulator_rows, bounds.accumulator_row_elements
    if rows is not None and rows.derived and width:
        elements = rows.value * width + 1
        m = math.isqrt(elements)
        shapes["past_accumulator"] = (m, 1, -(-elements // m))
    if bounds.operand_rows is not None and bounds.operand_rows.derived:
        # A row of (k, n) starts a new store row, so one column of k values needs k rows and little test data.
        shapes[_PAST_OPERAND_STORE] = (1, bounds.operand_rows.value + 1, 1)
    return shapes


def _shape_past_mac_width(software_spec: Mapping[str, Any], bounds: FormBounds) -> tuple[int, ...]:
    """``(m, k, n, operand)`` of the shallowest contraction whose sum can overflow one multiply-accumulate result.

    Only operands that are all at the range minimum reach the declared limit, so this case has one input value.
    """
    if "mac_result_bits" not in software_spec["numerical_semantics"].get("internal_arithmetic", {}):
        return ()
    limit = integer_split_k_limit(dict(software_spec), tile_dim=1, full_k=1)
    edge = bounds.tile_edge or 1
    return edge, limit["max_true_k"] + 1, edge, limit["operand_range"][0]


# The (m, k, n) of every matrix product in the case registry.
CANONICAL_CONTRACTION = (3, 4, 2)


def _contraction_regime_shapes(bounds: FormBounds) -> dict[str, tuple[int, int, int]]:
    """The fewest contractions that show every form regime the bounds place and the canonical one does not show.

    Among those, the cheapest.
    """
    placed = [
        (regime, shape)
        for regime in regimes_for_family("contraction", bounds)
        if (shape := smallest_shape_for(regime.axis, regime.regime, bounds))
    ]
    canonical = contraction_regimes(*CANONICAL_CONTRACTION, bounds)
    wanted = {(regime.axis, regime.regime) for regime, _shape in placed} - canonical.items()
    # One more array edge lets a ragged extent also be the long one.
    single = [{shape[axis] for _regime, shape in placed} for axis in "mkn"]
    extents = [sorted(sizes | {size + bounds.tile_edge for size in sizes}) for sizes in single]
    shown = {}
    for shape in sorted(itertools.product(*extents), key=lambda shape: (math.prod(shape), shape)):
        regimes = frozenset(contraction_regimes(*shape, bounds).items()) & wanted
        shown.setdefault(regimes, shape)
    for count in range(1, len(wanted) + 1):
        for chosen in itertools.combinations(shown, count):
            if frozenset().union(*chosen) == wanted:
                return {"_".join(regime for _axis, regime in sorted(regimes)): shown[regimes] for regimes in chosen}
    return {}


def contraction_regimes(m: int, k: int, n: int, bounds: FormBounds) -> dict[str, str]:
    """The form regimes of ``(m, k) x (k, n)``."""
    inputs = [
        {"name": "left", "role": "input", "shape": [m, k]},
        {"name": "right", "role": "weight", "shape": [k, n]},
    ]
    return classify_capsule({"operation": {"op": "matmul"}, "inputs": inputs}, bounds, family="contraction")


def _shapes_past_bounds(bounds: FormBounds):
    """One shape past both the array and a single transfer, and the contractions that show each regime."""
    contractions = {shape: name for name, shape in _contraction_regime_shapes(bounds).items()}
    ragged = smallest_shape_for("occupancy", "sub_tile", bounds)
    rows = ragged["m"] if ragged else None
    transfer = bounds.dma_max_bytes.value + 1 if bounds.dma_max_bytes and bounds.dma_max_bytes.derived else None
    # A larger row crosses both bounds at once, and one more case for each would repeat the smaller crossing.
    extents = (rows or 2, max(filter(None, (rows, transfer)), default=0))
    shapes = (("past_bounds", extents),) if rows or transfer else ()
    return shapes, tuple((name, extents) for extents, name in contractions.items())


_INDEX_ARGUMENTS = {
    "index",
    "indices",
    "offsets",
    "padding_idx",
    "dim",
    "dims",
    "size",
    "stride",
    "output_size",
    "normalized_shape",
    "split_sizes",
    "kernel_size",
    "padding",
    "dilation",
    "output_padding",
    "bias_sizes",
    "output_mask",
}

_POINTWISE_PACKETS = {
    "abs",
    "acos",
    "acosh",
    "add",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "ceil",
    "clamp",
    "cos",
    "cosh",
    "div",
    "elu",
    "eq",
    "erf",
    "exp",
    "expm1",
    "floor",
    "fmod",
    "ge",
    "gelu",
    "gt",
    "hardtanh",
    "isinf",
    "isnan",
    "le",
    "leaky_relu",
    "log",
    "log10",
    "log1p",
    "log2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "lt",
    "maximum",
    "minimum",
    "mul",
    "ne",
    "neg",
    "pow",
    "reciprocal",
    "relu",
    "remainder",
    "round",
    "rsqrt",
    "sigmoid",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "sub",
    "tan",
    "tanh",
    "trunc",
    "where",
}

_REDUCTION_PACKETS = {
    "_log_softmax",
    "_softmax",
    "amax",
    "amin",
    "any",
    "argmax",
    "argmin",
    "cumsum",
    "max",
    "mean",
    "min",
    "nonzero",
    "prod",
    "sort",
    "sum",
    "topk",
    "var",
}

_CREATION_PACKETS = {"empty", "empty_strided", "full", "rand", "randn"}


def _packet(overload: str) -> str:
    return overload.split(".", 2)[1]


def _json_name(value: Any) -> str:
    import torch

    if isinstance(value, torch.Tensor):
        return "tensor"
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if value is None:
        return "none"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return format(value, ".12g")
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_json_name(item) for item in value) + "]"
    return str(value)


def _argument_values(overload: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    schema = resolve_overload(overload)._schema
    values: dict[str, Any] = {}
    for index, argument in enumerate(schema.arguments):
        if index < len(args):
            values[argument.name] = args[index]
        elif argument.name in kwargs:
            values[argument.name] = kwargs[argument.name]
        elif argument.has_default_value():
            values[argument.name] = argument.default_value
    return values


def _replace_argument(
    overload: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    name: str,
    value: Any,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    arguments = list(args)
    keywords = dict(kwargs)
    schema_names = [argument.name for argument in resolve_overload(overload)._schema.arguments]
    if name not in schema_names:
        raise ValueError(f"{overload} has no argument {name!r}")
    index = schema_names.index(name)
    if index < len(arguments):
        arguments[index] = value
    else:
        keywords[name] = value
    return tuple(arguments), keywords


def _map_tensors(value: Any, transform, *, argument_name: str) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return transform(value, argument_name)
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, transform, argument_name=argument_name) for item in value)
    if isinstance(value, list):
        return [_map_tensors(item, transform, argument_name=argument_name) for item in value]
    if isinstance(value, dict):
        return {key: _map_tensors(item, transform, argument_name=argument_name) for key, item in value.items()}
    return value


def _map_arguments(overload: str, args: tuple[Any, ...], kwargs: Mapping[str, Any], transform):
    schema = resolve_overload(overload)._schema
    positional = tuple(
        _map_tensors(value, transform, argument_name=schema.arguments[index].name) for index, value in enumerate(args)
    )
    keywords = {name: _map_tensors(value, transform, argument_name=name) for name, value in kwargs.items()}
    return positional, keywords


def _payload(argument_name: str) -> bool:
    return argument_name not in _INDEX_ARGUMENTS and not argument_name.startswith("running_")


def _with_requires_grad(tensor, requires_grad: bool):
    if requires_grad and (tensor.is_floating_point() or tensor.is_complex()):
        tensor.requires_grad_(True)
    return tensor


def _transform_dtype(overload: str, args, kwargs, dtype_name: str):
    import torch

    dtype = getattr(torch, dtype_name)
    changed = False

    def convert(tensor, argument_name):
        nonlocal changed
        if not _payload(argument_name):
            return tensor
        if not (tensor.is_floating_point() or tensor.is_complex() or tensor.dtype in (torch.int32, torch.int64)):
            return tensor
        changed = True
        requires_grad = bool(tensor.requires_grad)
        return _with_requires_grad(tensor.detach().to(dtype), requires_grad)

    args, kwargs = _map_arguments(overload, args, kwargs, convert)
    if _takes_result_type(overload):
        args, kwargs = _replace_argument(overload, args, kwargs, "dtype", dtype)
        changed = True
    if not changed:
        raise ValueError("no dtype-bearing payload exists")
    return args, kwargs


def _takes_result_type(overload: str) -> bool:
    return any(argument.name == "dtype" for argument in resolve_overload(overload)._schema.arguments)


def _results(overload: str, args, kwargs) -> list[Any]:
    """The tensors eager gives for a call on copies of its operands."""
    import torch

    args, kwargs = _map_arguments(overload, args, kwargs, lambda tensor, _name: tensor.clone())
    with torch.no_grad():
        result = resolve_overload(overload)(*args, **kwargs)
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _same_results(left: Sequence[Any], right: Sequence[Any]) -> bool:
    import torch

    return len(left) == len(right) and all(
        one.dtype == other.dtype and torch.equal(one, other) for one, other in zip(left, right, strict=True)
    )


def what_a_result_hides(overload: str, args, kwargs) -> dict[str, str]:
    """What an expected result cannot show about a call, and why. A wrong lowering of that part would pass.

    ``result`` stands for a result whose elements are all equal. Any other key is an operand that zeros could replace.
    """
    current = _results(overload, args, kwargs)

    def changes(operand, pattern: str) -> bool:
        other = _pattern_values(operand, pattern, 2)
        changed = _map_arguments(overload, args, kwargs, lambda tensor, _name: other if tensor is operand else tensor)
        return not _same_results(_results(overload, *changed), current)

    names: list[str] = []
    _map_arguments(overload, args, kwargs, lambda tensor, name: names.append(name) if _payload(name) else tensor)
    hidden = {}
    for name, operand in zip(names, _payload_tensors(overload, args, kwargs), strict=True):
        if operand.numel() and not changes(operand, "zero"):
            others = any(changes(operand, pattern) for pattern in ("varied", "finite_extrema", "ties"))
            hidden[name] = _ACTS_AS_ZERO if others else _NEVER_READ
    elements = [tensor.unique().numel() for tensor in current if tensor.numel() > 1]
    if elements and max(elements) == 1:
        read = any(tensor.numel() for tensor in _payload_tensors(overload, args, kwargs))
        read = read and _NEVER_READ not in hidden.values()
        hidden["result"] = _EQUAL_BY_CHANCE if read else _EQUAL_ALWAYS
    return hidden


def require_shown(hidden: Mapping[str, str]) -> None:
    """Refuse a call whose values hide something that other values would show."""
    if by_chance := {name: why for name, why in hidden.items() if why in (_ACTS_AS_ZERO, _EQUAL_BY_CHANCE)}:
        raise ValueError(f"other values would show more: {by_chance}")


def leave_result_type_out(overload: str, args, kwargs, profile: BoundedCoverageProfile):
    """The call with PyTorch's default result type. Refused unless that type is new and the target can hold the values.

    The default of an integer sum is wider than any accumulator. The result is still exact on the target if no operand
    values can overflow the accumulator, because only the finished values are widened. An operation that takes a result
    type converts its operand to it first. So the call runs once in float64, which does not wrap, with every operand
    value at the range end of the largest magnitude: no sum or product of other values is larger.
    """
    import torch

    def largest(tensor, argument_name):
        if not _payload(argument_name):
            return tensor
        if tensor.dtype == torch.bool:
            return torch.ones_like(tensor)
        info = torch.iinfo(tensor.dtype)
        return torch.full_like(tensor, max(info.min, info.max, key=abs))

    default = _replace_argument(overload, args, kwargs, "dtype", None)
    for name in sorted({_json_name(result.dtype) for result in _results(overload, *default)}):
        if name in profile.dtypes:
            raise ValueError(f"the default result type {name} is a declared type, which other cases show")
        if not name.startswith("int"):
            raise ValueError(f"the target declares no {name}, the default result type")
    integers = [getattr(torch, name) for name in profile.dtypes if name.startswith("int")]
    if not integers:
        raise ValueError("the target declares no integer type, and the default result type is an integer")
    capacity = max(torch.iinfo(dtype).max for dtype in integers)
    extreme_args, extreme_kwargs = _map_arguments(overload, args, kwargs, largest)
    extreme = _results(overload, *_replace_argument(overload, extreme_args, extreme_kwargs, "dtype", torch.float64))
    bound = max((float(result.abs().max()) for result in extreme if result.numel()), default=0.0)
    if not bound <= capacity:
        # In powers of two, because the ledger masks long decimal numbers.
        reach, holds = (f"2^{math.log2(value):.2f}" for value in (bound, capacity))
        raise ValueError(f"the result can reach {reach}, and the accumulator holds less than {holds}")
    return default


def _fill_for_shape(tensor, shape: tuple[int, ...]):
    import torch

    count = math.prod(shape)
    if tensor.dtype == torch.bool:
        values = torch.arange(count, dtype=torch.int64).remainder(2).bool()
    elif tensor.is_complex():
        real = torch.linspace(-0.75, 1.25, count, dtype=torch.float32) if count else torch.empty(0)
        values = torch.complex(real, real.flip(0) if count else real).to(tensor.dtype)
    elif tensor.is_floating_point():
        values = (
            torch.linspace(-0.75, 1.25, count, dtype=torch.float32).to(tensor.dtype)
            if count
            else torch.empty(0, dtype=tensor.dtype)
        )
    else:
        values = torch.arange(count, dtype=tensor.dtype)
    return _with_requires_grad(values.reshape(shape), bool(tensor.requires_grad))


def _resize_contraction(overload: str, args, kwargs, shape: Mapping[str, int]):
    axes = _CONTRACTION_AXES.get(_packet(overload))
    if axes is None:
        raise ValueError("a contraction shape needs a contraction overload")

    def resize(tensor, argument_name):
        if argument_name not in axes:
            return tensor
        extents = (shape[axis] if axis else old for axis, old in zip(axes[argument_name], tensor.shape, strict=True))
        return _fill_for_shape(tensor, tuple(extents))

    return _map_arguments(overload, args, kwargs, resize)


def _grows(overload: str, partition: str) -> bool:
    """Whether a hardware-bound shape reaches this overload by growing its canonical call.

    The shape grammar covers operators whose payloads all take one shape. Any other operator ties its extents to each
    other or to its integer arguments.
    """
    known = _POINTWISE_PACKETS | _REDUCTION_PACKETS | _CREATION_PACKETS | set(_CONTRACTION_AXES)
    return partition not in {"broadcast_pair", *_SHAPE_VALUES} and _packet(overload) not in known


def _map_integers(overload: str, args, kwargs, change):
    """Pass each payload extent, and each integer argument that does not name an axis, through ``change`` in order."""
    import torch

    def visit(value, argument):
        if isinstance(value, torch.Tensor):
            return _fill_for_shape(value, tuple(map(change, value.shape))) if _payload(argument.name) else value
        if isinstance(value, (list, tuple)):
            return type(value)(visit(item, argument) for item in value)
        counts = type(value) is int and str(argument.type) != "number" and not argument.name.startswith("dim")
        return change(value) if counts else value

    schema = resolve_overload(overload)._schema.arguments
    named = {argument.name: argument for argument in schema}
    positional = tuple(visit(value, argument) for value, argument in zip(args, schema, strict=False))
    return positional, {name: visit(value, named[name]) for name, value in kwargs.items()}


def _grow_call(overload: str, args, kwargs, shape: tuple[int, ...]):
    """The canonical call with ``shape`` on the last extents of its first tensor, except extents of one.

    Every other integer keeps its value or grows in proportion to one of those extents. Of the calls eager accepts, the
    first choice is a result as long as the grown tensor, then the fewest changed integers, then the largest result.
    """
    import torch

    integers: list[int] = []
    _map_integers(overload, args, kwargs, lambda value: integers.append(value) or value)
    first = _first_payload_tensor(overload, _argument_values(overload, args, kwargs))
    grown = [axis for axis, extent in enumerate(first.shape) if extent > 1][-len(shape) :] if first is not None else []
    if not grown:
        raise ValueError("no extent of the first payload tensor can grow")
    growth = {axis: (integers[axis], new) for axis, new in zip(grown, shape[-len(grown) :], strict=True)}
    options = [[growth[axis][1]] if axis in growth else [integers[axis]] for axis in range(first.ndim)]
    for value in integers[first.ndim :]:
        scaled = {size for old, new in growth.values() for size in (value * new // old, -(-value * new // old))}
        options.append([value, *sorted(scaled - {value, 0})])

    def grow(choice):
        sizes = iter(choice)
        return _map_integers(overload, args, kwargs, lambda _value: next(sizes))

    def result_size(choice) -> tuple[int, int] | None:
        call_args, call_kwargs = grow(choice)
        try:
            with torch.no_grad():
                result = resolve_overload(overload)(*call_args, **call_kwargs)
        except (RuntimeError, IndexError, ValueError):
            return None
        shapes = [tuple(item.shape) for item in (result if isinstance(result, (list, tuple)) else [result])]
        return max((extent for shape in shapes for extent in shape), default=1), sum(map(math.prod, shapes))

    longest = max(new for _old, new in growth.values())
    free = [index for index, choices in enumerate(options) if len(choices) > 1]
    best, tried = None, 0
    for changes in range(len(free) + 1):
        for changed in itertools.combinations(free, changes):
            for values in itertools.product(*(options[index][1:] for index in changed)):
                if (tried := tried + 1) > _MAX_GROWTH_ATTEMPTS:
                    break
                choice = [choices[0] for choices in options]
                for index, value in zip(changed, values, strict=True):
                    choice[index] = value
                if size := result_size(choice):
                    rank = min(size[0], longest), -changes, size[1]
                    best = max(best or (rank, choice), (rank, choice), key=lambda item: item[0])
        if best and best[0][0] == longest:
            break
    if best is None:
        raise ValueError(f"eager accepts none of the {min(tried, _MAX_GROWTH_ATTEMPTS)} calls grown to {shape}")
    return grow(best[1])


def _captured_arguments(overload: str, call: Mapping[str, Any]):
    """The arguments of one workload call, with empty payloads for the value partition to fill."""
    import torch

    def build(value):
        if isinstance(value, list):
            return [build(item) for item in value]
        if isinstance(value, Mapping):
            return torch.zeros(value["shape"], dtype=getattr(torch, value["dtype"]))
        return value

    schema = resolve_overload(overload)._schema.arguments
    given = [index for index, argument in enumerate(schema) if argument.name in call]
    positional = [argument for argument in schema[: max(given) + 1] if not argument.kwarg_only]
    args = tuple(build(call[item.name]) if item.name in call else item.default_value for item in positional)
    return args, {item.name: build(call[item.name]) for item in schema if item.kwarg_only and item.name in call}


def _transform_shape(overload: str, args, kwargs, partition: str, shape):
    """``shape`` is one set of extents, an (m, k, n) mapping for a contraction, or None for a broadcast pair."""
    import torch

    if isinstance(shape, Mapping):
        return _resize_contraction(overload, args, kwargs, shape)
    if _grows(overload, partition):
        return _grow_call(overload, args, kwargs, shape)
    packet = _packet(overload)
    changed = False
    if partition == "broadcast_pair":
        if packet not in _POINTWISE_PACKETS:
            raise ValueError("broadcast_pair is only defined for pointwise overloads")
        shapes = ((2, 1, 5), (1, 3, 1))
        payload_index = 0

        def broadcast(tensor, argument_name):
            nonlocal changed, payload_index
            if not _payload(argument_name):
                return tensor
            result = _fill_for_shape(tensor, shapes[payload_index % len(shapes)])
            payload_index += 1
            changed = payload_index >= 2
            return result

        args, kwargs = _map_arguments(overload, args, kwargs, broadcast)
        if not changed:
            raise ValueError("broadcast_pair requires at least two payload tensors")
        return args, kwargs
    assert shape is not None
    if packet in _CREATION_PACKETS:
        values = _argument_values(overload, args, kwargs)
        if "size" not in values:
            raise ValueError("creation overload has no size argument")
        args, kwargs = _replace_argument(overload, args, kwargs, "size", list(shape))
        if packet == "empty_strided":
            contiguous = list(torch.empty(shape).stride())
            args, kwargs = _replace_argument(overload, args, kwargs, "stride", contiguous)
        return args, kwargs
    if packet not in _POINTWISE_PACKETS | _REDUCTION_PACKETS:
        raise ValueError("shape grammar does not classify this overload")

    def reshape(tensor, argument_name):
        nonlocal changed
        if not _payload(argument_name):
            return tensor
        changed = True
        return _fill_for_shape(tensor, shape)

    args, kwargs = _map_arguments(overload, args, kwargs, reshape)
    if not changed:
        raise ValueError("no reshapable payload tensor exists")
    return args, kwargs


def _varied_integers(low: int, high: int, count: int, operand: int) -> list[int]:
    """Nonzero integers, distinct while the range allows it: both extremes, then small and full-width values."""
    span = high - low + 1
    small = min(high, 125)
    values = [low, high, -3 - operand, 5 + operand] if low < 0 else [high, 5 + operand]
    values = values[operand % 2 :] + values[: operand % 2]
    if count == 1:
        return [-(77 + 24 * operand) if low < 0 else 77 + 24 * operand]
    seen = set(values)
    for step in range(1, 4 * count + 512):
        wide = low + (step * 0x9E3779B1 + 41 * operand) % (1 << 32) * span // (1 << 32)
        value = wide if step % 2 else max(low, (step * 37 + operand) % (2 * small + 1) - small)
        if value and value not in seen:
            values.append(value)
            seen.add(value)
    return [values[index % len(values)] for index in range(count)]


def _pattern_values(tensor, pattern: str | int, operand: int = 0):
    """The values of one payload. An integer pattern is the value of every element."""
    import torch

    if isinstance(pattern, int):
        return torch.full_like(tensor, pattern)
    count = tensor.numel()
    device = tensor.device
    dtype = tensor.dtype
    if pattern == "zero":
        values = torch.zeros(count, dtype=dtype, device=device)
    elif pattern == "ties" and not (dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex()):
        # Casting one half to an integer gives zero, so an integer tie is a repeated nonzero value.
        base = torch.tensor([3, 3, -5, -5] if torch.iinfo(dtype).min < 0 else [3, 3, 5, 5], dtype=dtype, device=device)
        values = base.repeat((count + 3) // 4)[:count]
    elif pattern == "ties":
        values = torch.full((count,), 0 if dtype == torch.bool else 0.5, dtype=dtype, device=device)
    elif pattern == "varied":
        if dtype == torch.bool:
            values = (torch.arange(count, device=device) + operand).remainder(2).bool()
        elif tensor.is_floating_point() or tensor.is_complex():
            values = (torch.arange(count, device=device) * 0.375 - 2.75 + operand).to(dtype)
        else:
            info = torch.iinfo(dtype)
            values = torch.tensor(_varied_integers(info.min, info.max, count, operand), dtype=dtype, device=device)
    elif pattern == "sign_mix":
        if dtype == torch.bool:
            values = torch.arange(count, device=device).remainder(2).bool()
        elif tensor.is_complex():
            base = torch.tensor([-2.0, -0.0, 0.5, 3.0], device=device).repeat((count + 3) // 4)[:count]
            values = torch.complex(base, base.flip(0)).to(dtype)
        else:
            base = torch.tensor([-2, -1, 0, 3], device=device).repeat((count + 3) // 4)[:count]
            values = base.to(dtype)
    elif pattern == "finite_extrema":
        if dtype == torch.bool:
            base = torch.tensor([False, True], device=device)
        elif tensor.is_floating_point() or tensor.is_complex():
            component = torch.float32 if tensor.is_complex() else dtype
            limit = torch.finfo(component).max
            base = torch.tensor([-limit, -1.0, 0.0, 1.0, limit], dtype=component, device=device)
            if tensor.is_complex():
                base = torch.complex(base, torch.zeros_like(base)).to(dtype)
        else:
            info = torch.iinfo(dtype)
            base = torch.tensor([info.min, -1, 0, 1, info.max], dtype=dtype, device=device)
        values = base.repeat((count + len(base) - 1) // len(base))[:count]
    elif pattern in {"nan", "infinity", "signed_zero"}:
        if not (tensor.is_floating_point() or tensor.is_complex()):
            raise ValueError(f"{pattern} requires floating or complex payload")
        if pattern == "nan":
            base = [float("nan"), -1.0, 0.0, 1.0]
        elif pattern == "infinity":
            base = [float("-inf"), -1.0, 0.0, float("inf")]
        else:
            base = [-0.0, 0.0]
        component = torch.tensor(base, dtype=torch.float32, device=device)
        if tensor.is_complex():
            component = torch.complex(component, torch.zeros_like(component))
        values = component.to(dtype).repeat((count + len(base) - 1) // len(base))[:count]
    else:
        raise ValueError(f"unknown value partition {pattern!r}")
    return _with_requires_grad(values.reshape(tensor.shape), bool(tensor.requires_grad))


def _transform_values(overload: str, args, kwargs, pattern: str | int):
    operands = itertools.count()

    def replace(tensor, argument_name):
        if not _payload(argument_name):
            return tensor
        return _pattern_values(tensor, pattern, next(operands))

    args, kwargs = _map_arguments(overload, args, kwargs, replace)
    if not next(operands):
        raise ValueError("no value-bearing payload tensor exists")
    return args, kwargs


def _layout_tensor(tensor, partition: str):
    import torch

    if tensor.numel() == 0 or tensor.ndim == 0:
        raise ValueError(f"{partition} requires a non-empty, non-scalar tensor")
    original = tensor.detach()
    requires_grad = bool(tensor.requires_grad)
    if partition == "noncontiguous_padded":
        expanded_shape = (*tensor.shape[:-1], tensor.shape[-1] * 2)
        storage = torch.empty(expanded_shape, dtype=tensor.dtype, device=tensor.device)
        view = storage[..., ::2]
        view.copy_(original)
    elif partition == "sliced_offset":
        storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
        view = storage[1:].view(tensor.shape)
        view.copy_(original)
    elif partition == "zero_stride":
        axis = next((index for index, extent in enumerate(tensor.shape) if extent > 1), None)
        if axis is None:
            raise ValueError("zero_stride requires an extent greater than one")
        source = original.select(axis, 0).unsqueeze(axis).clone()
        view = source.expand(tensor.shape)
    elif partition == "channels_last":
        if tensor.ndim != 4:
            raise ValueError("channels_last requires rank four")
        view = original.contiguous(memory_format=torch.channels_last)
    else:
        raise ValueError(f"unknown layout partition {partition!r}")
    if partition == "noncontiguous_padded" and view.is_contiguous():
        raise ValueError(f"{partition} did not produce a non-contiguous tensor")
    return _with_requires_grad(view, requires_grad)


def _transform_layout(overload: str, args, kwargs, partition: str):
    changed = False

    def replace(tensor, argument_name):
        nonlocal changed
        # Running statistics and index/control tensors are not data-layout variants. In particular,
        # turning batch-normalization running statistics into overlapping zero-stride views gives a
        # mutating operator undefined write order and an oracle that cannot be replayed.
        if not _payload(argument_name):
            return tensor
        if tensor.numel() == 0 or tensor.ndim == 0:
            return tensor
        try:
            result = _layout_tensor(tensor, partition)
        except ValueError:
            return tensor
        changed = True
        return result

    args, kwargs = _map_arguments(overload, args, kwargs, replace)
    if not changed:
        raise ValueError(f"no tensor accepts layout partition {partition}")
    return args, kwargs


def _first_payload_tensor(overload: str, values: Mapping[str, Any]):
    import torch

    def find(value: Any):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (tuple, list)):
            return next((found for item in value if (found := find(item)) is not None), None)
        return None

    for name, value in values.items():
        if _payload(name) and (tensor := find(value)) is not None:
            return tensor
    return None


def _control_options(overload: str, args, kwargs) -> dict[str, dict[str, Any]]:
    """Return finite semantic control partitions that can be represented by the exact schema."""

    import torch

    schema = resolve_overload(overload)._schema
    values = _argument_values(overload, args, kwargs)
    primary = _first_payload_tensor(overload, values)
    rank = primary.ndim if primary is not None else 0
    options: dict[str, dict[str, Any]] = {}
    for argument in schema.arguments:
        name = argument.name
        if name not in values or name in {"dtype", "layout", "device", "pin_memory", "memory_format"}:
            continue
        current = values[name]
        proposed: list[Any] = []
        type_name = str(argument.type)
        if overload == "aten._native_batch_norm_legit.no_stats" and name == "training":
            # This schema is the training/no-running-statistics primitive.  The pinned PyTorch build
            # segfaults rather than raising when called with training=False, so that value is outside
            # the legal bounded domain and must never be probed in-process.
            proposed = [True]
        elif type(current) is bool:
            proposed = [False, True]
        elif name in {"dim", "dims"} and rank:
            if isinstance(current, int):
                proposed = [-rank, 0, rank - 1]
                if "Optional" in type_name:
                    proposed.append(None)
            elif isinstance(current, list) or current is None:
                proposed = [None, [], [0], [-1]] if "Optional" in type_name else [[], [0], [-1]]
                if rank > 1:
                    proposed.append([0, rank - 1])
        elif name == "rounding_mode":
            proposed = [None, "trunc", "floor"]
        elif name == "approximate":
            proposed = ["none", "tanh"]
        elif name == "reduce":
            proposed = ["sum", "prod", "mean", "amax", "amin"]
        elif name in {"alpha", "beta"}:
            proposed = [-1, 0, 1, 2]
        elif name == "p":
            proposed = [0.0, 1.0, 2.0, float("inf")] if "dist" in overload else [0.0, 0.25, 1.0]
        elif name == "eps":
            proposed = [0.0, 1e-5, 1e-3]
        elif name == "momentum":
            proposed = [0.0, 0.1, 1.0]
        elif name in {"negative_slope", "value", "fill_value"}:
            proposed = [-1.0, 0.0, 1.0]
        elif name in {"other", "exponent"} and not isinstance(current, torch.Tensor):
            # Three and one tenth are not powers of two, so their quotients and products must round.
            proposed = [-2.0, -0.5, 0.0, 0.1, 1.0, 2.0, 3.0]
        elif name == "normalization":
            proposed = [0, 1, 2]
        elif name in {"interpolation_mode", "padding_mode", "mode"}:
            proposed = [0, 1, 2]
        elif name == "correction":
            proposed = [None, 0, 1]
        elif name == "keepdim":
            proposed = [False, True]
        elif name in {"largest", "sorted", "include_self", "onesided", "align_corners"}:
            proposed = [False, True]
        elif name in {"weight", "bias", "per_sample_weights"} and "Optional[Tensor]" in type_name:
            if current is not None:
                proposed = [current, None]
        unique: dict[str, Any] = {}
        for value in proposed:
            unique[_json_name(value)] = value
        baseline_name = _json_name(current)
        if len(unique) > 1 or (unique and baseline_name not in unique):
            unique[baseline_name] = current
            options[f"control:{name}"] = dict(sorted(unique.items()))
    return options


def _baseline_axis_values(overload: str, arguments: Mapping[str, Any]) -> dict[str, str]:

    tensor = _first_payload_tensor(overload, arguments)
    if tensor is None:
        dtype = arguments.get("dtype")
        dtype_name = _json_name(dtype) if dtype is not None else "implicit"
        shape_name = "canonical"
    else:
        dtype_name = str(tensor.dtype).removeprefix("torch.")
        shape = tuple(tensor.shape)
        shape_name = next((name for name, value in _SHAPE_VALUES.items() if value == shape), "canonical")
    layout = "contiguous"
    return {"dtype": dtype_name, "shape": shape_name, "layout": layout, "values": "ordinary"}


def _in_profile_dtype(overload: str, case: Mapping[str, Any], profile: BoundedCoverageProfile) -> Mapping[str, Any]:
    """The canonical case, converted to the first profile dtype eager accepts when its own is not in the profile."""
    args, kwargs = decode_arguments(case["arguments"])
    current = _baseline_axis_values(overload, _argument_values(overload, args, kwargs))["dtype"]
    if current in (*profile.dtypes, "implicit"):
        return case
    for dtype in profile.dtypes:
        try:
            return case | case_document_from_arguments(
                overload,
                *_transform_dtype(overload, *decode_arguments(case["arguments"]), dtype),
                comparison=str(case["comparison"]),
                rng_seed=int(case["rng_seed"]),
            )
        except Exception:  # noqa: BLE001 -- eager decides which dtypes an operation takes
            continue
    return case


def _factor_domains(overload: str, case: Mapping[str, Any], profile: BoundedCoverageProfile):
    args, kwargs = decode_arguments(case["arguments"])
    values = _argument_values(overload, args, kwargs)
    baseline = _baseline_axis_values(overload, values)
    if "ordinary" not in profile.value_partitions and _payload_tensors(overload, args, kwargs):
        baseline["values"] = profile.value_partitions[0]
    domains: dict[str, dict[str, Any]] = {
        "dtype": {name: name for name in profile.dtypes},
        "shape": profile.shapes() | profile.fixed_shapes(overload),
        "layout": {name: name for name in profile.layout_partitions},
        "values": {name: name for name in profile.value_partitions},
    }
    for factor, value in baseline.items():
        domains[factor].setdefault(value, value)
    domains.update(_control_options(overload, args, kwargs))
    if profile.mac_overflow:
        domains["values"][_RANGE_MINIMUM] = profile.mac_overflow[3]
    for owner, argument, scalars in profile.workload_scalars:
        if owner == overload and argument in values:
            known = domains.get(f"control:{argument}", {}) | {_json_name(values[argument]): values[argument]}
            domains[f"control:{argument}"] = {_json_name(scalar): scalar for scalar in scalars} | known
    for factor, controls in list(domains.items()):
        baseline_value = baseline.get(factor)
        if factor.startswith("control:"):
            argument_name = factor.split(":", 1)[1]
            baseline_value = _json_name(values[argument_name])
            baseline[factor] = baseline_value
        domains[factor] = dict(sorted(controls.items()))
    return baseline, domains


def _is_call(shape: Any) -> bool:
    """Whether a shape partition is a complete workload call rather than extents or an (m, k, n) mapping."""
    return isinstance(shape, Mapping) and not set(shape) == set("mkn")


def operand_forms(overload: str, call: Any) -> set[str]:
    """What is special about the operands of a workload call, beyond its tiling. Such a call runs in every dtype.

    The suite's dtypes replace the number formats of a call but not a bool operand, so each conversion from bool is
    another program. The addend of a matrix product can be smaller than the product, which then repeats it.
    """
    forms = set()
    # A creation operation reads the shape of its tensor and not the values.
    reads = _packet(overload).removesuffix("_like") not in _CREATION_PACKETS
    if reads and "bool" in _call_dtypes(call):
        forms.add("truth values")
    axes = _CONTRACTION_AXES.get(_packet(overload), {})
    given = {name: call[name]["shape"] for name in axes if call.get(name)}
    extents = {
        axis: extent
        for name, shape in given.items()
        if len(shape) == len(axes[name])
        for axis, extent in zip(axes[name], shape, strict=True)
    }
    if any(None not in axes[name] and math.prod(shape) < math.prod(extents[axis] for axis in axes[name])
           for name, shape in given.items()):  # fmt: skip
        forms.add("repeated addend")
    return forms


def _call_dtypes(value: Any) -> set[str]:
    if isinstance(value, Mapping) and "shape" in value:
        return {value["dtype"]}
    items = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    return {dtype for item in items for dtype in _call_dtypes(item)}


def _tell_integers_apart(overload: str, args, kwargs):
    """Change integer arguments that a lowering could confuse without changing the result.

    The integers of one list get distinct values, so that no two can be swapped. Where eager allows too few values, each
    differs from the one before it and is used as rarely as possible. An integer equal to its schema default gets
    another value, so that it cannot be ignored. A value stays if eager refuses every other one, or if no other one
    changes the result. Axis numbers are left alone, because the suite already varies them.
    """

    def differs(name: str, value: Any) -> bool:
        """Whether eager accepts the call with ``value`` and gives another result."""
        try:
            return not _same_results(_results(overload, *_replace_argument(overload, args, kwargs, name, value)), now)
        except Exception:  # noqa: BLE001 -- eager decides which values are legal
            return False

    now = _results(overload, args, kwargs)
    for argument in resolve_overload(overload)._schema.arguments:
        name = argument.name
        value = _argument_values(overload, args, kwargs).get(name)
        if name.startswith("dim"):
            continue
        if type(value) is int and str(argument.type) == "int" and value == argument.default_value:
            other = next((near for near in (value + 1, value - 1) if differs(name, near)), value)
        elif isinstance(value, (list, tuple)) and len(set(value)) < len(value) and all(type(i) is int for i in value):
            other = list(value)
            for index, old in enumerate(value):
                near = [*range(max(old, 1), max(old, 1) + 2 * len(value)), *range(max(old, 1) - 1, -1, -1)]
                used = other[:index]
                near = [new for new in near if new == old or differs(name, [*used, new, *value[index + 1 :]])]
                other[index] = min(near, key=lambda new: (new in used[-1:], used.count(new), near.index(new)))
        else:
            continue
        if other != value and differs(name, other):
            args, kwargs = _replace_argument(overload, args, kwargs, name, other)
            now = _results(overload, args, kwargs)
    return args, kwargs


def _apply_assignment(
    overload: str,
    canonical_case: Mapping[str, Any],
    assignment: Mapping[str, str],
    baseline: Mapping[str, str],
    domains: Mapping[str, Mapping[str, Any]],
    profile: BoundedCoverageProfile,
):
    args, kwargs = decode_arguments(canonical_case["arguments"])
    dtype = assignment.get("dtype", baseline["dtype"])
    shape = assignment.get("shape", baseline["shape"])
    values = assignment.get("values", baseline["values"])
    layout = assignment.get("layout", baseline["layout"])
    captured = _is_call(domains["shape"].get(shape))
    if captured:
        args, kwargs = _captured_arguments(overload, domains["shape"][shape])
    if dtype != baseline["dtype"] or captured:
        args, kwargs = _transform_dtype(overload, args, kwargs, dtype)
    # A grown call fits its extents to the other arguments, so those are set before the shape.
    grows = shape != baseline["shape"] and not captured and _grows(overload, shape)
    if grows:
        args, kwargs = _set_controls(overload, args, kwargs, assignment, baseline, domains)
    if shape != baseline["shape"] and not captured:
        args, kwargs = _transform_shape(overload, args, kwargs, shape, domains["shape"][shape])
    if values != "ordinary":
        args, kwargs = _transform_values(overload, args, kwargs, domains["values"][values])
    if layout != baseline["layout"]:
        args, kwargs = _transform_layout(overload, args, kwargs, layout)
    if not grows:
        args, kwargs = _set_controls(overload, args, kwargs, assignment, baseline, domains)
    if _FIRST_OPERAND in assignment:
        args, kwargs = _narrow_first_operand(overload, args, kwargs, assignment[_FIRST_OPERAND])
    # A workload call keeps its own integers. The general profile has no lowering to test.
    return _tell_integers_apart(overload, args, kwargs) if profile.target and not captured else (args, kwargs)


def _set_controls(overload: str, args, kwargs, assignment, baseline, domains):
    for factor in sorted(name for name in assignment if name.startswith("control:")):
        if assignment[factor] == baseline.get(factor):
            continue
        name = factor.split(":", 1)[1]
        value = domains[factor][assignment[factor]]
        if factor == _GROUPS:
            args, kwargs = _divide_weight(overload, args, kwargs, value)
        args, kwargs = _replace_argument(overload, args, kwargs, name, value)
    return args, kwargs


def _divide_weight(overload: str, args, kwargs, groups: int):
    """The call with the input channels of its weight divided over ``groups``."""
    weight = _argument_values(overload, args, kwargs)["weight"]
    if weight.shape[1] % groups or weight.shape[0] % groups:
        raise ValueError(f"{groups} groups do not divide the {tuple(weight.shape[:2])} channels of the weight")
    return _replace_argument(overload, args, kwargs, "weight", weight[:, : weight.shape[1] // groups].contiguous())


def _narrow_first_operand(overload: str, args, kwargs, dtype_name: str):
    """The call with varied values of a narrower type in its first operand. Refused unless PyTorch widens them."""
    import torch

    dtype = getattr(torch, dtype_name)
    first, *others = _payload_tensors(overload, args, kwargs) or [None]
    if not others:
        raise ValueError("no second operand has another type")
    wide = first.dtype
    narrow = _pattern_values(first.to(dtype), "varied")
    # A tensor list is one argument, so the operand is found by identity.
    args, kwargs = _map_arguments(overload, args, kwargs, lambda tensor, _name: narrow if tensor is first else tensor)
    if any(result.dtype != wide for result in _results(overload, args, kwargs)):
        raise ValueError(f"the result does not have the wider type {_json_name(wide)}")
    return args, kwargs


def _payload_tensors(overload: str, args, kwargs):
    import torch

    schema = resolve_overload(overload)._schema
    found = []

    def collect(value: Any, name: str) -> None:
        if isinstance(value, torch.Tensor):
            if _payload(name):
                found.append(value)
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                collect(item, name)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item, name)

    for index, value in enumerate(args):
        collect(value, schema.arguments[index].name)
    for name, value in kwargs.items():
        collect(value, name)
    return found


def _value_partition_is_witnessed(tensors, partition: str) -> bool:
    import torch

    tensors = [tensor.detach() for tensor in tensors if tensor.numel()]
    if not tensors:
        return False
    if partition == "zero":
        return all(bool(torch.all(tensor == 0)) for tensor in tensors)
    if partition == "nan":
        return any(
            (tensor.is_floating_point() or tensor.is_complex()) and bool(torch.isnan(tensor).any())
            for tensor in tensors
        )
    if partition == "infinity":
        return any(
            (tensor.is_floating_point() or tensor.is_complex()) and bool(torch.isinf(tensor).any())
            for tensor in tensors
        )
    if partition == "sign_mix":
        values = [tensor.real if tensor.is_complex() else tensor for tensor in tensors if tensor.dtype != torch.bool]
        return (
            bool(values)
            and any(bool((tensor < 0).any()) for tensor in values)
            and any(bool((tensor > 0).any()) for tensor in values)
        )
    if partition == "finite_extrema":
        for tensor in tensors:
            values = tensor.real if tensor.is_complex() else tensor
            if values.dtype == torch.bool:
                if bool(values.any()) and bool((~values).any()):
                    return True
            elif values.is_floating_point():
                info = torch.finfo(values.dtype)
                if bool((values == info.min).any()) and bool((values == info.max).any()):
                    return True
            else:
                info = torch.iinfo(values.dtype)
                if bool((values == info.min).any()) and bool((values == info.max).any()):
                    return True
        return False
    if partition == "ties":
        for tensor in tensors:
            flat = tensor.reshape(-1)
            if any(bool((flat[index + 1 :] == flat[index]).any()) for index in range(flat.numel() - 1)):
                return True
        return False
    if partition == "signed_zero":
        for tensor in tensors:
            values = tensor.real if tensor.is_complex() else tensor
            if not values.is_floating_point():
                continue
            zeros = values == 0
            if bool(zeros.any()):
                signs = torch.signbit(values[zeros])
                if bool(signs.any()) and bool((~signs).any()):
                    return True
        return False
    if partition == _RANGE_MINIMUM:
        return len({value for tensor in tensors for value in tensor.unique().tolist()}) == 1
    if partition == "ordinary":
        return True
    if partition == "varied":
        return all(tensor.numel() == 1 or tensor.unique().numel() > 1 for tensor in tensors)
    raise ValueError(f"unknown value partition {partition!r}")


def _matches_call(call: Any, value: Any) -> bool:
    """Whether concrete arguments have the tensor shapes and the other argument values of a workload call."""
    if isinstance(call, Mapping) and "shape" in call:
        return tuple(value.shape) == tuple(call["shape"])
    if isinstance(call, Mapping):
        return all(_matches_call(item, value[name]) for name, item in call.items())
    if isinstance(call, list):
        return len(call) == len(value) and all(map(_matches_call, call, value))
    return call == value


def _validate_assignment_witness(
    overload: str,
    args,
    kwargs,
    assignment: Mapping[str, str],
    baseline: Mapping[str, str],
    shapes: Mapping[str, Any],
) -> None:
    """Refuse labels that the transformed concrete arguments do not actually exhibit."""

    tensors = _payload_tensors(overload, args, kwargs)
    concrete = _argument_values(overload, args, kwargs)
    dtype = assignment["dtype"]
    if dtype != baseline["dtype"]:
        tensor_witness = any(str(tensor.dtype).removeprefix("torch.") == dtype for tensor in tensors)
        schema_witness = "dtype" in concrete and _json_name(concrete["dtype"]) == dtype
        if not tensor_witness and not schema_witness:
            raise ValueError(f"dtype partition {dtype!r} is not present in the concrete arguments")
    shape = assignment["shape"]
    if shape != baseline["shape"]:
        if shape == "broadcast_pair":
            if len(tensors) < 2 or len({tuple(tensor.shape) for tensor in tensors}) < 2:
                raise ValueError("broadcast_pair requires differently shaped payload tensors")
            try:
                import torch

                result_shape = tuple(torch.broadcast_shapes(*(tuple(tensor.shape) for tensor in tensors)))
            except RuntimeError as exc:
                raise ValueError("broadcast_pair payloads are not broadcast-compatible") from exc
            if all(result_shape == tuple(tensor.shape) for tensor in tensors):
                raise ValueError("broadcast_pair does not expand any payload")
        elif _is_call(shapes[shape]):
            if not _matches_call(shapes[shape], concrete):
                raise ValueError(f"workload call {shape!r} is not present in the concrete arguments")
        elif isinstance(shapes[shape], Mapping):
            present = {extent for tensor in tensors for extent in tensor.shape}
            if not set(shapes[shape].values()) <= present:
                # A convolution has no m axis: its input keeps the canonical spatial extents.
                if _packet(overload) != "convolution":
                    raise ValueError(f"contraction shape {shape!r} is not present in the payloads")
        elif _grows(overload, shape):
            grown = [extent for extent in tensors[0].shape if extent > 1][-len(shapes[shape]) :] if tensors else []
            if not grown or grown != list(shapes[shape][-len(grown) :]):
                raise ValueError(f"shape partition {shape!r} is not present in the primary payload")
        elif _packet(overload) in _CREATION_PACKETS:
            expected = shapes[shape]
            actual = _argument_values(overload, args, kwargs).get("size")
            if tuple(actual or ()) != expected:
                raise ValueError(f"shape partition {shape!r} is not present in the creation size")
        else:
            expected = shapes[shape]
            if not tensors or tuple(tensors[0].shape) != expected:
                raise ValueError(f"shape partition {shape!r} is not present in the primary payload")
    layout = assignment["layout"]
    if layout != baseline["layout"]:
        if layout == "noncontiguous_padded":
            witnessed = any(
                tensor.numel()
                and not tensor.is_contiguous()
                and tensor.storage_offset() == 0
                and not any(step == 0 and extent > 1 for extent, step in zip(tensor.shape, tensor.stride()))
                for tensor in tensors
            )
        elif layout == "sliced_offset":
            witnessed = any(tensor.numel() and tensor.storage_offset() > 0 for tensor in tensors)
        elif layout == "zero_stride":
            witnessed = any(
                any(step == 0 and extent > 1 for extent, step in zip(tensor.shape, tensor.stride()))
                for tensor in tensors
            )
        elif layout == "channels_last":
            import torch

            witnessed = any(
                tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last) for tensor in tensors
            )
        else:
            witnessed = False
        if not witnessed:
            raise ValueError(f"layout partition {layout!r} is not present in the concrete arguments")
    values = assignment["values"]
    if values != baseline["values"] and not _value_partition_is_witnessed(tensors, values):
        raise ValueError(f"value partition {values!r} is not present in the concrete arguments")
    for factor, expected in assignment.items():
        if not factor.startswith("control:") or expected == baseline.get(factor):
            continue
        name = factor.split(":", 1)[1]
        if _json_name(concrete[name]) != expected:
            raise ValueError(f"control partition {factor}={expected!r} is not present in the arguments")


def _case_id(overload: str, assignment: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(sorted(assignment.items())), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256((overload + "\0" + encoded).encode()).hexdigest()[:16]
    return f"{overload}::{digest}"


def _scalar_controls(overload: str) -> set[str]:
    arguments = resolve_overload(overload)._schema.arguments
    return {f"control:{item.name}" for item in arguments if str(item.type) in {"number", "Optional[number]"}}


def _scalar(name: str | None) -> float:
    """The number a scalar control's partition name stands for; infinity when the argument is absent or none."""
    return math.inf if name in {None, "none"} else float(name)


def _pair_counts(left: str, left_value: str, right: str, right_value: str, scalars: frozenset[str] | None) -> bool:
    """Whether a suite must show two partitions together. ``scalars`` is None for the general profile: every pair.

    In a target suite only a dtype pairs, with each shape and with each scalar that rounds. An axis, a flag or an exact
    scalar has the same meaning in every dtype and shape, so one case shows it.
    """
    if scalars is None:
        return True
    if "dtype" not in (left, right):
        return False
    factor, value = (right, right_value) if left == "dtype" else (left, left_value)
    return factor == "shape" or (factor in scalars and _rounds(_scalar(value)))


def _rounds(scalar: float) -> bool:
    """Whether a product with the scalar, or a quotient by it, can need rounding: it is no power of two."""
    if scalar == 0 or not math.isfinite(scalar):
        return False
    power = math.log2(abs(scalar))
    # A partition name keeps twelve digits of its scalar.
    return not math.isclose(power, round(power), abs_tol=1e-9)


def _result_elements(expected: Any) -> int:
    if isinstance(expected, list):
        return sum(map(_result_elements, expected))
    if not isinstance(expected, dict):
        return 1
    if expected.get("kind") == "tensor":
        return math.prod(expected["shape"])
    return _result_elements(expected["items"]) if expected.get("kind") == "tuple" else 1


def _obligations(
    overload: str,
    assignment: Mapping[str, str],
    scalars: frozenset[str] | None = None,
    several_results: bool = True,
) -> set[str]:
    """What a case covers. A control in ``scalars`` counts only when several results check it.

    A case with a program variant covers only that, because its program differs from all others.

    A scalar that is zero, or that an integer dtype can truncate to zero, may remove an operand or another scalar from
    the result. Such a case covers that scalar itself, but no other scalar and no pair of the other factors.
    """
    if variants := [f"{factor}={assignment[factor]}" for factor in _PROGRAM_VARIANTS if factor in assignment]:
        dtype = assignment["dtype"]
        pairs = {f"pair::{overload}::{name}::dtype={dtype}" for name in variants}
        return {f"single::{overload}::{name}" for name in variants} | pairs
    checked = scalars or frozenset()
    least = 1.0 if assignment.get("dtype", "").startswith("int") else math.ulp(0.0)
    vanishing = {scalar for scalar in checked if abs(_scalar(assignment.get(scalar))) < least}

    def shown(*factors: str) -> bool:
        own = checked & set(factors)
        return several_results and vanishing <= own if own else len(factors) == 1 or not vanishing

    singles = {f"single::{overload}::{factor}={value}" for factor, value in assignment.items() if shown(factor)}
    pairs = {
        f"pair::{overload}::{left}={assignment[left]}::{right}={assignment[right]}"
        for left, right in itertools.combinations(sorted(assignment), 2)
        if _pair_counts(left, assignment[left], right, assignment[right], scalars) and shown(left, right)
    }
    return {f"overload::{overload}", *singles, *pairs}


def _counted_scalars(overload: str, profile: BoundedCoverageProfile) -> frozenset[str] | None:
    return frozenset(_scalar_controls(overload)) if profile.pair_only_with_dtype else None


def case_obligations(
    overload: str, assignment: Mapping[str, str], expected: Any, profile: BoundedCoverageProfile
) -> list[str]:
    scalars = _counted_scalars(overload, profile)
    return sorted(_obligations(overload, assignment, scalars, _result_elements(expected) > 1))


def _pair_key(left: str, left_value: str, right: str, right_value: str):
    if left > right:
        left, right = right, left
        left_value, right_value = right_value, left_value
    return left, left_value, right, right_value


def _greedy_pairwise_rows(
    domains: Mapping[str, Sequence[str]],
    baseline: Mapping[str, str],
) -> list[dict[str, str]]:
    """Construct a deterministic covering-array candidate pool.

    Exact minimization happens after eager validation. This front end only avoids materializing the
    full Cartesian product: each new row is seeded by the first uncovered pair and every remaining
    coordinate greedily maximizes newly covered pairs. Single-axis and all-baseline interactions are
    already covered by the baseline/singleton candidates, so this routine targets pairs for which
    both values are non-baseline.
    """

    factors = sorted(domains)
    uncovered = {
        _pair_key(left, left_value, right, right_value)
        for left, right in itertools.combinations(factors, 2)
        for left_value in domains[left]
        for right_value in domains[right]
        if left_value != baseline[left] and right_value != baseline[right]
    }
    rows: list[dict[str, str]] = []
    while uncovered:
        left, left_value, right, right_value = min(uncovered)
        row = {left: left_value, right: right_value}
        for factor in factors:
            if factor in row:
                continue
            choices: list[tuple[int, bool, str]] = []
            for value in domains[factor]:
                score = sum(
                    _pair_key(factor, value, assigned_factor, assigned_value) in uncovered
                    for assigned_factor, assigned_value in row.items()
                )
                choices.append((score, value == baseline[factor], value))
            _score, _is_baseline, selected = max(choices, key=lambda item: (item[0], item[1], item[2]))
            row[factor] = selected
        rows.append(dict(sorted(row.items())))
        for factor_a, factor_b in itertools.combinations(factors, 2):
            uncovered.discard(_pair_key(factor_a, row[factor_a], factor_b, row[factor_b]))
    return rows


def _attempt(
    overload: str,
    canonical_case: Mapping[str, Any],
    assignment: Mapping[str, str],
    baseline: Mapping[str, str],
    domains: Mapping[str, Mapping[str, Any]],
    profile: BoundedCoverageProfile,
):
    try:
        if overload == "aten.native_layer_norm_backward.default" and (
            assignment.get("dtype") in {"float16", "bfloat16"} or assignment.get("values") == "finite_extrema"
        ):
            # The pinned CPU kernel returns run-varying/uninitialised lanes for these malformed
            # dependent-statistic combinations. They cannot support a replayable correctness oracle;
            # retain the rejection explicitly instead of allowing a coincidentally equal duplicate run through.
            raise ValueError(
                "pinned eager native_layer_norm_backward is not replay-stable for low-precision "
                "or finite-extrema inputs"
            )
        if overload == "aten.native_group_norm_backward.default" and assignment.get("layout") in {
            "noncontiguous_padded",
            "zero_stride",
        }:
            raise ValueError(
                "pinned eager native_group_norm_backward is not replay-stable for non-contiguous/overlapping inputs"
            )
        if (
            overload in {"aten._fft_c2r.default", "aten._fft_r2c.default"}
            and assignment.get("values") == "finite_extrema"
        ):
            raise ValueError("pinned eager FFT overflow at finite dtype extrema is not replay-stable")
        if overload == "aten.atan2.out" and assignment.get("values") == "nan":
            raise ValueError("NaN output does not provide a replay-stable value-based mutation witness for atan2.out")
        args, kwargs = _apply_assignment(overload, canonical_case, assignment, baseline, domains, profile)
        _validate_assignment_witness(overload, args, kwargs, assignment, baseline, domains["shape"])
        if assignment.get(_RESULT_TYPE) == _LEFT_OUT:
            leave_result_type_out(overload, args, kwargs, profile)
        elif _RESULT_TYPE in assignment and not _payload_tensors(overload, args, kwargs):
            raise ValueError("no operand has another type than the result")
        hidden = what_a_result_hides(overload, args, kwargs) if profile.target else {}
        if _RESULT_TYPE in assignment and _NEVER_READ in hidden.values():
            raise ValueError("the result does not read its operand, so its type converts nothing")
        # Only the range minimum passes the multiply-accumulate width, so that case keeps its values and says so.
        if assignment["values"] != _RANGE_MINIMUM:
            require_shown(hidden)
        first = case_document_from_arguments(
            overload,
            args,
            kwargs,
            comparison=str(canonical_case["comparison"]),
            rng_seed=int(canonical_case["rng_seed"]),
        )
        elements = _result_elements(first["expected"]) + sum(
            tensor.numel() for tensor in _payload_tensors(overload, args, kwargs)
        )
        if profile.target and not _result_elements(first["expected"]):
            raise ValueError("the result has no element to check")
        if profile.target and elements > MAX_STORED_ELEMENTS:
            raise ValueError(f"{elements} payload and result elements exceed the {MAX_STORED_ELEMENTS} a case stores")
        args, kwargs = _apply_assignment(overload, canonical_case, assignment, baseline, domains, profile)
        _validate_assignment_witness(overload, args, kwargs, assignment, baseline, domains["shape"])
        second = case_document_from_arguments(
            overload,
            args,
            kwargs,
            comparison=str(canonical_case["comparison"]),
            rng_seed=int(canonical_case["rng_seed"]),
        )
        if json.dumps(first, sort_keys=True, separators=(",", ":")) != json.dumps(
            second, sort_keys=True, separators=(",", ":")
        ):
            raise RuntimeError("identical eager reruns produced different case documents")
    except Exception as exc:  # noqa: BLE001 -- every invalid grammar cell belongs in the audit ledger
        message = str(exc)[:1000]
        # Some native PyTorch diagnostics accidentally expose process-local pointer-sized integers.
        # Preserve the diagnostic structure but remove values that make identical builds hash differently.
        message = mask_runtime_values(message)
        return None, f"{type(exc).__name__}: {message}"
    full_assignment = dict(sorted(assignment.items()))
    identifier = _case_id(overload, full_assignment)
    return {
        **first,
        **({"not_shown": hidden} if hidden else {}),
        "case_id": identifier,
        "partition_assignment": full_assignment,
        "covered_obligations": case_obligations(overload, full_assignment, first["expected"], profile),
    }, None


def _one_overload_pool(
    overload: str,
    canonical_case: Mapping[str, Any],
    profile: BoundedCoverageProfile,
) -> dict[str, Any]:
    canonical_case = _in_profile_dtype(overload, canonical_case, profile)
    baseline, proposed_domains = _factor_domains(overload, canonical_case, profile)
    fixed_shapes = profile.fixed_shapes(overload)
    scalars = _counted_scalars(overload, profile)
    accepted: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    budget_exhausted = False

    def attempt(assignment: Mapping[str, str], phase: str) -> bool:
        nonlocal budget_exhausted
        normalized = dict(sorted(assignment.items()))
        identifier = _case_id(overload, normalized)
        if identifier in accepted:
            return True
        if len(accepted) >= profile.maximum_candidates_per_overload:
            budget_exhausted = True
            rejected.append(
                {
                    "phase": f"{phase}_budget",
                    "assignment": normalized,
                    "reason": f"candidate budget {profile.maximum_candidates_per_overload} exhausted",
                }
            )
            return False
        case, reason = _attempt(overload, canonical_case, normalized, baseline, proposed_domains, profile)
        if case is None:
            rejected.append({"phase": phase, "assignment": normalized, "reason": reason})
            return False
        accepted[identifier] = case
        return True

    if not attempt(baseline, "baseline"):
        raise RuntimeError(f"canonical case stopped executing for {overload}: {rejected[-1]['reason']}")

    # Every other case varies this one. Its scalars change the result and keep all operands in it.
    start = dict(baseline)
    for factor in sorted((scalars or frozenset()) & set(proposed_domains)):
        changing = [value for value in proposed_domains[factor] if 1 <= abs(_scalar(value)) < math.inf]
        for value in sorted(changing, key=lambda value: (abs(float(value)) == 1, abs(float(value)), value)):
            if attempt({**start, factor: value}, "single"):
                start[factor] = value
                break

    feasible_domains: dict[str, list[str]] = {}
    for factor in sorted(proposed_domains):
        feasible = [start[factor]]
        for value in sorted(proposed_domains[factor]):
            if value in {start[factor], _RANGE_MINIMUM, *fixed_shapes}:
                continue
            assignment = {**start, factor: value}
            if attempt(assignment, "single"):
                feasible.append(value)
        feasible_domains[factor] = sorted(set(feasible))

    pair_attempts = 0
    target_pairs = {
        _pair_key(left, left_value, right, right_value)
        for left, right in itertools.combinations(sorted(feasible_domains), 2)
        for left_value in feasible_domains[left]
        for right_value in feasible_domains[right]
        if left_value != start[left]
        and right_value != start[right]
        and _pair_counts(left, left_value, right, right_value, scalars)
    }
    witnessed_pairs: set[tuple[str, str, str, str]] = set()

    def record_pairs(assignment: Mapping[str, str]) -> None:
        covered = accepted[_case_id(overload, dict(sorted(assignment.items())))]["covered_obligations"]
        for left, right in itertools.combinations(sorted(assignment), 2):
            if f"pair::{overload}::{left}={assignment[left]}::{right}={assignment[right]}" not in covered:
                continue
            if assignment[left] != start[left] and assignment[right] != start[right]:
                witnessed_pairs.add(_pair_key(left, assignment[left], right, assignment[right]))

    # Dense rows make the selected suite small; exact SMT set cover below still proves the result
    # for the concrete eager-valid pool rather than trusting this greedy construction.
    for assignment in _greedy_pairwise_rows(feasible_domains, start):
        pair_attempts += 1
        if len(accepted) >= profile.maximum_candidates_per_overload:
            budget_exhausted = True
            break
        if attempt(assignment, "covering_array"):
            record_pairs(assignment)

    # A dense row can be invalid even though one of its constituent interactions is valid. Probe
    # every still-unwitnessed pair with all other factors at baseline, preserving an exact rejection
    # reason when PyTorch refuses that bounded cell.
    for left, left_value, right, right_value in sorted(target_pairs - witnessed_pairs):
        assignment = {**start, left: left_value, right: right_value}
        pair_attempts += 1
        if len(accepted) >= profile.maximum_candidates_per_overload:
            budget_exhausted = True
            rejected.append(
                {
                    "phase": "pair_budget",
                    "assignment": dict(sorted(assignment.items())),
                    "reason": f"candidate budget {profile.maximum_candidates_per_overload} exhausted",
                }
            )
            continue
        if attempt(assignment, "pair_fallback"):
            record_pairs(assignment)

    # Repack the witnessed feasible interactions into dense, eagerly validated rows. The fallback
    # cases above establish feasibility without guessing; these rows are what let exact set cover
    # discard most of those probes. Each coordinate is added only if the entire partial row still
    # executes deterministically, which naturally handles conditional domains such as NaN being
    # meaningful for floating dtypes but not Boolean tensors.
    uncovered_pairs = set(witnessed_pairs)
    packing_rows = 0
    while uncovered_pairs and len(accepted) < profile.maximum_candidates_per_overload:
        left, left_value, right, right_value = min(uncovered_pairs)
        row = {**start, left: left_value, right: right_value}
        for factor in sorted(feasible_domains):
            if factor in {left, right}:
                continue
            ranked = []
            for value in feasible_domains[factor]:
                trial = {**row, factor: value}
                score = sum(
                    _pair_key(factor, value, assigned_factor, assigned_value) in uncovered_pairs
                    for assigned_factor, assigned_value in row.items()
                )
                ranked.append((score, value == start[factor], value, trial))
            for _score, _baseline_preference, _value, trial in sorted(ranked, reverse=True):
                case, reason = _attempt(overload, canonical_case, trial, baseline, proposed_domains, profile)
                if case is not None:
                    row = trial
                    break
                rejected.append(
                    {
                        "phase": "packing_probe",
                        "assignment": dict(sorted(trial.items())),
                        "reason": reason,
                    }
                )
        if not attempt(row, "packed_pairwise"):
            # The interaction was witnessed by an already accepted dense row, but need not remain
            # feasible after every other factor is reset to baseline. Keep that original concrete
            # witness instead of incorrectly treating conditional feasibility as nondeterminism.
            witness = next(
                (
                    case
                    for case in sorted(accepted.values(), key=lambda item: item["case_id"])
                    if case["partition_assignment"].get(left) == left_value
                    and case["partition_assignment"].get(right) == right_value
                ),
                None,
            )
            if witness is None:
                raise RuntimeError(f"accepted candidates lost witnessed pair for {overload}: {min(uncovered_pairs)}")
            before = len(uncovered_pairs)
            witness_assignment = witness["partition_assignment"]
            for factor_a, factor_b in itertools.combinations(sorted(witness_assignment), 2):
                uncovered_pairs.discard(
                    _pair_key(
                        factor_a,
                        witness_assignment[factor_a],
                        factor_b,
                        witness_assignment[factor_b],
                    )
                )
            if len(uncovered_pairs) == before:
                raise RuntimeError(f"existing pairwise witness made no progress for {overload}")
            continue
        packing_rows += 1
        before = len(uncovered_pairs)
        for factor_a, factor_b in itertools.combinations(sorted(row), 2):
            uncovered_pairs.discard(_pair_key(factor_a, row[factor_a], factor_b, row[factor_b]))
        if len(uncovered_pairs) == before:
            raise RuntimeError(f"pairwise packing made no progress for {overload}")
    if uncovered_pairs:
        budget_exhausted = True

    # A workload call fixes every control and shows a shape, which one dtype is enough for: the operand's if eager takes
    # it. Special operands show themselves in each dtype.
    call = {factor: start[factor] for factor in ("layout", "values")}
    for name, shape in fixed_shapes.items():
        values = _RANGE_MINIMUM if name == _PAST_MAC_WIDTH else start["values"]
        rest = call if _is_call(shape) else {**start, "values": values}
        for dtype in reversed(profile.dtypes):
            if attempt({**rest, "dtype": dtype, "shape": name}, "fixed_shape"):
                feasible_domains["shape"].append(name)
                if _is_call(shape) and not operand_forms(overload, shape):
                    break
        feasible_domains["shape"] = sorted(set(feasible_domains["shape"]))

    # One case for each dtype leaves the result type out, at the largest shape that allows it. A whole scalar is an
    # integer here, because PyTorch takes the default type of a creation operation from its scalar.
    if profile.target and _takes_result_type(overload):
        proposed_domains[_RESULT_TYPE] = {_LEFT_OUT: None}
        choices = [start]
        for factor in sorted(scalars & set(proposed_domains)):
            numbers = {name: value for name, value in proposed_domains[factor].items() if isinstance(value, float)}
            whole = {name: int(value) for name, value in numbers.items() if value.is_integer()}
            proposed_domains[factor] = proposed_domains[factor] | whole
            choices += [{**start, factor: name} for name in feasible_domains[factor] if name in whole]
        past = [name for name, _extents in profile.target_shapes if name in feasible_domains["shape"]]
        for dtype in reversed(profile.dtypes):
            for shape, choice in itertools.product((*past, start["shape"]), choices):
                if attempt({**choice, "dtype": dtype, "shape": shape, _RESULT_TYPE: _LEFT_OUT}, "default_result"):
                    break

    # Pairs of types and groups make other programs. One case shows each, at the largest shape that eager accepts.
    if profile.target:
        import torch

        contractions = [name for name, _extents in profile.contraction_shapes if name in feasible_domains["shape"]]
        largest = [name for name, _extents in profile.target_shapes if name in feasible_domains["shape"]]
        variants = []
        for wide, narrow in itertools.permutations(profile.dtypes, 2):
            types = getattr(torch, wide), getattr(torch, narrow)
            if torch.promote_types(*types) != types[0]:
                continue
            if _takes_result_type(overload):
                proposed_domains[_RESULT_TYPE] |= {narrow: types[1]}
                variants.append({"dtype": wide, _RESULT_TYPE: narrow})
            variants.append({"dtype": wide, _FIRST_OPERAND: narrow})
        if any(argument.name == "groups" for argument in resolve_overload(overload)._schema.arguments):
            proposed_domains[_GROUPS] = {"2": 2}
            variants.append({"dtype": profile.dtypes[-1], _GROUPS: "2"})
        for variant in variants:
            for shape in (*largest, *contractions, start["shape"]):
                if attempt({**start, **variant, "shape": shape}, "program_variant"):
                    break

    raw_candidate_count = len(accepted)
    accepted, eqsat = quotient_observational_equivalents(accepted)
    witnessed_obligations = sorted(
        {obligation for case in accepted.values() for obligation in case["covered_obligations"]}
    )
    cover = exact_minimum_cover(
        witnessed_obligations,
        {identifier: case["covered_obligations"] for identifier, case in accepted.items()},
    )
    if cover.status != "optimal" or not cover.selected_union_matches_denominator:
        raise RuntimeError(f"exact bounded cover failed for {overload}: {cover.to_dict()}")
    return {
        "overload": overload,
        "baseline": dict(sorted(baseline.items())),
        "feasible_domains": dict(sorted(feasible_domains.items())),
        "raw_candidate_count": raw_candidate_count,
        "candidate_count": len(accepted),
        "eqsat": eqsat,
        "pair_attempt_count": pair_attempts,
        "packed_pairwise_row_count": packing_rows,
        "candidate_budget_exhausted": budget_exhausted,
        "witnessed_obligation_count": len(witnessed_obligations),
        "witnessed_obligations": witnessed_obligations,
        "selected_count": cover.selected_count,
        "selected_case_ids": cover.selected_capsules,
        "cover": cover.to_dict(),
        "candidates": dict(sorted(accepted.items())),
        "rejected": rejected,
    }


def bounded_core_aten_suite(
    denominator: Sequence[str],
    *,
    pytorch_version: str,
    profile: BoundedCoverageProfile | None = None,
) -> dict[str, Any]:
    """Generate, eagerly validate, and exactly reduce the bounded Core ATen suite."""

    profile = profile or BoundedCoverageProfile()
    registry = core_aten_cases()
    names = sorted(set(str(name) for name in denominator))
    if names != list(registry):
        raise RuntimeError("bounded suite denominator does not equal the canonical Core ATen registry")
    canonical = {name: case_document(registry[name]) for name in names}
    pools = {name: _one_overload_pool(name, canonical[name], profile) for name in names}
    return assemble_bounded_core_aten_suite(
        names,
        pytorch_version=pytorch_version,
        profile=profile,
        pools=pools,
    )


def assemble_bounded_core_aten_suite(
    denominator: Sequence[str],
    *,
    pytorch_version: str,
    profile: BoundedCoverageProfile,
    pools: Mapping[str, Mapping[str, Any]],
    generator_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate independently generated per-overload pools and assemble the sealed suite."""

    names = sorted(set(str(name) for name in denominator))
    if set(pools) != set(names):
        raise RuntimeError(
            f"bounded pool registry mismatch: missing={sorted(set(names) - set(pools))}, "
            f"extra={sorted(set(pools) - set(names))}"
        )
    for name in names:
        if pools[name].get("overload") != name:
            raise RuntimeError(f"bounded pool identity mismatch for {name}")
        cover = pools[name].get("cover")
        if not isinstance(cover, Mapping) or cover.get("status") != "optimal":
            raise RuntimeError(f"bounded pool has no optimal cover certificate for {name}")
        objective = int(cover.get("objective_value", -1))
        if (
            not cover.get("objective_bounds_closed")
            or cover.get("minimum_cardinality_lower_bound") != objective
            or cover.get("minimum_cardinality_upper_bound") != objective
        ):
            raise RuntimeError(f"bounded pool has no closed minimum-cardinality bounds for {name}")
    selected = [
        pools[name]["candidates"][identifier] for name in names for identifier in pools[name]["selected_case_ids"]
    ]
    selected.sort(key=lambda case: case["case_id"])
    all_obligations = sorted({obligation for pool in pools.values() for obligation in pool["witnessed_obligations"]})
    selected_union = sorted({obligation for case in selected for obligation in case["covered_obligations"]})
    if selected_union != all_obligations:
        raise RuntimeError("selected bounded-suite union does not equal witnessed obligations")
    candidate_count = sum(pool["candidate_count"] for pool in pools.values())
    raw_candidate_count = sum(pool["raw_candidate_count"] for pool in pools.values())
    rejected_count = sum(len(pool["rejected"]) for pool in pools.values())
    budget_exhausted = sorted(name for name, pool in pools.items() if pool["candidate_budget_exhausted"])
    solver_identities = {
        (str(pool["cover"]["solver"]), str(pool["cover"]["solver_version"])) for pool in pools.values()
    }
    eqsat_versions = {str(pool["eqsat"]["xdsl_version"]) for pool in pools.values()}
    if len(solver_identities) != 1 or len(eqsat_versions) != 1:
        raise RuntimeError("bounded pools disagree on solver or equality-saturation engine identity")
    solver_name, solver_version = next(iter(solver_identities))
    document = {
        "schema_version": 1,
        "scope": "bounded Core ATen semantic partitions and pairwise interactions",
        "claim": "complete exact minimum over witnessed feasible cells in the recorded bounded grammar",
        "exclusions": [
            "not a proof over arbitrary tensor sizes, values, programs, dynamic shapes, or models",
            "eager-invalid and generator-unwitnessed cells are retained as rejected attempts, not covered",
            "target-specific tile, memory-capacity, DMA, and numeric-datapath edges are outside this profile",
        ],
        "pytorch_version": pytorch_version,
        "denominator_sha256": overload_digest(names),
        "overload_count": len(names),
        "profile": profile.to_dict(),
        "profile_sha256": profile.sha256,
        "generator_sha256": generator_sha256,
        "engines": {
            "set_cover": solver_name,
            "set_cover_version": solver_version,
            "minimum_certificate": "Z3 Optimize lower and upper cardinality bounds are equal for every overload",
            "observational_quotient": "xdsl-eqsat",
            "observational_quotient_version": next(iter(eqsat_versions)),
            "eqsat_rewrite_rules": [],
        },
        "candidate_count": candidate_count,
        "raw_candidate_count": raw_candidate_count,
        "eqsat_eliminated_candidate_count": raw_candidate_count - candidate_count,
        "eqsat_nontrivial_eclass_count": sum(int(pool["eqsat"]["nontrivial_eclass_count"]) for pool in pools.values()),
        "selected_count": len(selected),
        "witnessed_obligation_count": len(all_obligations),
        "witnessed_obligations": all_obligations,
        "rejected_attempt_count": rejected_count,
        "candidate_budget_exhausted_overloads": budget_exhausted,
        "complete": not budget_exhausted and selected_union == all_obligations,
        "selected_union_sha256": overload_digest(all_obligations),
        "selected_cases": selected,
        "overloads": pools,
    }
    document["suite_sha256"] = bounded_suite_digest(document)
    return document


def bounded_summary(document: Mapping[str, Any]) -> str:
    """Render the concise, publication-safe summary stored beside the JSON artifact."""

    exhausted = list(document["candidate_budget_exhausted_overloads"])
    status = "complete" if document["complete"] else "incomplete"
    lines = [
        "# Bounded Core ATen semantic coverage",
        "",
        f"Status: **{status}**.",
        "",
        f"- PyTorch: `{document['pytorch_version']}`",
        f"- Core ATen overloads: {document['overload_count']}",
        f"- Generated eager-valid candidates: {document['candidate_count']}",
        f"- Pre-eqsat eager-valid candidates: {document['raw_candidate_count']}",
        f"- Exact observational duplicates removed by xDSL eqsat: {document['eqsat_eliminated_candidate_count']}",
        f"- Exact minimum selected cases: {document['selected_count']}",
        f"- Witnessed single/pair obligations: {document['witnessed_obligation_count']}",
        f"- Retained rejected attempts: {document['rejected_attempt_count']}",
        f"- Profile digest: `{document['profile_sha256']}`",
        f"- Generator digest: `{document['generator_sha256']}`",
        f"- Minimum certificate: {document['engines']['minimum_certificate']}",
        "",
        "The selected set is the proven exact minimum only over the recorded eager-valid candidate pool. "
        "Completeness means every witnessed feasible single partition and pairwise interaction in "
        "the bounded grammar is covered. It does not prove correctness for arbitrary PyTorch models.",
        "",
    ]
    if exhausted:
        lines.extend(
            [
                "## Candidate-budget gaps",
                "",
                *[f"- `{name}`" for name in exhausted],
                "",
            ]
        )
    lines.extend(
        [
            "## Bound",
            "",
            "- ranks 0–4; extents drawn from 0, 1, 2, 3, and 5; at most 256 elements",
            "- bool, int8, int32, int64, float16, bfloat16, float32, and complex64 where eager-valid",
            "- contiguous, padded non-contiguous, nonzero-offset, zero-stride, and channels-last layouts",
            "- ordinary, zero, sign, finite-extrema, NaN, infinity, tie, and signed-zero values",
            "- finite Boolean/enumerated controls and selected default/non-default numeric controls",
            "- all witnessed two-factor interactions; no unbounded Cartesian-product claim",
            "",
        ]
    )
    return "\n".join(lines)
