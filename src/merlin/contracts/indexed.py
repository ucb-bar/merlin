"""Static indexed equations. A source equation carries no target or storage assumptions.

Output subscripts define the outer axes. Reduction axes follow in the author's
order, outermost first. Matching preserves that order, the integer-affine maps
and the numerical policy. It does not prove that a device implements the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar

from .index_map import IndexMap
from .views import Record

V = TypeVar("V")

if TYPE_CHECKING:
    from merlin.compiler.semantic.instruction import InstructionDescriptor
    from merlin.compiler.semantic.model import SemanticNode


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.isidentifier():
        raise ValueError("expected an identifier")


def _text(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")


class _Linear:
    def __add__(self, other: Index) -> Affine:
        a, b = _affine(self), _affine(other)
        coefficients = dict(a.terms)
        for axis, coefficient in b.terms:
            coefficients[axis] = coefficients.get(axis, 0) + coefficient
        return Affine(tuple((axis, c) for axis, c in sorted(coefficients.items()) if c), a.offset + b.offset)

    __radd__ = __add__

    def __mul__(self, factor: int) -> Affine:
        if type(factor) is not int:
            raise ValueError("affine indices require an integer multiplier")
        a = _affine(self)
        return Affine(tuple((x, c * factor) for x, c in a.terms if factor), a.offset * factor)

    __rmul__ = __mul__

    def __sub__(self, other: Index) -> Affine:
        return self + _affine(other) * -1

    def __rsub__(self, other: Index) -> Affine:
        return _affine(other) + self * -1


@dataclass(frozen=True, order=True)
class Axis(_Linear):
    name: str
    extent: int

    def __post_init__(self) -> None:
        _name(self.name)
        if type(self.extent) is not int or self.extent < 1:
            raise ValueError("axis extent must be a positive integer")


@dataclass(frozen=True)
class Affine(_Linear):
    terms: tuple[tuple[Axis, int], ...]
    offset: int = 0

    def __post_init__(self) -> None:
        if type(self.offset) is not int or not isinstance(self.terms, tuple):
            raise ValueError("expected integer-affine index")
        names: set[str] = set()
        for term in self.terms:
            if not isinstance(term, tuple) or len(term) != 2:
                raise ValueError("expected an axis and coefficient")
            axis, c = term
            if not isinstance(axis, Axis) or axis.name in names or type(c) is not int or not c:
                raise ValueError("expected distinct axes and nonzero integer coefficients")
            names.add(axis.name)

    def bounds(self) -> tuple[int, int]:
        low = high = self.offset
        for axis, c in self.terms:
            span = c * (axis.extent - 1)
            low += min(0, span)
            high += max(0, span)
        return low, high


Index = Axis | Affine | int


def _affine(value: object) -> Affine:
    if isinstance(value, Affine):
        return value
    if isinstance(value, Axis):
        return Affine(((value, 1),))
    if type(value) is int:
        return Affine((), value)
    raise ValueError("expected an axis, affine expression or integer index")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        _name(self.name)
        _text(self.dtype)
        if not isinstance(self.shape, tuple) or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("tensor shape requires positive static dimensions")

    def __getitem__(self, key: Index | tuple[Index, ...]) -> Access:
        indices = key if isinstance(key, tuple) else (key,)
        return Access(self, tuple(_affine(i) for i in indices))


@dataclass(frozen=True)
class Access:
    tensor: Tensor
    indices: tuple[Affine, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, Tensor) or not isinstance(self.indices, tuple):
            raise TypeError("expected an indexed tensor")
        if len(self.indices) != len(self.tensor.shape):
            raise ValueError(f"{self.tensor.name}: index rank mismatch")
        for index, extent in zip(self.indices, self.tensor.shape, strict=True):
            if not isinstance(index, Affine):
                raise TypeError("expected an affine index")
            low, high = index.bounds()
            if low < 0 or high >= extent:
                raise ValueError(f"{self.tensor.name}: [{low}, {high}] out of bounds for extent {extent}")

    def __add__(self, other: Access) -> Operation:
        return Operation("add", (self, other))

    def __sub__(self, other: Access) -> Operation:
        return Operation("sub", (self, other))

    def __mul__(self, other: Access) -> Operation:
        return Operation("mul", (self, other))

    def write(self, value: Access | Operation, policy: str) -> Equation:
        """Assign one indexed result with an explicit arithmetic policy."""
        return Equation(self, value, policy)

    def _map(self, axes: tuple[Axis, ...]) -> IndexMap:
        rows = tuple(tuple(dict(i.terms).get(a, 0) for a in axes) for i in self.indices)
        return IndexMap(len(axes), rows, tuple(i.offset for i in self.indices))

    def projection(self) -> tuple[Axis, ...] | None:
        """Input axes in storage order, if each index traverses its full dimension."""
        axes = []
        for index, dim in zip(self.indices, self.tensor.shape, strict=True):
            if index.offset or len(index.terms) != 1:
                return None
            axis, c = index.terms[0]
            if c != 1 or axis.extent != dim:
                return None
            axes.append(axis)
        return tuple(axes)


Kind = Literal["accumulate", "fma", "add", "sub", "mul", "minimum", "maximum", "signed_shift", "max_zero", "sum", "min", "max", "sum_product"]


@dataclass(frozen=True)
class Operation:
    kind: Kind
    arguments: tuple[Access, ...]
    reductions: tuple[Axis, ...] = ()

    def __post_init__(self) -> None:
        arity = {
            "accumulate": 3, "fma": 3, "add": 2, "sub": 2, "mul": 2, "minimum": 2, "maximum": 2,
            "signed_shift": 2, "max_zero": 1, "sum": 1, "min": 1, "max": 1, "sum_product": 2,
        }
        if (not isinstance(self.arguments, tuple) or len(self.arguments) != arity.get(self.kind)
                or not all(isinstance(a, Access) for a in self.arguments)):
            raise ValueError("unknown operation or invalid operands")
        if (not isinstance(self.reductions, tuple) or not all(isinstance(a, Axis) for a in self.reductions)
                or bool(self.reductions) != (self.kind in {"accumulate", "sum", "min", "max", "sum_product"})):
            raise ValueError("expected explicit axes only for reductions")


def accumulate(seed: Access, reduction: Operation) -> Operation:
    """Add a prior output tile once, outside the product reduction."""
    if reduction.kind != "sum_product":
        raise ValueError("expected an explicitly reduced product")
    if any(axis in reduction.reductions for index in seed.indices for axis, _ in index.terms):
        raise ValueError("accumulator seed cannot depend on reduction axes")
    return Operation("accumulate", (*reduction.arguments, seed), reduction.reductions)


def fma(lhs: Access, rhs: Access, addend: Access) -> Operation:
    """A single rounding of the exact product plus addend."""
    return Operation("fma", (lhs, rhs, addend))


def minimum(lhs: Access, rhs: Access) -> Operation:
    return Operation("minimum", (lhs, rhs))


def maximum(lhs: Access, rhs: Access) -> Operation:
    return Operation("maximum", (lhs, rhs))


def signed_shift(value: Access, count: Access) -> Operation:
    """Arithmetic right shift by a signed low log2(width)-bit count. Negative counts shift left."""
    return Operation("signed_shift", (value, count))


def max_zero(value: Access) -> Operation:
    return Operation("max_zero", (value,))


def sum_over(axes: Axis | tuple[Axis, ...], value: Access | Operation) -> Operation:
    domain = (axes,) if isinstance(axes, Axis) else axes
    if isinstance(value, Access):
        return Operation("sum", (value,), domain)
    if isinstance(value, Operation) and value.kind == "mul":
        return Operation("sum_product", value.arguments, domain)
    raise ValueError("sum_over requires an access or a product of two accesses")


def min_over(axes: Axis | tuple[Axis, ...], value: Access) -> Operation:
    return Operation("min", (value,), (axes,) if isinstance(axes, Axis) else axes)


def max_over(axes: Axis | tuple[Axis, ...], value: Access) -> Operation:
    return Operation("max", (value,), (axes,) if isinstance(axes, Axis) else axes)


@dataclass(frozen=True)
class Equation:
    output: Access
    value: Access | Operation
    numerical_policy: str
    input_policies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.output, Access) or not isinstance(self.value, (Access, Operation)):
            raise TypeError("expected a tensor output and a supported operation")
        _text(self.numerical_policy)
        if not isinstance(self.input_policies, tuple):
            raise TypeError("expected input policies in operand order")
        if not self.input_policies:
            object.__setattr__(self, "input_policies", (self.numerical_policy,) * len(self.inputs))
        if len(self.input_policies) != len(self.inputs):
            raise ValueError("one policy required per input")
        axes = self.axes
        if not axes or len({axis.name for axis in axes}) != len(axes):
            raise ValueError("expected a nonempty domain of distinct output and reduction axes")
        if self.op == "accumulate" and self.reads[-1].projection() != self.output.projection():
            raise ValueError("accumulator seed must address the output coordinates exactly once")
        reads: dict[str, tuple[Access, str]] = {}
        used: set[Axis] = set()
        for read, policy in zip(self.reads, self.input_policies, strict=True):
            _text(policy)
            name = read.tensor.name
            if name == self.output.tensor.name or reads.setdefault(name, (read, policy)) != (read, policy):
                raise ValueError(f"{name}: conflicting tensor uses")
            used.update(a for index in read.indices for a, _ in index.terms)
        if used != set(axes):
            raise ValueError("input axes and extents must match the output and reduction domain")
        if isinstance(self.value, Access) and self.value.tensor.dtype != self.output.tensor.dtype:
            raise ValueError("a direct indexed copy cannot change dtype")

    def __call__(self, *operands: V) -> tuple[Equation, tuple[V, ...]]:
        """Name the values that take the place of the inputs, in input order."""
        if len(operands) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} operands, got {len(operands)}")
        return self, operands

    @property
    def reads(self) -> tuple[Access, ...]:
        return (self.value,) if isinstance(self.value, Access) else self.value.arguments

    @property
    def inputs(self) -> tuple[Tensor, ...]:
        return tuple(access.tensor for access in self.reads)

    @property
    def axes(self) -> tuple[Axis, ...]:
        free = self.output.projection()
        if free is None:
            raise ValueError("output must be indexed by full, direct axes")
        return free if isinstance(self.value, Access) else free + self.value.reductions

    @property
    def op(self) -> str:
        if isinstance(self.value, Operation):
            return self.value.kind
        projection = self.value.projection()
        if projection == self.axes:
            return "identity"
        if projection and len(projection) == len(self.axes) and set(projection) == set(self.axes):
            return "transpose"
        return "gather"

    @property
    def index_maps(self) -> tuple[IndexMap, ...]:
        return tuple(a._map(self.axes) for a in (*self.reads, self.output))

    def _attrs(self) -> tuple[tuple[str, int], ...]:
        # Maps alone omit trip counts, e.g. two prefix sums of the same vector.
        return tuple((f"extent_{i}", a.extent) for i, a in enumerate(self.axes))

    def input_nodes(self) -> tuple[SemanticNode, ...]:
        from merlin.compiler.semantic.model import SemanticNode, TensorType

        return tuple(SemanticNode(t.name, "input", (), TensorType(t.shape, t.dtype, policy), effect="input")
                     for t, policy in zip(self.inputs, self.input_policies, strict=True))

    def node(self) -> SemanticNode:
        from merlin.compiler.semantic.model import SemanticNode, TensorType

        result = self.output.tensor
        return SemanticNode(result.name, self.op, tuple(t.name for t in self.inputs),
                            TensorType(result.shape, result.dtype, self.numerical_policy),
                            self._attrs(), index_maps=self.index_maps)

    def descriptor(self, name: str, *, input_storages: tuple[str, ...], output_storage: str,
                   extent: int = 1) -> InstructionDescriptor:
        """One exact target signature. Physical extent is in the target's storage units."""
        from merlin.compiler.semantic.instruction import (
            AxisBound,
            InstructionDescriptor,
        )

        _text(name)
        _text(output_storage)
        if not isinstance(input_storages, tuple) or len(input_storages) != len(self.inputs):
            raise ValueError("one storage required per input")
        for storage in input_storages:
            _text(storage)
        if type(extent) is not int or extent <= 0:
            raise ValueError("expected a positive storage extent")

        def bounds(t: Tensor) -> tuple[AxisBound, ...]:
            return tuple(AxisBound(i, n, n) for i, n in enumerate(t.shape))

        result = self.output.tensor
        return InstructionDescriptor(
            name, self.op, input_storages, output_storage, result.dtype, self.numerical_policy,
            ranks=(len(result.shape),), required_attrs=self._attrs(), extent=extent,
            input_dtypes=tuple(t.dtype for t in self.inputs), input_numerical_policies=self.input_policies,
            input_ranks=tuple(len(t.shape) for t in self.inputs), index_maps=self.index_maps,
            shape_contract="bounded", output_axis_bounds=bounds(result),
            input_axis_bounds=tuple(bounds(t) for t in self.inputs),
        )

    def record(self) -> Record:
        return {
            "schema": "merlin.indexed.v1", "op": self.op,
            "axes": [[axis.name, axis.extent] for axis in self.axes],
            "ports": [{"name": t.name, "dtype": t.dtype, "shape": list(t.shape), "map": m.record()}
                      for t, m in zip((*self.inputs, self.output.tensor), self.index_maps, strict=True)],
            "numerical_policy": self.numerical_policy, "input_policies": list(self.input_policies),
        }

    @classmethod
    def from_record(cls, row: Record) -> Equation:
        """Recover a closed expression and recheck the domain, shapes, indices and operation."""
        if not isinstance(row, dict) or row.get("schema") != "merlin.indexed.v1":
            raise ValueError("invalid indexed equation schema")
        try:
            axes = tuple(Axis(name, extent) for name, extent in row["axes"])
            ports = []
            for port in row["ports"]:
                tensor = Tensor(port["name"], tuple(port["shape"]), port["dtype"])
                m = IndexMap.from_record(port["map"])
                if m.loop_rank != len(axes):
                    raise ValueError("map rank differs from iteration domain")
                indices = tuple(Affine(tuple(sorted((a, c) for a, c in zip(axes, coeffs, strict=True) if c)), offset)
                                for coeffs, offset in zip(m.coefficients, m.offsets, strict=True))
                ports.append(Access(tensor, indices))
            *inputs, output = ports
            op = row["op"]
            value: Access | Operation
            if op in ("identity", "transpose", "gather"):
                value, = inputs
            else:
                value = Operation(op, tuple(inputs), axes[len(output.indices):])
            result = cls(output, value, row["numerical_policy"], tuple(row["input_policies"]))
        except (KeyError, TypeError) as error:
            raise ValueError("malformed indexed equation") from error
        if result.record() != row:
            raise ValueError("unexpected fields or inconsistent indexed equation")
        return result


def lane_arithmetic(axis: Axis, dtype: str, *, policy: str) -> tuple[Equation, Equation, Equation]:
    """Independent active elements, in sum, difference and product order."""
    x, y, z = (Tensor(name, (axis.extent,), dtype) for name in ("x", "y", "z"))
    return (
        Equation(z[axis], x[axis] + y[axis], policy),
        Equation(z[axis], x[axis] - y[axis], policy),
        Equation(z[axis], x[axis] * y[axis], policy),
    )


def signed_extrema(axis: Axis, dtype: str) -> tuple[Equation, Equation]:
    """Pointwise signed comparisons preserve the selected operand exactly."""
    if dtype not in ("int8", "int16", "int32", "int64"):
        raise ValueError("expected a supported signed integer lane type")
    x, y, z = (Tensor(name, (axis.extent,), dtype) for name in ("x", "y", "z"))
    return Equation(z[axis], minimum(x[axis], y[axis]), "wrap"), Equation(z[axis], maximum(x[axis], y[axis]), "wrap")


def outer_product(rows: int, columns: int, *, operand: str, result: str, policy: str) -> Equation:
    """One unreduced contribution. The surrounding instruction owns any accumulator update."""
    i, j = Axis("row", rows), Axis("column", columns)
    x, y = Tensor("x", (rows,), operand), Tensor("y", (columns,), operand)
    delta = Tensor("delta", (rows, columns), result)
    return Equation(delta[i, j], x[i] * y[j], policy)
