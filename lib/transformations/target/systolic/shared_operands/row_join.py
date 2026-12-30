"""Bind disjoint raw projection rows to a single checked dense reduction."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from itertools import accumulate

from merlin.common.digest import canonical_sha256
from merlin.compiler.ir.certificates import ir_digest
from merlin.compiler.schedule.blocks import Load, Store
from merlin.compiler.schedule.commands.ir import (
    Call, Const, CommandSchedule, Loop, Ptr, TensorArg, as_expr, check_integer_domain, check_structure,
)
from merlin.compiler.target.common.library_sources import admission_point
from merlin.compiler.target.common.transfers import TransferBounds
from merlin.compiler.target.systolic.dense.compact import emit_compact_dense
from merlin.compiler.target.systolic.dense.plans import make_dense_schedule_plan
from merlin.compiler.target.systolic.panels.epochs import DensePanelEpochLaw
from merlin.compiler.target.systolic.panels.pipeline import DRAIN, schedule_dense_panel_pipeline
from merlin.compiler.target.systolic.panels.readouts import _affine_window_bounds
from merlin.compiler.target.systolic.panels.retained import (
    DenseRetainedReductionAdmission, dense_retained_choices, dense_retained_operand_hoists,
)
from merlin.compiler.target.systolic.planning import DenseProblem

_DTYPES = ("i8", "i8", "i32")
_DRAIN = Call(DRAIN, ())


@dataclass(frozen=True)
class DenseRowTransfer:
    """Selected limit for a contiguous host-to-local or local-to-host window."""

    addressable_rows: int
    max_rows: int
    max_columns: int
    local_row_alignment: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in asdict(self).values()):
            raise ValueError("row transfer limits require positive integer bounds")

    def admits(self, row, rows, columns, domains):
        first, last = _affine_window_bounds(row, domains)
        minimum_rows, maximum_rows = _affine_window_bounds(rows, domains)
        minimum_columns, maximum_columns = _affine_window_bounds(columns, domains)
        # This family independently addresses every member start. An adapter
        # which cannot address subsets at each local row must use its fallback.
        return (
            0 <= first <= last
            and 0 < minimum_rows <= maximum_rows <= self.max_rows
            and 0 < minimum_columns <= maximum_columns <= self.max_columns
            and last + maximum_rows <= self.addressable_rows
        )


@dataclass(frozen=True)
class DenseRowTransfers:
    """Partial row windows selected by the target for this execution identity.

    ``load`` and ``store`` are the data mover's bounds from hardware facts; every emitted row is
    checked against the bound of its direction.
    """

    qualification_identity: str
    lhs: DenseRowTransfer
    rhs: DenseRowTransfer
    output: DenseRowTransfer
    load: TransferBounds
    store: TransferBounds

    def __post_init__(self):
        if (type(self.qualification_identity) is not str or not self.qualification_identity
                or any(type(limit) is not DenseRowTransfer for limit in (self.lhs, self.rhs, self.output))
                or any(type(bound) is not TransferBounds or bound.direction != direction
                       for bound, direction in ((self.load, "load"), (self.store, "store")))):
            raise ValueError("row transfers require three checked local windows, an execution identity and "
                             "transfer bounds from hardware facts")


@dataclass(frozen=True)
class _Rows:
    argument: int
    start: int
    end: int

    @property
    def count(self):
        return self.end - self.start


@dataclass(frozen=True)
class _RowSource:
    problem: DenseProblem
    members: tuple[_Rows, ...]
    rhs: int
    source_sha256: str

    def abi(self):
        p = self.problem
        return (
            TensorArg("rhs", (p.k, p.n), _DTYPES[1], "read"),
            *(TensorArg(f"lhs{i}", (member.count, p.k), _DTYPES[0], "read")
              for i, member in enumerate(self.members)),
            *(TensorArg(f"output{i}", (member.count, p.n), _DTYPES[2], "write")
              for i, member in enumerate(self.members)),
        )


def _source(dispatch, design, resources):
    from merlin.compiler.interface.structured import check_mapping
    from merlin.compiler.placement.outlined import Dispatch

    if type(dispatch) is not Dispatch or dispatch.unit != design.name or dispatch.retained_operand != "rhs":
        return None
    if any(tuple(dispatch.attributes[key].get_values()) for key in ("resident", "resident_results")):
        return None
    # The ordinary structured reader checks the common SSA RHS, exact signed
    # dot body and zero seed, ordered observable outputs, and external inputs.
    products = dispatch.projections()
    if not 2 <= len(products) <= resources.candidate_budget or any(
        row.scale is not None or row.bias is not None or row.relu for row in products
    ):
        return None
    check_mapping(dispatch.call, products, design, attributes=dispatch.attributes)
    rhs_index = products[0].operands[1]
    lhs_indices = tuple(row.operands[0] for row in products)
    arguments = {rhs_index, *lhs_indices}
    if len(arguments) != 1 + len(products) or arguments != set(range(len(dispatch.block.args))):
        return None
    shapes = tuple(dispatch.block.args[index].type.get_shape() for index in (rhs_index, *lhs_indices))
    if any(len(shape) != 2 or min(shape) < 1 for shape in shapes):
        return None
    k, n = shapes[0]
    spec = design.software["mappings"][dispatch.mapping]
    tile_m, tile_n, tile_k = spec["tile"]
    boundaries = tuple(accumulate((shape[0] for shape in shapes[1:]), initial=0))
    if spec["transpose_weights"] or boundaries[-1] > tile_m:
        return None
    members = tuple(_Rows(index, boundaries[i], boundaries[i + 1]) for i, index in enumerate(lhs_indices))
    return _RowSource(DenseProblem(boundaries[-1], k, n, tile_m, tile_k, tile_n, 1, 1, 4), members, rhs_index,
                      ir_digest(dispatch.function))


def _bind(logical, source, adapter, transfers, *, static_budget, admission):
    """Preserve every loop and completion while splitting only disjoint row DMA."""
    p = source.problem
    sites = 0

    def transfer(op, tensor, pitch, width, domains):
        limits, row = (
            (transfers.output, op.accumulator_row) if type(op) is Store else
            (transfers.lhs if op.role == "lhs" else transfers.rhs, op.row)
        )
        if not limits.admits(row, op.rows, op.cols, domains):
            raise ValueError("row join physical transfer exceeds the selected row address or extent domain")
        columns = _affine_window_bounds(op.cols, domains)[1]
        bound = transfers.store if type(op) is Store else transfers.load
        bound.check_row(columns * width, what=f"row join transfer row of {columns} columns")
        call = adapter.encode(op)
        if adapter.project(call) != op:
            raise ValueError("row join adapter changed a physical DMA rectangle")
        if any(key == "host" for key, _ in call.args):
            raise ValueError("row join needs an unbound dense DMA instruction")
        offset = (as_expr(op.dram_row) * pitch + op.dram_col) * width
        return replace(call, args=(*call.args, ("host", Ptr(tensor, offset))))

    def walk(body, domains):
        nonlocal sites
        result = []
        for statement in body:
            if type(statement) is Loop:
                result.append(replace(statement, body=walk(statement.body, {**domains, statement.var: (0, statement.extent - 1)})))
                continue
            physical = (statement,)
            if statement != _DRAIN:
                op = adapter.project(statement)
                if type(op) is Load and op.role == "weight":
                    physical = (transfer(op, "rhs", p.n, p.rhs_bytes, domains),)
                elif type(op) is Store or (type(op) is Load and op.role == "lhs"):
                    if _affine_window_bounds(op.dram_row, domains) != (0, 0) or _affine_window_bounds(op.rows, domains) != (p.m, p.m):
                        raise ValueError("row join requires every joined DMA to span the entire original row tile")
                    if type(op) is Load:
                        physical = tuple(
                            transfer(replace(op, dram_row=Const(0), rows=Const(member.count), row=op.row + member.start),
                                     f"lhs{i}", p.k, p.lhs_bytes, domains)
                            for i, member in enumerate(source.members)
                        )
                    else:
                        physical = tuple(
                            transfer(replace(op, dram_row=Const(0), rows=Const(member.count),
                                             accumulator_row=op.accumulator_row + member.start),
                                     f"output{i}", p.n, p.accumulator_bytes, domains)
                            for i, member in enumerate(source.members)
                        )
            result.extend(physical)
            sites += len(physical)
        return tuple(result)

    physical = replace(logical, args=source.abi(), body=walk(logical.body, {}))
    if sites > static_budget or check_structure(physical):
        raise ValueError("row join exceeded physical command budget or changed counted structure")
    check_integer_domain(physical, adapter.index_bits)

    def count(body, factor=1):
        loads = stores = 0
        for statement in body:
            if type(statement) is Loop:
                if statement.body[-1:] == (_DRAIN,):
                    epoch_loads, epoch_stores = count(statement.body)
                    if epoch_loads > admission.max_issued_loads or epoch_stores > admission.max_issued_readouts:
                        raise ValueError("row join exceeds the selected physical issue bounds")
                else:
                    below = count(statement.body, factor * statement.extent)
                    loads += below[0]
                    stores += below[1]
            elif statement != _DRAIN:
                effect = adapter.project(replace(statement, args=tuple(pair for pair in statement.args if pair[0] != "host")))
                loads += factor * (type(effect) is Load)
                stores += factor * (type(effect) is Store)
        return loads, stores

    count(physical.body)
    return physical


@dataclass(frozen=True)
class DenseRowJoinResult:
    """Checked physical command stream plus the original multi-result call order."""

    kernel: CommandSchedule
    report: dict
    argument_order: tuple[int, ...]
    _validate: Callable[["DenseRowJoinResult"], None]

    def revalidate(self):
        self._validate(self)


@admission_point(
    "merlin.compiler.target.systolic.shared_operands.row_join.schedule_dense_row_join",
    fallback_route="caller-selected original shared RHS route",
    none_refuses="source, full-K capacity or explicit independent ordering does not admit joined raw rows",
)
def schedule_dense_row_join(
    dispatch, design, resources, storage, adapter, admission, epoch_law, transfers, *, name,
    external_buffers_disjoint, static_budget=128, timeout_ms=5000,
):
    """Consume one placed raw shared-RHS dispatch and retain the original ABI.

    One physical M tile covers all member row intervals. LHS tiles remain live
    across the counted N loop; each N tile stages a disjoint full-K RHS stripe.
    The retained reduction verifier owns numerics, completion and source cover.
    Splitting DMA rows preserves the exact local row ranges under the target's
    selected partial-row transfer contract. Configuration stays unchanged.
    """
    if external_buffers_disjoint is not True or type(admission) is not DenseRetainedReductionAdmission:
        return None
    if type(epoch_law) is not DensePanelEpochLaw or epoch_law.unknown():
        return None
    epoch_law.validate_for(adapter, admission)
    if (type(transfers) is not DenseRowTransfers
            or transfers.qualification_identity != admission.qualification_identity
            or epoch_law.qualification_identity != admission.qualification_identity):
        return None
    source = _source(dispatch, design, resources)
    if source is None or len(source.members) > admission.max_issued_readouts:
        return None
    p = source.problem
    if any(limit.local_row_alignment != 1 for limit in (transfers.lhs, transfers.rhs, transfers.output)):
        return None
    # The adapter must serialize and snapshot transfers and allow disjoint
    # subrow destinations within each original tile. Each split comes from the
    # original joined row rectangle, so its byte footprint cannot grow.
    # The full-K invariant LHS stage emits one load per source member per tile.
    if p.tiles[1] * len(source.members) > admission.max_issued_loads:
        return None
    choices = dense_retained_choices(p, resources, storage, roles=("lhs",), n_choices=(1,))
    choice = choices[0] if choices else None
    if choice is None or p.tiles[1] > admission.max_issued_compute_pairs:
        return None
    block, dtypes = choice.block, _DTYPES
    raw = emit_compact_dense(p, block, storage, adapter, name=name, dtypes=dtypes, outer_order=choice.outer_order)
    hoists = dense_retained_operand_hoists(raw, adapter, role="lhs")
    plan = make_dense_schedule_plan(
        p, resources, storage, adapter, source_identity=source.source_sha256, dtypes=dtypes, static_budget=static_budget,
        block_tiles=(block.m, block.k, block.n), outer_order=choice.outer_order, loop_transforms=hoists,
        pipeline_kind="retained_full_k", pipeline_prefetch=False,
    )
    logical = schedule_dense_panel_pipeline(
        p, resources, storage, adapter, admission, name=name, dtypes=dtypes, schedule_plan=plan,
        source_identity=source.source_sha256, external_buffers_disjoint=True,
        static_budget=static_budget, timeout_ms=timeout_ms,
    )
    physical = _bind(logical.kernel, source, adapter, transfers, static_budget=static_budget, admission=admission)
    arguments = (source.rhs, *(member.argument for member in source.members))
    row_identity = {
        "rule": "row_stack",
        "theorem": "Merlin.EqSat.orderedDotRows",
        "scope": "logical ordered dot over concatenated row slices",
        "checked_by": "original structured contraction and retained source verification",
    }
    report = dict(
        schema="merlin.dense_row_join", row_identity=row_identity, original_source_sha256=source.source_sha256,
        physical_sha256=physical.digest(), row_intervals=[asdict(member) for member in source.members],
        original_rhs_argument=source.rhs, checked_dense=logical.realization, transfer_contract=asdict(transfers),
        host_tensor_copy_bytes=0, target_execution="not_established",
    )
    report_sha256 = canonical_sha256(report)

    def validate(result):
        logical.revalidate()
        if _source(dispatch, design, resources) != source or result.argument_order != arguments:
            raise ValueError("row join source or original call ABI changed")
        if canonical_sha256(result.report) != report_sha256 or result.kernel != _bind(
            logical.kernel, source, adapter, transfers, static_budget=static_budget, admission=admission,
        ):
            raise ValueError("row join physical DMA, completion or proof changed")

    result = DenseRowJoinResult(physical, report, arguments, validate)
    result.revalidate()
    return result
