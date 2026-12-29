# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/shared_operands/shared_rhs.py
"""Capacity planning for a private dense product with a complete resident RHS.

The target supplies its row geometry and a disjoint LHS staging reservation.
This plan supplies no synchronization, instruction semantics or overlap claim.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.ir import Block, Region

from merlin.compiler.dialects.schedule import (
    BindOp,
    DispatchGranularity,
    DispatchGranularityAttr,
    GroupDispatchOp,
    HandleType,
    PlanOp,
)
from merlin.compiler.schedule.commands.ir import (
    DTYPE_BYTES, Call, Const, CommandSchedule, Loop, Ptr, Sum, TensorArg, Var, add, as_expr, check_integer_domain, check_structure,
)
from merlin.compiler.schedule.blocks import Load, Preload, Store
from merlin.compiler.target.systolic.dense.compact import (
    DenseLoopStorage,
    _digest,
    _edge,
    _emit_dense_tile_group,
    _emit_lhs_panel,
    _Group,
    _groups,
    _bound_effect,
    _static_calls,
)
from merlin.compiler.target.systolic.dense.plans import (
    _binding,
    _block,
    dense_schedule_text,
    make_dense_schedule_plan,
    parse_dense_schedule_plan,
    read_dense_schedule_plan,
)
from merlin.compiler.target.common.library_sources import admission_point
from merlin.compiler.target.systolic.panels.epochs import EPOCH_FLAGS, DensePanelEpochLaw
from merlin.compiler.target.systolic.panels.pipeline import (
    DRAIN, DenseRetainedReductionAdmission, complete_dense_retained_reduction,
)
from merlin.compiler.target.systolic.shared_operands.shared_lhs import _callback, _same_callback
from merlin.compiler.target.systolic.shared_operands.shared_lhs_checks import (
    _group_contract_record,
    _group_output_contracts,
)
from merlin.compiler.target.systolic.shared_operands.shared_rhs_checks import (
    DenseRHSReuseLaw,
    shared_rhs_views,
    verify_dense_shared_rhs,
)
from merlin.compiler.target.systolic.planning import DenseProblem, DenseResources, dense_blocks
from merlin.compiler.ir.pipeline_state import PassSpec, PipelineContext, PipelineSession

# ---- dense_rhs_residency -----------------------------------------------------------------------


@dataclass(frozen=True)
class DenseRhsResidency:
    m: int
    k: int
    n: int
    block: int
    rhs_base: int
    k_tiles: int
    n_tiles: int
    operand_rows: int

    @property
    def padded_k(self):
        return self.k_tiles * self.block

    @property
    def rhs_rows(self):
        return self.k_tiles * self.n_tiles * self.block


def plan_dense_rhs_residency(m, k, n, *, block, operand_rows, accumulator_rows, rhs_base, max_static_rhs_tiles=1024):
    """Plan only disjoint full-RHS storage and one complete output accumulator.

    Decline before emission if the padded matrix, bounded static preparation or
    private LHS/output tile does not fit. The caller must own the complete local
    storage epoch and retain ordinary external-buffer alias/lifetime checks.
    """
    values = (m, k, n, block, operand_rows, accumulator_rows, rhs_base, max_static_rhs_tiles)
    if any(type(value) is not int or value <= 0 for value in values):
        return None
    if rhs_base < block or rhs_base % block or accumulator_rows < block:
        return None
    kt, nt = (k + block - 1) // block, (n + block - 1) // block
    if (
        kt * nt > max_static_rhs_tiles
        or rhs_base + kt * nt * block > operand_rows
        or max(m * k, k * n, 4 * m * n) >= 1 << 63
    ):
        return None
    return DenseRhsResidency(m, k, n, block, rhs_base, kt, nt, operand_rows)


@dataclass(frozen=True)
class DenseRhsPanelPlan:
    """Full-K RHS residency with a counted N-panel loop over the original ABI."""

    k: int
    n: int
    panel_columns: int
    rhs_local_rows: int
    rhs_source_row_bytes: int
    output_source_row_bytes: int

    def __post_init__(self):
        values = (self.k, self.n, self.panel_columns, self.rhs_local_rows,
                  self.rhs_source_row_bytes, self.output_source_row_bytes)
        if any(type(value) is not int or value <= 0 for value in values) or self.panel_columns > self.n:
            raise ValueError("shared RHS panels require valid positive geometry and original row pitches")

    def intervals(self) -> Iterator[tuple[int, int]]:
        """Each logical output column belongs to exactly one half-open interval."""
        for start in range(0, self.n, self.panel_columns):
            yield start, min(start + self.panel_columns, self.n)


def _same_rhs(problems):
    first = problems[0]
    fields = ("k", "n", "tile_m", "tile_k", "tile_n", "lhs_bytes", "rhs_bytes", "accumulator_bytes")
    signature = tuple(getattr(first, name) for name in fields)
    return not any(p.bias or tuple(getattr(p, name) for name in fields) != signature for p in problems)


def plan_dense_shared_rhs_panels(problems, resources, storages, adapter, *, retention_law, panel_tile_limit):
    """Propose full-K residency for bounded contiguous N panels.

    Peak occupancy covers the shared weight panel plus the largest simultaneous
    private LHS block. Each member finishes that panel before the weights may be
    replaced. The proposal keeps the full original host RHS and raw
    accumulator-width output pitches. A consumer checks actual address and
    completion effects, including each member's complete output cover.
    """
    if (
        type(resources) is not DenseResources
        or type(problems) is not tuple
        or not 2 <= len(problems) <= resources.candidate_budget
        or any(type(p) is not DenseProblem for p in problems)
        or type(storages) is not tuple
        or len(storages) != len(problems)
        or any(type(s) is not DenseLoopStorage for s in storages)
        or type(panel_tile_limit) is not int
        or panel_tile_limit <= 0
    ):
        raise ValueError("shared RHS panel planning requires bounded typed member and panel choices")
    if not _same_rhs(problems) or type(retention_law) is not DenseRHSReuseLaw or not retention_law.admits(adapter):
        return None
    if not adapter.synchronous_completion or not adapter.exact_accumulator_continuation:
        return None
    if any(storage.accumulator is None for storage in storages):
        return None
    maximum = shared_rhs_views(problems, storages, adapter)
    first = problems[0]
    _, kt, nt = first.tiles
    if kt > resources.max_k_blocks or any(
        max(p.m * p.k * p.lhs_bytes, p.k * p.n * p.rhs_bytes, p.m * p.n * p.accumulator_bytes) > maximum
        for p in problems
    ):
        return None
    rhs = storages[0].rhs
    rows_per_tile_column = kt * first.tile_k
    panel_tiles = min(nt, panel_tile_limit, rhs.capacity // rows_per_tile_column)
    minimum = replace(resources, max_m_blocks=1, max_n_blocks=1)
    for problem, storage in zip(problems, storages, strict=True):
        blocks = dense_blocks(problem, minimum, k_choices=(kt,))
        if not blocks or not storage.admits(problem, blocks[0], resources):
            return None
        lhs_bytes = kt * problem.tile_m * storage.lhs.unit_bytes
        panel_tiles = min(panel_tiles, (resources.operand_bytes - lhs_bytes) // (rows_per_tile_column * rhs.unit_bytes))
    if panel_tiles < 1:
        return None
    return DenseRhsPanelPlan(
        first.k, first.n, min(first.n, panel_tiles * first.tile_n), panel_tiles * rows_per_tile_column,
        first.n * first.rhs_bytes, first.n * first.accumulator_bytes,
    )


# ---- shared_rhs_schedule_ir --------------------------------------------------------------------
# Compose existing executable dense decisions into a source-bound RHS group.
#
# No new scheduling language: each member uses the ordinary dense consumer and
# the final group_dispatch binds precisely those payloads into one retained epoch.
# The consumer checks every operation; unsupported decisions are never ignored.


def _group(
    problems, resources, storages, adapter, *, source_identity, context_identity, dtypes, static_budget, output_readouts
):
    common = BindOp.create(
        properties={"target": StringAttr(f"shared_rhs:{source_identity}:{context_identity}")},
        result_types=[HandleType()],
    )
    members = [
        BindOp.create(
            properties={
                "target": StringAttr(
                    _binding(
                        p,
                        resources,
                        s,
                        adapter,
                        source_identity=source_identity,
                        dtypes=dtypes,
                        static_budget=static_budget,
                        output_readout=r,
                    )
                )
            },
            result_types=[HandleType()],
        )
        for p, s, r in zip(problems, storages, output_readouts, strict=True)
    ]
    dispatch = GroupDispatchOp.create(
        operands=[common.handle, *(m.handle for m in members)],
        properties={"granularity": DispatchGranularityAttr(DispatchGranularity.FUSED_REGION)},
    )
    return PlanOp.create(
        properties={"sym_name": StringAttr("shared_rhs")}, regions=[Region(Block([common, *members, dispatch]))]
    )


def make_shared_rhs_schedule_plan(
    problems,
    resources,
    storages,
    adapter,
    *,
    source_identity,
    context_identity,
    dtypes,
    static_budget,
    block_tiles,
    output_readouts=None,
    asynchronous=False,
):
    """Propose ordinary member block/epoch decisions and one checked grouping."""
    readouts = (None,) * len(problems) if output_readouts is None else output_readouts
    plans = []
    for i, (p, s, tiles, readout) in enumerate(zip(problems, storages, block_tiles, readouts, strict=True)):
        member = make_dense_schedule_plan(
            p,
            resources,
            s,
            adapter,
            source_identity=source_identity,
            dtypes=dtypes,
            static_budget=static_budget,
            block_tiles=tiles,
            name=f"member{i}",
            output_readout=readout,
            pipeline_prefetch=False if asynchronous else None,
            pipeline_kind="retained_full_k" if asynchronous else None,
        )
        plans.append(member.body.block.first_op.clone())
    plans.append(
        _group(
            problems,
            resources,
            storages,
            adapter,
            source_identity=source_identity,
            context_identity=context_identity,
            dtypes=dtypes,
            static_budget=static_budget,
            output_readouts=readouts,
        )
    )
    module = ModuleOp(plans)
    module.verify()
    return module


def read_shared_rhs_schedule_plan(
    plan,
    problems,
    resources,
    storages,
    adapter,
    *,
    source_identity,
    context_identity,
    dtypes,
    static_budget,
    output_readouts=None,
    asynchronous=False,
):
    """Consume all member decisions; reject changed grouping, context or epochs."""
    if isinstance(plan, str):
        plan = parse_dense_schedule_plan(plan)
    if type(plan) is not ModuleOp:
        raise ValueError("shared RHS schedule requires a builtin.module")
    plan = plan.clone()
    plan.verify()
    ops = tuple(plan.body.block.ops)
    if plan.attributes or plan.properties or len(ops) != len(problems) + 1:
        raise ValueError("shared RHS schedule must retain every member and its group dispatch")
    readouts = (None,) * len(problems) if output_readouts is None else output_readouts
    expected = _group(
        problems,
        resources,
        storages,
        adapter,
        source_identity=source_identity,
        context_identity=context_identity,
        dtypes=dtypes,
        static_budget=static_budget,
        output_readouts=readouts,
    )
    if dense_schedule_text(ModuleOp([ops[-1].clone()])) != dense_schedule_text(ModuleOp([expected])):
        raise ValueError("shared RHS source/member/group binding changed")
    decisions = tuple(
        read_dense_schedule_plan(
            ModuleOp([op.clone()]),
            p,
            resources,
            s,
            adapter,
            source_identity=source_identity,
            dtypes=dtypes,
            static_budget=static_budget,
            output_readout=r,
        )
        for op, p, s, r in zip(ops[:-1], problems, storages, readouts, strict=True)
    )
    for d in decisions:
        if (
            d.outer_order != ("m", "n")
            or d.loop_transforms
            or d.pipeline_kind != ("retained_full_k" if asynchronous else None)
            or d.pipeline_prefetch != (False if asynchronous else None)
            or d.pipeline_issue_order is not None
            or d.pipeline_window_offsets is not None
        ):
            raise ValueError("shared RHS consumer cannot ignore unsupported member scheduling requests")
    return decisions


# ---- dense_shared_rhs --------------------------------------------------------------------------
# Checked shared-RHS/full-K member schedules using existing dense libraries.
#
# This is a conditional composition, not a latency policy. Selection is explicit;
# unknown epoch laws preserve per-effect drains. Target encoders, selected facts,
# source grouping and independent execution qualification remain caller-owned.


def _emit(problems, blocks, storages, encode_member, name, dtypes, readouts):
    serial = 0

    def variable(prefix):
        nonlocal serial
        serial += 1
        return prefix + str(serial)

    def nest(extents, action):
        names = tuple(variable("tile") for _ in extents)
        body = tuple(action(*(Var(v) for v in names)))
        for var, extent in reversed(tuple(zip(names, extents, strict=True))):
            body = (Loop(var, extent, body),)
        return body

    p = problems[0]
    kg, ng = _Group(None, 1, Const(0), p.tiles[1], True), _Group(None, 1, Const(0), p.tiles[2], True)

    def rhs(k, n):
        return (
            encode_member(
                None,
                Load(
                    "weight",
                    (k, n),
                    k * p.tile_k,
                    n * p.tile_n,
                    _edge(kg, k, p.k, p.tile_k),
                    _edge(ng, n, p.n, p.tile_n),
                    storages[0].rhs.base + (k * p.tiles[2] + n) * p.tile_k,
                    1,
                ),
            ),
        )

    sections = [nest((p.tiles[1], p.tiles[2]), rhs)]
    for member, (p, b, s, r) in enumerate(zip(problems, blocks, storages, readouts, strict=True)):
        body = []

        def call(op):
            if type(op) is Preload:
                k, n = op.weight_block
                op = replace(op, weight_row=s.rhs.base + (k * p.tiles[2] + n) * p.tile_k)
            return encode_member(member, op)

        # Existing emitter supplies source order, clipped tails and exact readout.
        # Its per-panel RHS loads are suppressed only here; the global prefix is
        # preserved in every independent source proof below.
        def without_rhs(items):
            kept = []
            for item in items:
                if type(item) is Loop:
                    nested = without_rhs(item.body)
                    if nested:
                        kept.append(replace(item, body=nested))
                elif item is not None:
                    kept.append(item)
            return tuple(kept)

        def member_call(op):
            return None if type(op) is Load and op.role == "weight" else call(op)

        for mg in _groups(p.tiles[0], b.m, variable("outer_m")):
            inner = list(_emit_lhs_panel(p, b, s, call, nest, mg, _Group(None, 1, Const(0), p.tiles[1], True)))
            for ng in _groups(p.tiles[2], b.n, variable("outer_n")):
                emitted = without_rhs(
                    _emit_dense_tile_group(
                        p,
                        b,
                        s,
                        member_call,
                        variable,
                        nest,
                        mg,
                        ng,
                        include_lhs=False,
                        output_readout=r,
                    )
                )
                inner.extend((Loop(ng.var, ng.trips, emitted),) if ng.var else emitted)
            body.extend((Loop(mg.var, mg.trips, tuple(inner)),) if mg.var else inner)
        sections.append(tuple(body))
    return CommandSchedule(
        name,
        (
            TensorArg("rhs", (problems[0].k, problems[0].n), dtypes[1], "read"),
            *(TensorArg(f"lhs{i}", (p.m, p.k), dtypes[0], "read") for i, p in enumerate(problems)),
            *(
                TensorArg(
                    f"output{i}", (p.m, p.n), dtypes[2] if readouts[i] is None else readouts[i].output_dtype, "write"
                )
                for i, p in enumerate(problems)
            ),
        ),
        tuple(Loop(f"shared_rhs_section_{i}", 1, body) for i, body in enumerate(sections)),
    )


def _complete(kernel, problems, blocks, resources, storages, adapter, project_member, asynchronous):
    serial = 0

    def synchronous(body):
        result = []
        for item in body:
            if type(item) is Loop:
                result.append(replace(item, body=synchronous(item.body)))
            else:
                result.append(item)
                if type(project_member(item)[1]) is not Preload:
                    result.append(Call(DRAIN, ()))
        return tuple(result)

    def rename_epochs(body):
        nonlocal serial
        result = []
        for item in body:
            if type(item) is Loop:
                var = item.var
                if var.startswith("dense_retained_epoch_"):
                    serial += 1
                    var = f"shared_rhs_completed_epoch_{serial}"
                result.append(replace(item, var=var, body=rename_epochs(item.body)))
            else:
                result.append(item)
        return tuple(result)

    sections = []
    projected = replace(adapter, project=lambda call: project_member(call)[1])
    for i, section in enumerate(kernel.body):
        member = max(0, i - 1)
        if asynchronous:
            completed = complete_dense_retained_reduction(
                replace(kernel, body=section.body),
                problems[member],
                blocks[member],
                resources,
                storages[member],
                projected,
            ).body
        else:
            completed = synchronous(section.body)
        sections.append(replace(section, body=rename_epochs(completed)))
    return replace(kernel, body=tuple(sections))


@dataclass(frozen=True)
class DenseSharedRHSResult:
    kernel: CommandSchedule
    blocks: tuple
    realization: dict
    plan_text: str
    checked_emission: object
    _guard: object

    def revalidate(self):
        self._guard(self)

    def emit_index_program(self, control, lower_effect, *, complete_epoch, tensors):
        """Lower checked scalar operands and each verified source pointer.

        ``tensors`` binds every kernel tensor argument to the control's base;
        a pointer reaches ``lower_effect`` as that base plus its byte offset.
        Actual member, source rows/columns and all physical indices survive.
        """
        from merlin.compiler.schedule.commands.counted_loops import emit_index_effect_program

        self.revalidate()
        receipt = emit_index_effect_program(
            self.kernel,
            control,
            lower_effect,
            complete_epoch=complete_epoch,
            completion_instruction=DRAIN,
            tensors=tensors,
        )
        self.revalidate()
        return {**receipt, "checked_kernel_sha256": self.kernel.digest()}


def _panel_transfer(member, operation, problem):
    if type(operation) is Load and operation.role == "weight":
        return "rhs", problem.rhs_bytes
    if type(operation) is Store and operation.readout is None:
        return f"output{member}", problem.accumulator_bytes
    return None


def _panel_call(call, projected, local, full, offset):
    """Validate the emitted full-stride pointer and derive the panel proof view."""
    member, operation = projected
    transfer = _panel_transfer(member, operation, full)
    if transfer is None:
        return call, operation
    tensor, width = transfer
    expected = Ptr(tensor, (as_expr(operation.dram_row) * full.n + operation.dram_col) * width)
    pointers = [value for _, value in call.args if type(value) is Ptr]
    if pointers != [expected]:
        raise ValueError("shared RHS panel call does not address its full-stride host buffer")
    column = as_expr(operation.dram_col)
    if type(offset) is Const:
        local_column = column + offset * -1
    else:
        terms = list(column.terms) if type(column) is Sum else [column]
        if terms.count(offset) != 1:
            raise ValueError("shared RHS panel call lost its original counted column offset")
        terms.remove(offset)
        local_column = add(*terms)
    operation = replace(operation, dram_col=local_column)
    local_ptr = Ptr(tensor, (as_expr(operation.dram_row) * local.n + operation.dram_col) * width)
    args = []
    for key, value in call.args:
        if value == expected:
            value = local_ptr
        elif type(offset) is not Const and value == column:
            value = local_column
        args.append((key, value))
    return replace(call, args=tuple(args)), operation


def _panel_body(body, project_member, local, full, offset, operations):
    result = []
    for stmt in body:
        if type(stmt) is Loop:
            result.append(replace(stmt, body=_panel_body(stmt.body, project_member, local, full, offset, operations)))
        elif stmt == Call(DRAIN, ()):
            result.append(stmt)
        else:
            member, operation = project_member(stmt)
            proof, operation = _panel_call(stmt, (member, operation), local, full, offset)
            operations[id(proof)] = (member, operation)
            result.append(proof)
    return tuple(result)


def _lift_panel_body(body, lift):
    return tuple(
        replace(op, body=_lift_panel_body(op.body, lift)) if type(op) is Loop
        else op if op == Call(DRAIN, ()) else lift[id(op)]
        for op in body
    )


@admission_point(
    "merlin.compiler.target.systolic.shared_operands.shared_rhs.schedule_dense_shared_rhs_panels",
    fallback_route="caller-selected original route; the consumer emits no segmented RHS schedule",
    none_refuses="no full-K RHS panel or its checked counted emission fits the declared resources and budgets",
)
def schedule_dense_shared_rhs_panels(
    problems, resources, storages, adapter, *, encode_member, project_member, source_identity, name, dtypes,
    static_budget, external_buffers_disjoint, retention_law, panel_tile_limit, verification_timeout_ms=5000,
    epoch_admission=None, epoch_law=None,
):
    """Emit full-K shared RHS N panels with a counted loop and a separate tail.

    Supply bounded integer products with the same RHS, disjoint strided ABI
    buffers, declared storage, a retention law, and target encoder and
    projection callbacks. This strategy preserves raw accumulator-width outputs.
    Counted repetition uses one verified loop body for all full panels and one
    body for a partial tail. The target renderer must preserve the counted loop.

    The schedule restages each member's LHS in each panel. Completion is
    synchronous unless an independently qualified epoch law is selected.
    """
    if (
        type(source_identity) is not str
        or len(source_identity) != 64
        or any(c not in "0123456789abcdef" for c in source_identity)
        or type(dtypes) is not tuple
        or len(dtypes) != 3
        or external_buffers_disjoint is not True
        or type(static_budget) is not int
        or static_budget <= 0
        or type(verification_timeout_ms) is not int
        or verification_timeout_ms <= 0
    ):
        raise ValueError("shared RHS panels require source, alias, dtype and budget premises")
    plan = plan_dense_shared_rhs_panels(
        problems, resources, storages, adapter, retention_law=retention_law, panel_tile_limit=panel_tile_limit,
    )
    if plan is None:
        return None
    first = problems[0]
    if not first.tile_m == first.tile_k == first.tile_n:
        return None
    if not all(isinstance(dtype, str) and dtype.startswith("i") for dtype in dtypes):
        return None
    if tuple(DTYPE_BYTES.get(dtype) for dtype in dtypes) != (first.lhs_bytes, first.rhs_bytes, first.accumulator_bytes):
        raise ValueError("shared RHS panel dtypes disagree with the original source widths")
    if epoch_law is not None and type(epoch_law) is not DensePanelEpochLaw:
        raise ValueError("shared RHS panel epochs require the original selected DensePanelEpochLaw")
    if epoch_admission is not None and type(epoch_admission) is not DenseRetainedReductionAdmission:
        raise ValueError("shared RHS panel epochs need selected retained reduction admission")
    unknown = tuple(EPOCH_FLAGS) if epoch_law is None else epoch_law.unknown()
    asynchronous = epoch_admission is not None and not unknown
    if asynchronous:
        epoch_law.validate_for(adapter, epoch_admission)
    callbacks = (encode_member, project_member, adapter.encode, adapter.project)
    callback_pins = tuple(map(_callback, callbacks))
    checked_sources = tuple(dict.fromkeys((Path(__file__).resolve(), *(pin[3] for pin in callback_pins))))
    from merlin.compiler.target.common.library_sources import shared_library_sources

    def source_stamp():
        return _digest((shared_library_sources(), [sha256(path.read_bytes()).hexdigest() for path in checked_sources]))

    source_hash = source_stamp()
    full_count, tail = divmod(plan.n, plan.panel_columns)
    # No iteration over the logical N size during construction or certification.
    domains = ((plan.panel_columns, full_count, Var("rhs_panel") * plan.panel_columns),)
    if tail:
        domains += ((tail, 1, Const(full_count * plan.panel_columns)),)
    readouts = (None,) * len(problems)
    blocks_for_parts, proofs, receipts, sections = [], [], [], []
    for index, (columns, repeats, offset) in enumerate(domains):
        local = tuple(replace(problem, n=columns) for problem in problems)
        blocks = tuple(_block(p, resources, s, (1, p.tiles[1], 1)) for p, s in zip(local, storages, strict=True))

        def encode(member, op):
            if _panel_transfer(member, op, first) is not None:
                # The block identity is local to each panel. The original
                # global column is expressed in the external pointer.
                op = replace(op, dram_col=as_expr(op.dram_col) + offset)
            return encode_member(member, op)

        part = _emit(local, blocks, storages, encode, name, dtypes, readouts)
        operations = {}
        proof_body = _panel_body(part.body, project_member, local[0], first, offset, operations)
        original_calls = dict(zip((id(op) for op in _static_calls(proof_body)), _static_calls(part.body), strict=True))

        def project_proof(call):
            return _bound_effect(operations, call)

        # Derive completion groups on the panel-local proof, then restore
        # every original full-ABI instruction operand before emission.
        proof = _complete(replace(part, body=proof_body), local, blocks, resources, storages, adapter,
                          project_proof, asynchronous)
        part = replace(part, body=_lift_panel_body(proof.body, original_calls))
        sections.append(Loop("rhs_panel" if index == 0 else "rhs_tail", repeats, part.body))
        if sum(1 for _ in _static_calls(sections)) > static_budget:
            return None
        report = verify_dense_shared_rhs(
            proof, local, blocks, resources, storages, adapter,
            project_member=project_proof,
            retention_law=retention_law, dtypes=dtypes, static_budget=static_budget,
            external_buffers_disjoint=external_buffers_disjoint, timeout_ms=verification_timeout_ms,
            epoch_admission=epoch_admission, epoch_law=epoch_law,
        )
        receipts.append({"columns": columns, "iterations": repeats, "proof_sha256": proof.digest(), "proof": report})
        blocks_for_parts.append(blocks)
        proofs.append(proof.digest())

    args = (
        TensorArg("rhs", (first.k, first.n), dtypes[1], "read"),
        *(TensorArg(f"lhs{i}", (p.m, p.k), dtypes[0], "read") for i, p in enumerate(problems)),
        *(TensorArg(f"output{i}", (p.m, p.n), dtypes[2], "write") for i, p in enumerate(problems)),
    )
    kernel = CommandSchedule(name, args, tuple(sections))
    if check_structure(kernel):
        raise ValueError("shared RHS panel composition has invalid full-ABI kernel structure")
    check_integer_domain(kernel, adapter.index_bits)
    expected_weights = first.k * first.n * first.rhs_bytes
    actual_weights = sum(row["iterations"] * row["proof"]["requested_rhs_bytes"] for row in receipts)
    if actual_weights != expected_weights:
        raise ValueError("shared RHS panel phases did not cover each weight exactly once")
    realization = {
        "scope": "full-K disjoint N panels",
        "original_source_sha256": source_identity,
        "kernel_sha256": kernel.digest(),
        "implementation_sha256": source_hash,
        "target_execution": "not_established",
        "unknown_epoch_premises": unknown,
        "requested_rhs_bytes": actual_weights,
        "dynamic_epoch_drains": sum(row["iterations"] * row["proof"]["dynamic_epoch_drains"] for row in receipts),
        "column_cover": asdict(plan),
        "parts": receipts,
    }
    saved_blocks = tuple(blocks_for_parts)
    saved_proofs = tuple(proofs)
    custody = _digest(realization)

    def guard(result):
        if (
            result.kernel.digest() != kernel.digest()
            or result.blocks != saved_blocks
            or result.checked_emission != saved_proofs
            or _digest(result.realization) != custody
            or not all(_same_callback(fn, pin) for fn, pin in zip(callbacks, callback_pins, strict=True))
            or source_stamp() != source_hash
        ):
            raise ValueError("checked RHS panel emission changed; replan")

    result = DenseSharedRHSResult(kernel, saved_blocks, realization, "", saved_proofs, guard)
    result.revalidate()
    return result


@admission_point(
    "merlin.compiler.target.systolic.shared_operands.shared_rhs.schedule_dense_shared_rhs",
    fallback_route="caller-selected original route; this consumer emits nothing on refusal",
    none_refuses="no shared-RHS plan admitted for this group, block or capacity (returned None)",
)
def schedule_dense_shared_rhs(
    problems,
    resources,
    storages,
    adapter,
    *,
    encode_member,
    project_member,
    source_identity,
    name,
    dtypes,
    static_budget,
    external_buffers_disjoint,
    retention_law,
    epoch_admission=None,
    epoch_law=None,
    schedule_plan=None,
    block_tiles=None,
    output_readouts=None,
    readout_qualification_identities=None,
    selected_contracts=None,
    verification_timeout_ms=5000,
    max_members=128,
):
    """Compose existing block, retention and epoch libraries, then check effects.

    This first binding admits zero-seeded, square primitive tiles and a complete
    common RHS. Unsupported capacity returns None for the original route. It
    makes no performance preference or independent target qualification claim.
    """
    if (
        type(problems) is not tuple
        or type(max_members) is not int
        or not 2 <= len(problems) <= max_members <= 128
        or any(type(p) is not DenseProblem for p in problems)
        or type(resources) is not DenseResources
        or type(static_budget) is not int
        or static_budget <= 0
        or type(verification_timeout_ms) is not int
        or verification_timeout_ms <= 0
        or type(dtypes) is not tuple
        or len(dtypes) != 3
    ):
        raise ValueError("shared RHS requires a bounded typed source group/resources/dtypes")
    if type(retention_law) is not DenseRHSReuseLaw or not retention_law.admits(adapter):
        return None
    first = problems[0]
    if (
        not _same_rhs(problems)
        or not first.tile_m == first.tile_k == first.tile_n
    ):
        return None
    shared_rhs_views(problems, storages, adapter)
    contracts, readouts, qualifications = _group_output_contracts(
        len(problems),
        selected_contracts,
        output_readouts,
        readout_qualification_identities,
        require_selected=False,
    )
    if epoch_law is not None and type(epoch_law) is not DensePanelEpochLaw:
        raise ValueError("shared RHS epochs require the existing selected DensePanelEpochLaw")
    unknown = tuple(EPOCH_FLAGS) if epoch_law is None else epoch_law.unknown()
    asynchronous = epoch_admission is not None and not unknown
    if asynchronous:
        epoch_law.validate_for(adapter, epoch_admission)
    rhs_rows = first.tiles[1] * first.tiles[2] * first.tile_k
    rhs = storages[0].rhs
    if (
        plan_dense_rhs_residency(
            first.m,
            first.k,
            first.n,
            block=first.tile_k,
            rhs_base=rhs.base,
            operand_rows=rhs.base + rhs.capacity,
            accumulator_rows=storages[0].accumulator.capacity,
            max_static_rhs_tiles=first.tiles[1] * first.tiles[2],
        )
        is None
    ):
        return None
    choices = []
    for p, s in zip(problems, storages, strict=True):
        candidates = [
            b
            for b in dense_blocks(p, resources, k_limit=lambda m, n: s.k_limit(p, resources, m, n))
            if b.k == p.tiles[1]
            and s.admits(p, b, resources)
            and b.m * b.k * p.tile_m * s.lhs.unit_bytes + rhs_rows * rhs.unit_bytes <= resources.operand_bytes
        ]
        if not candidates:
            return None
        # Deterministic bounded proposal; empirical policy chooses among plans.
        choices.append(max(candidates, key=lambda b: (b.m * b.n, b.n, b.m)))
    if block_tiles is None:
        block_tiles = tuple((b.m, b.k, b.n) for b in choices)

    def context():
        return _digest(
            (
                tuple(asdict(p) for p in problems),
                asdict(resources),
                tuple(asdict(s) for s in storages),
                source_identity,
                dtypes,
                static_budget,
                external_buffers_disjoint,
                retention_law.record(),
                None if epoch_law is None else asdict(epoch_law),
                None if epoch_admission is None else asdict(epoch_admission),
                tuple(None if r is None else asdict(r) for r in readouts),
                qualifications,
                _group_contract_record(selected_contracts),
                adapter.configuration_identity,
                adapter.numerical_policy_identity,
                adapter.qualification_identity,
                adapter.synchronous_completion,
                adapter.exact_accumulator_continuation,
                adapter.index_bits,
            )
        )

    original = context()
    if schedule_plan is None:
        schedule_plan = make_shared_rhs_schedule_plan(
            problems,
            resources,
            storages,
            adapter,
            source_identity=source_identity,
            context_identity=original,
            dtypes=dtypes,
            static_budget=static_budget,
            block_tiles=block_tiles,
            output_readouts=readouts,
            asynchronous=asynchronous,
        )
    decisions = read_shared_rhs_schedule_plan(
        schedule_plan,
        problems,
        resources,
        storages,
        adapter,
        source_identity=source_identity,
        context_identity=original,
        dtypes=dtypes,
        static_budget=static_budget,
        output_readouts=readouts,
        asynchronous=asynchronous,
    )
    blocks = tuple(d.block for d in decisions)
    if any(d.storage != s for d, s in zip(decisions, storages, strict=True)):
        raise ValueError("shared RHS schedule may not silently reassign original shared/private windows")
    if any(b.k != p.tiles[1] for b, p in zip(blocks, problems, strict=True)):
        return None
    import importlib

    from merlin.compiler.target.common.library_sources import library_modules

    callbacks = tuple(_callback(f) for f in (encode_member, project_member, adapter.encode, adapter.project))
    paths = tuple(
        dict.fromkeys(
            (
                Path(__file__).resolve(),
                *(c[3] for c in callbacks),
                *(Path(importlib.import_module(m).__file__).resolve() for m in library_modules()),
            )
        )
    )
    pins = tuple(sha256(p.read_bytes()).hexdigest() for p in paths)

    def fresh():
        if (
            context() != original
            or pins != tuple(sha256(p.read_bytes()).hexdigest() for p in paths)
            or any(
                not _same_callback(f, c)
                for f, c in zip(
                    (encode_member, project_member, adapter.encode, adapter.project), callbacks, strict=True
                )
            )
        ):
            raise ValueError("shared RHS original inputs, implementation or callbacks changed; replan")
        for c in contracts:
            if c is not None:
                c.revalidate()

    fresh()
    kernel = _complete(
        _emit(problems, blocks, storages, encode_member, name, dtypes, readouts),
        problems,
        blocks,
        resources,
        storages,
        adapter,
        project_member,
        asynchronous,
    )
    state = {"kernel": kernel}
    session = PipelineSession(
        state,
        context=PipelineContext(
            hardware=adapter.configuration_identity,
            numerical_policy=adapter.numerical_policy_identity,
            resources=_digest((asdict(resources), tuple(asdict(s) for s in storages))),
            execution=original,
            library=_digest(pins),
        ),
        ir_level="shared_rhs",
        max_repairs=0,
        fingerprint=lambda current: current["kernel"].digest(),
        verify_ir=lambda current: (
            (_ for _ in ()).throw(ValueError("invalid shared RHS structure"))
            if check_structure(current["kernel"])
            else None
        ),
    )
    spec = PassSpec("shared_rhs_epochs", 0, produces=("checked_emission",), mutates_ir=False, ir_level="shared_rhs")

    def check(current):
        fresh()
        report = verify_dense_shared_rhs(
            current["kernel"],
            problems,
            blocks,
            resources,
            storages,
            adapter,
            project_member=project_member,
            retention_law=retention_law,
            dtypes=dtypes,
            static_budget=static_budget,
            external_buffers_disjoint=external_buffers_disjoint,
            epoch_admission=epoch_admission,
            epoch_law=epoch_law,
            output_readouts=readouts,
            readout_qualification_identities=qualifications,
            selected_contracts=selected_contracts,
            timeout_ms=verification_timeout_ms,
        )
        fresh()
        return report

    session.run(spec, lambda: {"checked_emission": check(state)})
    report = session.analysis("checked_emission")
    text = dense_schedule_text(schedule_plan) if not isinstance(schedule_plan, str) else schedule_plan
    digest = kernel.digest()
    realization = {
        **report,
        "source_sha256": source_identity,
        "kernel_sha256": digest,
        "schedule_sha256": sha256(text.encode()).hexdigest(),
        "schedule_consumed": True,
        "unknown_epoch_premises": unknown,
        "machine_emission": "not_established",
        "readout_qualification_identities": qualifications,
        "original_source_binding": "caller_obligation",
        "pipeline": {"passes": [asdict(record) for record in session.records]},
    }
    stamp = session.stamp()
    checked = _digest((tuple(asdict(b) for b in blocks), realization))

    def guard(result):
        fresh()
        if (
            result.kernel.digest() != digest
            or result.plan_text != text
            or result.checked_emission != stamp
            or _digest((tuple(asdict(b) for b in result.blocks), result.realization)) != checked
        ):
            raise ValueError("checked shared RHS program or schedule changed; recheck")

    return DenseSharedRHSResult(kernel, blocks, realization, text, stamp, guard)
