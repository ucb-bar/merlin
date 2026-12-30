from dataclasses import replace
from pathlib import Path

import pytest
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.interface.structured import signed_dot
from merlin.compiler.placement import outlined
from merlin.compiler.schedule.commands.ir import ConcretePtr, Const, concretize, instances
from merlin.compiler.target.systolic.panels.epochs import DensePanelEpochLaw, EPOCH_FLAGS
from merlin.compiler.target.systolic.panels.retained import DenseRetainedReductionAdmission
from merlin.compiler.target.systolic.shared_operands.row_join import DenseRowTransfer, DenseRowTransfers, schedule_dense_row_join
from merlin.compiler.target.common.transfers import resolve_transfer_bounds
from merlin.contracts.hardware import facts as hardware_facts
from merlin.contracts import load_design
from test_compact_dense import ADAPTER, fixture


def dispatch(design, rows, k, n):
    types = [builtin.TensorType(builtin.i8, shape) for shape in ((rows[0], k), (k, n), (rows[1], k))]
    results = [builtin.TensorType(builtin.i32, (m, n)) for m in rows]
    entry = Block(arg_types=types)
    forward = func.FuncOp("forward", (types, results), Region(entry))
    module = builtin.ModuleOp([forward])
    body = Block(arg_types=types)
    lhs0, rhs, lhs1 = body.args
    y = [signed_dot(body, lhs, rhs) for lhs in (lhs0, lhs1)]
    body.add_op(func.ReturnOp(*y))
    attrs = dict(unit=builtin.StringAttr(design.name), mapping=builtin.StringAttr("matmul"),
                 sites=builtin.ArrayAttr([builtin.StringAttr("a"), builtin.StringAttr("b")]),
                 retain=builtin.StringAttr("rhs"))
    attrs.update({key: builtin.DenseArrayBase.from_list(builtin.i64, []) for key in ("resident", "resident_results")})
    call = outlined.insert(module, entry.args, results, Region(body), attrs)
    entry.add_ops([call, func.ReturnOp(*call.results)])
    outlined.stamp(module, {design.name: design.sha256})
    outlined.verify(module, [design])
    placed, = outlined.dispatches(module)
    return placed


def case(rows=(1, 2), *, k=19, n=29):
    design = load_design(Path("examples/designs/gemmini/spec"))
    problem, resources, storage = fixture(shape=(sum(rows), k, n), tile=(16, 16, 16))
    storage = replace(storage, lhs=replace(storage.lhs, base=0, capacity=128),
                      rhs=replace(storage.rhs, base=0, capacity=128),
                      accumulator=replace(storage.accumulator, base=0, capacity=32))
    resources = replace(resources, operand_bytes=4096, accumulator_bytes=2048, max_k_blocks=problem.tiles[1])
    admitted = DenseRetainedReductionAdmission(
        ADAPTER.configuration_identity, ADAPTER.numerical_policy_identity, "independent-ordered-commit-fixture",
        max_issued_compute_pairs=4, max_issued_loads=12, pending_compute_pairs=2, pending_loads=2,
        max_issued_readouts=2, readout_configuration="ordered_snapshot_before_store_issue",
    )
    limit = DenseRowTransfer(8192, 16, 16, 1)
    identity = admitted.qualification_identity
    law = DensePanelEpochLaw(ADAPTER.configuration_identity, ADAPTER.numerical_policy_identity, identity,
                             **dict.fromkeys(EPOCH_FLAGS, True))
    facts = hardware_facts.derive(design)
    bounds = (resolve_transfer_bounds(facts, "dma", direction) for direction in ("load", "store"))
    return dispatch(design, rows, k, n), design, resources, storage, ADAPTER, admitted, law, DenseRowTransfers(identity, limit, limit, limit, *bounds)


def schedule(args):
    return schedule_dense_row_join(*args, name="joined", external_buffers_disjoint=True)


def test_joined_rows_keep_original_abi_fold_full_k_and_split_readouts():
    result = schedule(case())
    assert result.argument_order == (1, 0, 2)
    assert [(r["start"], r["end"]) for r in result.report["row_intervals"]] == [(0, 1), (1, 3)]
    assert result.report["host_tensor_copy_bytes"] == 0
    effects = [(call.instr, concretize(call, env)) for call, env in instances(result.kernel)]
    products = [fields for kind, fields in effects if kind == "compute"]
    assert len(products) == 4 and all(fields["rows"] == 3 for fields in products)
    stores = [fields for kind, fields in effects if kind == "store"]
    assert [(fields["host"], fields["rows"], fields["acc"], fields["cols"]) for fields in stores] == [
        (ConcretePtr("output0", 0), 1, 0, 16), (ConcretePtr("output1", 0), 2, 1, 16),
        (ConcretePtr("output0", 64), 1, 0, 13), (ConcretePtr("output1", 64), 2, 1, 13),
    ]
    loads = [fields for kind, fields in effects if kind == "lhs_load"]
    assert [(fields["host"], fields["rows"], fields["dst"], fields["cols"]) for fields in loads] == [
        (ConcretePtr("lhs0", 0), 1, 0, 16), (ConcretePtr("lhs1", 0), 2, 1, 16),
        (ConcretePtr("lhs0", 16), 1, 16, 3), (ConcretePtr("lhs1", 16), 2, 17, 3),
    ]
    result.revalidate()
    with pytest.raises(ValueError, match="ABI changed"):
        replace(result, argument_order=(0, 1, 2)).revalidate()


def test_same_source_declines_missing_order_and_a_smaller_resource_reservation():
    placed, design, resources, storage, adapter, admitted, law, transfers = case()
    args = (placed, design, resources, storage, adapter, admitted, law, transfers)
    assert schedule((*args[:6], replace(law, ordered_accumulator_writes=False), transfers)) is None
    assert schedule((*args[:3], replace(storage, rhs=replace(storage.rhs, capacity=31)), *args[4:])) is None
    assert schedule((*args[:5], replace(admitted, max_issued_loads=3), *args[6:])) is None
    assert schedule(case(rows=(7, 10))) is None


def test_decline_unaddressable_row_offset_and_reject_mutated_physical_command():
    args = case()
    transfers = args[-1]
    assert schedule((*args[:-1], replace(transfers, output=replace(transfers.output, local_row_alignment=2)))) is None
    with pytest.raises(ValueError, match="transfer exceeds"):
        schedule((*args[:-1], replace(transfers, output=replace(transfers.output, addressable_rows=2))))
    result = schedule(args)

    def redirect(body):
        for index, call in enumerate(body):
            if hasattr(call, "body"):
                body = (*body[:index], replace(call, body=redirect(call.body)), *body[index + 1 :])
            elif call.instr == "store":
                fields = tuple((name, replace(value, offset=Const(4)) if name == "host" else value) for name, value in call.args)
                body = (*body[:index], replace(call, args=fields), *body[index + 1 :])
        return body

    with pytest.raises(ValueError, match="DMA, completion or proof changed"):
        replace(result, kernel=replace(result.kernel, body=redirect(result.kernel.body))).revalidate()
