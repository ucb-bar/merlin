# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_dense_pointer_contracts.py
"""Declared pointer transport; these tests issue no implementation qualification."""

from dataclasses import replace

import pytest

from tests.assertions import raises
from test_selected_dense_contracts import inputs

from merlin.compiler.schedule.blocks import Compute, Load, Store
from merlin.compiler.target.systolic.dense.contracts import DenseSchedulingUnavailable
from merlin.compiler.schedule.kernel_ir.ir import Const, Ptr


def bound(model):
    selected, problem, storage, adapter = model
    _, effective = selected.dense.bind(
        problem,
        storage,
        adapter,
        dtypes=selected.dense.dtypes,
        hardware=selected.hardware_identity,
        policy=selected.numerical_policy,
    )
    return effective


def test_pointer_binding_uses_current_problem_not_shape_heuristics(tmp_path):
    model = inputs(tmp_path)
    adapter = bound(model)
    operations = [Load("lhs", (0, 0), 1, 2, 2, 3, 0, 1), Load("weight", (0, 0), 1, 2, 3, 4, 0, 1), Store(1, 2, 2, 3, 0)]
    expected = [Ptr("lhs", Const(16)), Ptr("rhs", Const(15)), Ptr("output", Const(60))]
    for operation, pointer in zip(operations, expected, strict=True):
        actual = adapter.encode(operation)
        assert dict(actual.args)["buffer"] == pointer
        assert adapter.project(actual) == model[3].project(model[3].encode(operation))
    other = bound((model[0], replace(model[1], n=17), model[2], model[3]))
    assert dict(other.encode(operations[1]).args)["buffer"] == Ptr("rhs", Const(19))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda f, s, d: d.pop("external_pointer_arguments"),
        lambda f, s, d: d["external_pointer_arguments"]["rhs_load"].update(space="input_lhs"),
        lambda f, s, d: s["isa"]["instructions"][1]["operands"][-1]["type"].update(space="input_lhs"),
        lambda f, s, d: s["isa"]["instructions"][1]["operands"][-1]["type"].update(
            kind="integer", signed=True, space=None
        ),
        lambda f, s, d: d.pop("logical_pointer_abi"),
        lambda f, s, d: d.update(schema="merlin.dense_contract"),
        lambda f, s, d: d["external_pointer_arguments"].update(compute=dict(argument="buffer", space="input_lhs")),
    ],
)
def test_malformed_or_missing_pointer_declarations_refuse(tmp_path, mutation):
    with pytest.raises(ValueError):
        inputs(tmp_path, mutate=mutation)


@pytest.mark.parametrize(
    "field,value",
    [("layout", "unknown"), ("completion", "asynchronous"), ("bounds", "unchecked"), ("access", ["read_only"] * 3)],
)
def test_unknown_logical_transport_is_not_qualified(tmp_path, field, value):
    with raises(DenseSchedulingUnavailable, contains="logical pointer ABI"):
        inputs(tmp_path, mutate=lambda f, s, d: d["logical_pointer_abi"].update({field: value}))


def test_actual_wrong_hidden_or_duplicate_pointer_refuses(tmp_path):
    adapter = bound(inputs(tmp_path))
    operation = Load("weight", (0, 0), 1, 2, 3, 4, 0, 1)
    actual = adapter.encode(operation)
    for pointer in (Ptr("lhs", Const(15)), Ptr("rhs", Const(-1)), Ptr("rhs", Const(16))):
        bad = replace(actual, args=tuple((k, pointer if k == "buffer" else v) for k, v in actual.args))
        with raises(ValueError, contains="actual external pointer"):
            adapter.project(bad)
    bad = replace(actual, args=tuple((k, Ptr("rhs", Const(0)) if k == "a" else v) for k, v in actual.args))
    with raises(ValueError, contains="undeclared external pointer"):
        adapter.project(bad)
    with raises(ValueError, contains="operand"):
        adapter.project(replace(actual, args=(*actual.args, ("buffer", dict(actual.args)["buffer"]))))
    original = adapter.encode
    poisoned = replace(
        inputs(tmp_path)[3],
        encode=lambda op: replace(
            original(op), args=tuple((k, Ptr("output", Const(0)) if k == "buffer" else v) for k, v in original(op).args)
        ),
    )
    model = inputs(tmp_path)
    with raises(ValueError, contains="encoded external pointer"):
        bound((*model[:3], poisoned)).encode(operation)


def test_readout_requires_complete_source_declaration(tmp_path):
    with raises(ValueError, contains="integer output readout"):
        inputs(tmp_path, mutate=lambda f, s, d: d.update(output_readout={}))


def test_compute_encoding_carries_no_external_pointer(tmp_path):
    adapter = bound(inputs(tmp_path))
    operation = Compute(0, (1, 2), 2, 3, True)
    assert not any(type(v) is Ptr for _, v in adapter.encode(operation).args)


def test_pointer_binding_is_consumed_by_existing_single_schedule(tmp_path):
    from test_selected_dense_contracts import schedule

    from merlin.compiler.target.systolic.dense.compact import _static_calls

    result = schedule(inputs(tmp_path))
    assert result is not None
    calls = tuple(_static_calls(result.kernel.body))
    assert all(
        any(type(v) is Ptr for _, v in call.args)
        for call in calls
        if call.instr in ("lhs_load", "weight_load", "store")
    )


def test_synthesized_pointer_keeps_original_isa_operand_position(tmp_path):
    def middle(facts, software, dense):
        for ins in software["isa"]["instructions"]:
            if ins["name"] in ("lhs_load", "weight_load", "store"):
                ins["operands"].insert(2, ins["operands"].pop())

    model = inputs(tmp_path, mutate=middle)
    adapter = bound(model)
    for operation in (
        Load("lhs", (0, 0), 1, 2, 2, 3, 0, 1),
        Load("weight", (0, 0), 1, 2, 3, 4, 0, 1),
        Store(1, 2, 2, 3, 0),
    ):
        actual = adapter.encode(operation)
        declared = model[0].isa.instruction(actual.instr).arguments()
        assert tuple(key for key, _ in actual.args) == tuple(arg.name for arg in declared)
        assert type(actual.args[2][1]) is Ptr
        assert adapter.project(actual) == model[3].project(model[3].encode(operation))


@pytest.mark.parametrize("shape", [(5, 14, 13), (9, 7, 11)])
def test_compact_llvm_entry_issues_bound_pointers_at_the_c_emitter_addresses(tmp_path, shape):
    from test_scf_commands import concrete_stream, index_llvm, native_streams
    from test_selected_dense_contracts import schedule

    from merlin.compiler.schedule.kernel_ir.ir import instances

    result = schedule(inputs(tmp_path, shape=shape))
    assert any(type(v) is Ptr for call, _ in instances(result.kernel) for _, v in call.args)
    bases = {t.name: 0x10000003 + i * 0x10000002 for i, t in enumerate(result.kernel.args)}
    streams = native_streams(
        result.kernel,
        bases,
        tmp_path,
        {
            "index": index_llvm,
            # The checked compact result's own LLVM entry.
            "compact": lambda kernel, builder, lower, tensors: result.emit_llvm(builder, lower, tensors=tensors),
        },
    )
    assert streams["c"] == streams["index"] == streams["compact"] == concrete_stream(result.kernel, bases)
