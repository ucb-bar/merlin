# Migrated from merlin-full-model@e7df771e8: merlin/tests/infra/test_dense_epoch_emission.py
"""Checked completion epochs reach a distinct real-completion emitter."""

from dataclasses import replace

from tests.assertions import raises
from test_dense_panel_readout import checked
from test_scf_commands import pointer_entry
from xdsl.dialects import llvm
from xdsl.dialects.builtin import ModuleOp

from merlin.compiler.target.systolic.panels.construction import DRAIN
from merlin.compiler.target.systolic.panels.readouts import batch_dense_panel_readouts
from merlin.compiler.schedule.commands.counted_loops import FnBuilderIndexAdapter


def test_checked_batched_effects_and_full_drains_have_separate_emitters():
    p, r, s, b, adapter_admission, original = checked()
    from test_compact_dense import ADAPTER

    admission = replace(
        adapter_admission, max_issued_readouts=4, readout_configuration="ordered_snapshot_before_store_issue"
    )
    result = batch_dense_panel_readouts(original, p, b, r, s, ADAPTER, admission)
    builder, tensors, signature = pointer_entry(result.kernel)
    effects, drains = [], []

    def issue(tag, values):
        assert tag != DRAIN
        effects.append(tag)
        builder.add(llvm.InlineAsmOp("", "~{memory}", [], has_side_effects=True))

    def complete():
        drains.append(True)
        builder.add(llvm.InlineAsmOp("fence", "~{memory}", [], has_side_effects=True))

    receipt = result.emit_index_program(FnBuilderIndexAdapter(builder), issue, complete_epoch=complete, tensors=tensors)
    module = ModuleOp([llvm.FuncOp("entry", signature, body=builder.finish())])
    module.verify()
    assert {"preload", "compute", "store", "lhs_load", "weight_load"} <= set(effects)
    assert len(drains) == receipt["completion_mapping"]["emitted_static_drains"] > 0
    assert result.realization["readout_batching"]["removed_dynamic_drains"] > 0


def test_missing_completion_or_changed_checked_program_refuses_before_emission():
    *_, result = checked()
    calls = []
    builder, tensors, _ = pointer_entry(result.kernel)
    control = FnBuilderIndexAdapter(builder)
    with raises(ValueError, contains="completion callback"):
        result.emit_index_program(control, lambda *_: calls.append("issue"), complete_epoch=None, tensors=tensors)
    corrupted = replace(result, kernel=replace(result.kernel, body=()))
    with raises(ValueError, contains="checked emitted program"):
        corrupted.emit_index_program(
            control, lambda *_: calls.append("issue"), complete_epoch=lambda: calls.append("drain"), tensors=tensors
        )
    assert not calls
