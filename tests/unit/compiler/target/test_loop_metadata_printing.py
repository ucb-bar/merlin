"""Retained-loop metadata survives the text Merlin hands to upstream mlir-translate."""

import subprocess

import pytest
from xdsl.dialects import builtin, llvm

from merlin.compiler.dialects.xdsl_context import text
from merlin.compiler.lower.host.builder import PTR, FnBuilder


def retained_loop_module(*, retain):
    builder = FnBuilder([PTR])
    builder.for_loop(0, 4, 1, lambda iv: None, retain_loop=retain)
    function = llvm.FuncOp("run", llvm.LLVMFunctionType([PTR], llvm.LLVMVoidType()),
                           llvm.LinkageAttr("external"), body=builder.finish())
    module = builtin.ModuleOp([function])
    module.verify()
    return module


def test_annotated_latch_prints_in_generic_form_and_plain_branch_keeps_custom_form():
    # The custom form of llvm.br keeps loop_annotation in its attribute dictionary, which upstream
    # MLIR (strict properties) refuses to parse; generic form is accepted by every upstream LLVM.
    retained, plain = text(retained_loop_module(retain=True)), text(retained_loop_module(retain=False))
    assert '"llvm.br"' in retained and "loop_annotation" in retained
    assert "loop_annotation" not in plain and "llvm.br ^" in plain


def test_unroll_disable_metadata_reaches_llvm_ir(tmp_path):
    from merlin.infra.toolchains import ToolNotFound, resolve

    try:
        translate = resolve("mlir-translate").path
    except ToolNotFound as missing:
        pytest.skip(f"needs {missing}")
    source, ir = tmp_path / "loop.mlir", tmp_path / "loop.ll"
    for retain, expected in ((True, True), (False, False)):
        source.write_text(text(retained_loop_module(retain=retain)))
        subprocess.run([translate, "--mlir-to-llvmir", str(source), "-o", str(ir)], check=True, capture_output=True)
        assert ("llvm.loop.unroll.disable" in ir.read_text()) is expected
