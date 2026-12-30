"""The runtime takes an OOT's final LLVM stage across the actual merlin.c link boundary."""

import subprocess

import pytest

from tests.assertions import raises

from merlin.infra.toolchains import ToolNotFound
from merlin.oot.engines.base import ToolsMissing
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.toolchain import Tools

MODULE = """module {
  llvm.func @forward(%arg0 : !llvm.ptr, %arg1 : !llvm.ptr) {
    %v = llvm.load %arg0 : !llvm.ptr -> i32
    %c = llvm.mlir.constant(11 : i32) : i32
    %r = llvm.add %c, %v : i32
    llvm.store %r, %arg1 : i32, !llvm.ptr
    llvm.return
  }
}"""


def returned_stage(path, text=MODULE):
    out = path / "compile"
    out.mkdir()
    (out / "final.mlir").write_text(text)
    return out, {"abi": "merlin.c", "stages": [{"level": "llvm", "ir": "final.mlir"}]}


def tools_present():
    try:
        for name in ("mlir-translate", "llc"):
            llvm_tool(name)
    except ToolNotFound as error:
        pytest.skip(f"needs the LLVM and MLIR tools that third_party/build-llvm.sh builds (set MERLIN_MLIR_INSTALL): {error}")


def test_rv64_final_mlir_executes(tmp_path):
    tools_present()
    try:
        tools = Tools.find()
    except ToolsMissing as error:
        pytest.skip(f"needs the RISC-V toolchain and riscv-tests of a chipyard checkout (set MERLIN_EXT_CHIPYARD): {error}")
    spike = tools.bin / "spike"
    if not spike.is_file():
        pytest.skip("Spike is required for RV64 object execution")
    out, record = returned_stage(tmp_path)
    result = link_input(out, record, parameter_count=2)
    runner = tmp_path / "runner.c"
    runner.write_text("extern void forward(int *,int *);\n"
                      "int main(void){int in = 31, out = -1; forward(&in,&out); return out == 42 ? 0 : 1;}\n")
    elf = tmp_path / "program.elf"
    assert tools.link([runner, result], elf) == ""
    subprocess.run([spike, elf], check=True, capture_output=True, timeout=30)


def test_entry_and_abi_checks(tmp_path):
    tools_present()
    out, record = returned_stage(tmp_path)
    with raises(ValueError, contains="3 ordinary pointer parameters"):
        link_input(out, record, parameter_count=3)
    record["abi"] = "opaque"
    with raises(ValueError, contains="merlin.c"):
        link_input(out, record, parameter_count=2)
    record["abi"] = "merlin.c"
    (out / "final.mlir").write_text(MODULE.replace("@forward", "@different"))
    with raises(ValueError, contains="void forward"):
        link_input(out, record, parameter_count=2)


def test_stage_cannot_escape_output(tmp_path):
    out, record = returned_stage(tmp_path)
    (tmp_path / "outside.mlir").write_text(MODULE)
    record["stages"][-1]["ir"] = "../outside.mlir"
    with raises(ValueError, contains="outside"):
        link_input(out, record, parameter_count=2)


def test_declared_assembly_keeps_its_original_path(tmp_path):
    out, record = returned_stage(tmp_path)
    (out / "custom.S").write_text(".globl forward\nforward: ret\n")
    record["artifact"] = "custom.S"
    assert link_input(out, record, parameter_count=2) == out / "custom.S"


def test_compiler_subprocess_receives_configured_llvm(tmp_path, monkeypatch):
    from merlin.runtime import toolchain

    llvm = tmp_path / "llvm"
    (llvm / "bin").mkdir(parents=True)
    (llvm / "bin/llc").touch()
    settings = {"MERLIN_MLIR_INSTALL": str(llvm)}
    monkeypatch.setattr(toolchain, "config_env", settings.get)
    tools = Tools(tmp_path / "riscv/bin", tmp_path / "riscv-tests")
    assert tools.compile_env()["MERLIN_MLIR_INSTALL"] == str(llvm)
    assert tools.compile_env()["LLVM_BIN"] == str(llvm / "bin")
    settings["LLVM_BIN"] = str(tmp_path / "custom-bin")
    assert tools.compile_env()["LLVM_BIN"] == settings["LLVM_BIN"]
