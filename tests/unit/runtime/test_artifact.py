"""The runtime takes an OOT's final LLVM stage across the actual merlin.c link boundary."""

import subprocess

import pytest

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
        pytest.skip(str(error))


def test_rv64_final_mlir_executes(tmp_path):
    tools_present()
    try:
        tools = Tools.find()
    except ToolsMissing as error:
        pytest.skip(str(error))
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


def test_program_over_one_mib_links(tmp_path):
    # crt's `_start` reaches `_init` in syscalls.o with `j _init`, a JAL spanning +-1 MiB, so the runtime has to be
    # laid out before a large program (a whole-model forward.o is several MiB of straight-line code).
    try:
        tools = Tools.find()
    except ToolsMissing as error:
        pytest.skip(str(error))
    big = tmp_path / "big.S"
    big.write_text(".text\n.globl big\nbig:\n.fill 0x180000 / 4, 4, 0x00000013\nret\n")  # 1.5 MiB of nops
    main = tmp_path / "main.c"
    main.write_text("void big(void);\nint main(void){big(); return 0;}\n")
    assert tools.link([big, main], tmp_path / "big.elf") == ""


def test_entry_and_abi_checks(tmp_path):
    tools_present()
    out, record = returned_stage(tmp_path)
    with pytest.raises(ValueError, match="3 ordinary pointer parameters"):
        link_input(out, record, parameter_count=3)
    record["abi"] = "opaque"
    with pytest.raises(ValueError, match="merlin.c"):
        link_input(out, record, parameter_count=2)
    record["abi"] = "merlin.c"
    (out / "final.mlir").write_text(MODULE.replace("@forward", "@different"))
    with pytest.raises(ValueError, match="void forward"):
        link_input(out, record, parameter_count=2)


def test_stage_cannot_escape_output(tmp_path):
    out, record = returned_stage(tmp_path)
    (tmp_path / "outside.mlir").write_text(MODULE)
    record["stages"][-1]["ir"] = "../outside.mlir"
    with pytest.raises(ValueError, match="outside"):
        link_input(out, record, parameter_count=2)


def test_declared_assembly_keeps_its_original_path(tmp_path):
    out, record = returned_stage(tmp_path)
    (out / "custom.S").write_text(".globl forward\nforward: ret\n")
    record["artifact"] = "custom.S"
    assert link_input(out, record, parameter_count=2) == out / "custom.S"
