"""The generated harness reports a kernel that changes memory it may not write."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from merlin.common.paths import runtime_dir
from merlin.runtime.direct_kernel_harness import DirectKernelAbi, render_direct_kernel
from merlin.targetgen.contract.readback_policy import COHERENT_DUMP_V1, FULL_VALUES_B64, ReadbackPolicy

_CB = {
    "tensors": {
        "X": {"dtype": "i8", "shape": [13], "role": "input"},
        "T": {"dtype": "i8", "shape": [5], "role": "intermediate"},
        "Y": {"dtype": "i8", "shape": [13], "role": "output"},
    },
    "kernel_abi": {
        "args": [
            {"tensor": "X", "access": "read"},
            {"tensor": "T", "access": "readwrite"},
            {"tensor": "Y", "access": "write"},
        ],
        "outputs": ["Y"],
    },
}


def _render(byte_order="little", **options) -> str:
    options.setdefault("readback_policy", ReadbackPolicy(FULL_VALUES_B64))
    return render_direct_kernel(
        _CB,
        inputs={"X": {"shape": [13], "values": list(range(13))}},
        abi=DirectKernelAbi("entry", None, 64, byte_order, "void"),
        output_poison=0xA5,
        source_owned_mutables=("T",),
        **options,
    )


def _program(tmp_path, extra: str = "", byte_order: str = "little"):
    """Build the harness with a native kernel that copies X to Y and then runs ``extra``."""
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("native C compiler unavailable")
    (tmp_path / "htif.h").write_text("void console_init(void);void htif_puts(const char*);void htif_exit(int);\n")
    (tmp_path / "harness.c").write_text(_render(byte_order))
    (tmp_path / "kernel.c").write_text(
        "#include <stdio.h>\n#include <stdlib.h>\n"
        "void console_init(void){} void htif_puts(const char*s){fputs(s,stdout);} void htif_exit(int c){exit(c);}\n"
        "void entry(void*a,void*b,void*c){char*x=a,*t=b,*y=c;"
        f"for(int i=0;i<13;i++) y[i]=x[i]; for(int i=0;i<5;i++) t[i]=1; {extra} (void)t;}}\n"
    )
    program = tmp_path / "program"
    headers = runtime_dir() / "baremetal"
    subprocess.run(
        [compiler, "-std=gnu11", "-O2", "-w", "-I", str(tmp_path), "-I", str(headers), "harness.c", "kernel.c"]
        + ["-o", str(program)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    return program


def _console(tmp_path, extra: str, byte_order: str = "little") -> str:
    program = _program(tmp_path, extra, byte_order)
    return subprocess.run([str(program)], check=True, capture_output=True, text=True, timeout=20).stdout


@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_a_kernel_that_writes_only_its_outputs_completes(tmp_path, byte_order: str) -> None:
    console = _console(tmp_path, "", byte_order)
    assert "DONE" in console.splitlines() and "MEMORY_DAMAGE" not in console


@pytest.mark.parametrize(
    ("extra", "damaged"),
    [
        ("x[12]=99;", "X"),
        ("x[7]^=128; x[7-8]^=128;", "X"),
        ("x[13]=0;", "X"),
        ("x[-1]=0;", "X"),
        ("y[13]=0;", "Y"),
        ("y[13+200]=0;", "Y"),
        ("y[-1]=0;", "Y"),
        ("t[5]=0;", "T"),
    ],
)
def test_a_write_outside_the_outputs_names_the_tensor_and_gives_no_result(tmp_path, extra: str, damaged: str) -> None:
    console = _console(tmp_path, extra)
    assert [line.split()[1] for line in console.splitlines() if line.startswith("MEMORY_DAMAGE")] == [damaged]
    assert "DONE" not in console and "OUT_B64_BEGIN" not in console


def test_every_tensor_keeps_its_own_sized_symbol(tmp_path) -> None:
    listing = subprocess.run(["nm", "-S", str(_program(tmp_path))], check=True, capture_output=True, text=True).stdout
    sizes = {row[3]: int(row[1], 16) for row in map(str.split, listing.splitlines()) if len(row) == 4}
    assert {name: size for name, size in sizes.items() if name.startswith("tensor_")} == {
        "tensor_0": 13,
        "tensor_1": 5,
        "tensor_2": 13,
    }


def test_a_transport_that_does_not_read_the_console_keeps_the_plain_storage() -> None:
    assert "MEMORY_DAMAGE" not in _render(readback_policy=ReadbackPolicy(COHERENT_DUMP_V1))
