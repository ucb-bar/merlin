"""The harness checks each output by its position and its element type.

The harness is compiled for the host here, with its RISC-V instructions removed, and linked with a C ``forward``.
"""

import json
import shutil
import subprocess
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from oot_fixtures import fake_sims, make_compiler
from test_oot_qualify import BUNDLE
from tests.assertions import raises

from merlin.common.digest import sha256_file
from merlin.oot.grading import phase
from merlin.oot.grading import run as execution
from merlin.oot.grading.run import Param
from merlin.verification.reference import storage_dtype

CC = shutil.which("cc") or shutil.which("gcc")
needs_cc = pytest.mark.skipif(CC is None, reason="no host C compiler")


def _run_harness(directory, params, inputs, expected):
    source = directory / "harness.c"
    source.write_text(execution.harness("p", params, inputs, expected))
    return [source]


HARNESSES = pytest.mark.parametrize("harness", [_run_harness, phase.harness], ids=["run", "whole-phase"])


def _grade(harness, directory, params, inputs, expected, forward):
    """The engine's reading of one native run of ``harness`` against ``forward``, a C function."""
    sources = harness(directory, params, inputs, expected)
    text = sources[0].read_text()
    for instruction, native in (('__asm__ volatile("rdcycle %0" : "=r"(value) :: "memory");', "value = 0;"),
                                (execution.COMPLETION, ""),
                                ('__asm__ volatile("mv %0, tp" : "=r"(base));', "base = 0;"),
                                ('__asm__ volatile("fence" ::: "memory");', "")):
        assert instruction in text
        text = text.replace(instruction, native)
    sources[0].write_text(text.replace("static const", "static"))  # The target has no read-only memory.
    for assembly in sources[1:]:
        assembly.write_text(assembly.read_text().replace(".section .rodata", ".section .data"))
    (directory / "forward.c").write_text("#include <stdint.h>\n" + forward)
    subprocess.run([CC, "-O1", "-w", *sources, directory / "forward.c", "-o", directory / "p"], check=True)
    proc = subprocess.run([directory / "p"], capture_output=True, text=True)
    return execution.read_result(proc.stdout, proc.returncode)


@needs_cc
@HARNESSES
@pytest.mark.parametrize("order,passes", [("01", True), ("10", False)])
def test_two_outputs_of_one_type_are_graded_by_position(harness, order, passes, tmp_path):
    params = execution.signature("""func.func @forward(%x: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
      func.return %x, %x : tensor<4xi32>, tensor<4xi32>
    }""")
    x = np.array([1, -2, 3, 40], np.int32)
    first, second = order
    forward = f"""void forward(const int32_t *x, int32_t *out0, int32_t *out1) {{
      for (int i = 0; i < 4; i++) {{ out{first}[i] = x[i] + 1; out{second}[i] = x[i] * 2; }}
    }}"""
    assert _grade(harness, tmp_path, params, [x], [x + 1, x * 2], forward)[0] is passes


@needs_cc
@HARNESSES
@pytest.mark.parametrize("written,passes", [("int64_t", True), ("int32_t", False)])
@pytest.mark.parametrize("values", [[7], [-7], [0], [1, 2, 3, 4], [-1, -2, -3, -4], [0, 0, 0, 0]], ids=str)
def test_a_result_narrower_than_the_program_returns_fails(harness, values, written, passes, tmp_path):
    x = np.array(values, np.int64)
    params = [Param("x", "i64", x.shape), Param("out", "i64", x.shape, output=True)]
    forward = f"""void forward(const int64_t *x, void *out) {{
      for (int i = 0; i < {x.size}; i++) (({written} *)out)[i] = ({written})x[i];
    }}"""
    assert _grade(harness, tmp_path, params, [x], [x], forward)[0] is passes


@needs_cc
@pytest.mark.parametrize("exact,passes", [(False, True), (True, False)])
def test_exact_floats_fail_one_wrong_element_that_the_float_policy_accepts(exact, passes, tmp_path):
    x = np.full(4096, 100, np.float32)
    params = [Param("x", "f32", x.shape), Param("out", "f32", x.shape, output=True)]
    forward = f"void forward(const float *x, float *out) {{ for (int i = 0; i < {x.size}; i++) out[i] = x[i] + (i == 7); }}"
    harness = partial(phase.harness, exact_float=exact)
    assert _grade(harness, tmp_path, params, [x], [x], forward)[0] is passes


@needs_cc
@HARNESSES
@pytest.mark.parametrize("element", ["bf16", "f8E4M3FN"])
@pytest.mark.parametrize("written,passes", [(4096, True), (4095, False)])
def test_a_short_float_result_may_be_rounded_elsewhere_but_has_to_be_complete(harness, written, passes, element, tmp_path):
    """Every eighth number is one step from its golden. A missing one changes the whole tensor even less."""
    x = np.full(4096, 100, storage_dtype(element))
    golden = np.where(np.arange(x.size) % 8, x, np.nextafter(x, x.dtype.type(200)))
    params = [Param("x", element, x.shape), Param("out", element, x.shape, output=True)]
    forward = f"void forward(const char *x, char *out) {{ for (int i = 0; i < {written * x.itemsize}; i++) out[i] = x[i]; }}"
    assert _grade(harness, tmp_path, params, [x], [golden], forward)[0] is passes


@needs_cc
@HARNESSES
@pytest.mark.parametrize("write,damage", [
    ("", None),
    ("x[4] += 1;", "changed its input"),
    ("for (int i = 0; i < 16; i++) x[i] ^= 0x80;", "changed its input"),
    ("x[19] = 0;", "wrote outside its input"),
    ("x[-1] = 0;", "wrote outside its input"),
    ("out[5] = 0;", "wrote outside its result"),
    ("out[-1] = 0;", "wrote outside its result"),
], ids=["clean", "input", "input-signs", "past-an-input", "before-an-input", "past-the-end", "before-the-start"])
def test_a_program_that_writes_outside_its_tensors_fails(harness, write, damage, tmp_path):
    x = np.arange(-9, 10, dtype=np.int8)
    params = [Param("x", "i8", x.shape), Param("out", "i32", (5,), output=True)]
    forward = f"void forward(int8_t *x, int32_t *out) {{ for (int i = 0; i < 5; i++) out[i] = x[i]; {write} }}"
    passed, _, detail = _grade(harness, tmp_path, params, [x], [x[:5].astype(np.int32)], forward)
    assert passed is (damage is None) and (damage is None or damage in detail)


@needs_cc
@HARNESSES
@pytest.mark.parametrize("wrong", [[], [0], [7], [8], [12], [0, 8, 12]], ids=str)
def test_every_wrong_byte_of_a_result_is_counted(harness, wrong, tmp_path):
    x = np.arange(-6, 7, dtype=np.int8)  # 13 bytes: one whole word and a part of the next
    params = [Param("x", "i8", x.shape), Param("out", "i8", x.shape, output=True)]
    flips = "".join(f"out[{i}] ^= 1;" for i in wrong)
    forward = f"void forward(const int8_t *x, int8_t *out) {{ for (int i = 0; i < 13; i++) out[i] = x[i]; {flips} }}"
    passed, _, detail = _grade(harness, tmp_path, params, [x], [x], forward)
    assert passed is not bool(wrong) and (passed or f"{len(wrong)} output elements wrong" in detail)


@needs_cc
@pytest.mark.parametrize("left", range(13))
def test_a_byte_that_the_program_never_writes_fails(left, tmp_path):
    x = np.zeros(13, np.int8)
    params = [Param("x", "i8", x.shape), Param("out", "i8", x.shape, output=True)]
    forward = f"void forward(const int8_t *x, int8_t *out) {{ for (int i = 0; i < 13; i++) if (i != {left}) out[i] = x[i]; }}"
    assert not _grade(phase.harness, tmp_path, params, [x], [x], forward)[0]


@needs_cc
@pytest.mark.parametrize("at", [0, 1, 6, 7, 8, 63, 127])
@pytest.mark.parametrize("side", ["before", "after"])
def test_a_write_to_any_byte_of_a_guard_zone_is_found(side, at, tmp_path):
    x = np.arange(13, dtype=np.int8)
    params = [Param("x", "i8", x.shape), Param("out", "i8", x.shape, output=True)]
    where = at - execution.guard_bytes(x) if side == "before" else x.size + at
    forward = f"void forward(const int8_t *x, int8_t *out) {{ for (int i = 0; i < 13; i++) out[i] = x[i]; out[{where}] = 0; }}"
    passed, _, detail = _grade(phase.harness, tmp_path, params, [x], [x], forward)
    assert not passed and "wrote outside its result" in detail


@needs_cc
def test_a_program_that_writes_to_an_empty_result_fails(tmp_path):
    params = [Param("x", "i8", (2,)), Param("out", "i32", (0, 3), output=True)]
    x, empty = np.array([1, 2], np.int8), np.zeros((0, 3), np.int32)
    assert not _grade(phase.harness, tmp_path, params, [x], [empty], "void forward(int8_t *x, int32_t *out) { *out = 0; }")[0]


def test_a_reference_of_another_element_type_is_refused_not_compared_by_value(tmp_path):
    x = np.array([1, 2], np.int64)
    params = [Param("x", "i64", x.shape), Param("out", "i64", x.shape, output=True)]
    with raises(ValueError, contains="differs from the compiled phase signature"):
        phase.harness(tmp_path, params, [x], [x.astype(np.int32)])


def test_a_bundle_whose_reference_has_another_element_type_is_not_graded(tmp_path, monkeypatch):
    """The bundle agrees with itself (its manifest names the stored type), but not with the program it captures."""
    bundle = shutil.copytree(BUNDLE, tmp_path / "bundle")
    golden = bundle / "programs" / "forward" / "outputs.npz"
    np.savez(golden, **{key: value.astype(np.float64) for key, value in np.load(golden).items()})
    manifest = json.loads((bundle / "bundle.json").read_text())
    (program,) = manifest["programs"]
    program["results"][0]["dtype"] = "f64"
    program["files"]["outputs.npz"] = {"bytes": golden.stat().st_size, "sha256": sha256_file(golden)}
    (bundle / "bundle.json").write_text(json.dumps(manifest))
    sims = fake_sims(tmp_path / "sims", monkeypatch, "functional")
    with raises(ValueError, contains="signature differs from the bundle's bound tensors"):
        phase.qualify_phase(make_compiler(tmp_path / "repo"), bundle, out=tmp_path / "out", sims=sims,
                            fidelity="functional", tools=SimpleNamespace(compile_env=dict))  # fmt: skip
