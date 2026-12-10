"""Native execution of prepared programs on the host CPU with upstream MLIR and LLVM."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.api import load_bundle, prepare
from merlin.infra.artifacts import file_sha256
from merlin.infra.toolchains import ToolNotFound, resolve
from merlin.verification.native import native_check

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "frontend"

try:
    for _tool in ("mlir-opt", "mlir-translate", "clang"):
        resolve(_tool)
except ToolNotFound as missing:  # pragma: no cover - depends on the machine
    pytest.skip(f"native execution needs {missing}", allow_module_level=True)


@pytest.mark.parametrize("fixture", ["fp32", "int8", "session-int8", "attention-int8"])
def test_native_execution_matches_the_capture(fixture, tmp_path):
    bundle = load_bundle(FIXTURES / fixture)
    for program in prepare(bundle):
        report = native_check(bundle.path, program.name, program.prepared_text, tmp_path / program.name)
        assert report["ok"], report
        assert report["execution_s"]["runs"] == 3 and report["execution_s"]["median"] >= 0
        assert (tmp_path / program.name / f"{program.name}.so").is_file()
        conversions = program.census["received"]["int8_conversions"]
        if conversions:
            assert report["anchored"]["conversions"] == conversions >= program.census["received"]["quantize_ops"]


@pytest.mark.parametrize("fixture,key", [("int8", "c0"), ("attention-int8", None)])
def test_anchored_native_check_rejects_a_wrong_conversion_golden(fixture, key, tmp_path):
    import json

    root = tmp_path / "bundle"
    shutil.copytree(FIXTURES / fixture, root)
    manifest = json.loads((root / "bundle.json").read_text())
    path = root / manifest["programs"][0]["dir"] / "int8_conversions.npz"
    with np.load(path) as data:
        goldens = {k: data[k] for k in data.files}
    key = key or f"c{len(goldens) - 1}"  # an attention plane conversion: the last one recorded
    goldens[key] = np.clip(goldens[key].astype(np.int16) + 5, -128, 127).astype(np.int8)
    np.savez(path, **goldens)
    manifest["programs"][0]["files"]["int8_conversions.npz"]["sha256"] = file_sha256(path)
    (root / "bundle.json").write_text(json.dumps(manifest))
    (program,) = prepare(load_bundle(root))
    report = native_check(root, program.name, program.prepared_text, tmp_path / "native")
    assert not report["ok"] and report["anchored"]["flipped"][0]["max_code_difference"] > 1


def test_anchored_native_check_accepts_argument_and_result_attributes(tmp_path):
    """Regression test: anchoring must extend ``arg_attrs`` and ``res_attrs`` with the signature.

    Bug: ``_anchor`` appended arguments and results but not their attribute dictionaries, so
    ``mlir-opt`` rejected every current int8 capture (they carry ``prov.arg_*`` on each argument;
    these fixtures predate that) with "expects argument attribute array to have the same number of
    elements as the number of function arguments, got 18, but expected 22".
    """
    import io

    from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, StringAttr
    from xdsl.printer import Printer

    from merlin.verification import reference

    bundle = load_bundle(FIXTURES / "int8")
    (program,) = prepare(bundle)
    module = reference.parse(program.prepared_text)
    function = next(op for op in module.walk() if op.name == "func.func" and op.body.blocks)
    function.arg_attrs = ArrayAttr([DictionaryAttr({"prov.arg_name": StringAttr(f"arg{i}")})
                                    for i, _ in enumerate(function.function_type.inputs)])
    function.res_attrs = ArrayAttr([DictionaryAttr({"prov.result_name": StringAttr(f"out{i}")})
                                    for i, _ in enumerate(function.function_type.outputs)])
    text = io.StringIO()
    Printer(stream=text, print_generic_format=True).print_op(module)
    report = native_check(bundle.path, program.name, text.getvalue(), tmp_path / "native")
    assert report["ok"], report
    assert report["anchored"]["ok"] and report["anchored"]["conversions"] > 0


def test_programs_with_more_arguments_than_a_foreign_call_passes_execute(tmp_path):
    from merlin.verification.native import compile_program, execute

    count = 1100
    arguments = ", ".join(f"%a{i}: tensor<2xf32>" for i in range(count))
    text = (f'"builtin.module"() ({{\n  "func.func"() <{{function_type = ({", ".join(["tensor<2xf32>"] * count)})'
            f' -> tensor<2xf32>, sym_name = "forward"}}> ({{\n  ^bb0({arguments}):\n'
            f'    "func.return"(%a{count - 1}) : (tensor<2xf32>) -> ()\n  }}) : () -> ()\n}}) : () -> ()\n')
    compiled = compile_program(text, tmp_path)
    values = [np.full(2, i, np.float32) for i in range(count)]
    (out,), _ = execute(compiled, values, repeats=1)
    assert np.array_equal(out, values[-1])
