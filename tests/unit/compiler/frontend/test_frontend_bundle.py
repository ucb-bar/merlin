"""Admitting m2m.bundle bundles: schema, hashes and argument/result binding."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tests.assertions import raises
from tests.unit.compiler.frontend.conftest import FIXTURES
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, StringAttr
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region

from merlin.compiler.frontend import BundleError, FrontendRefusal, ir, open_bundle, prepare


def _annotate(module, rows, fields=("name", "kind", "target")):
    ir.entry_function(module).properties["arg_attrs"] = ArrayAttr(
        DictionaryAttr({f"prov.arg_{key}": StringAttr(row[key]) for key in fields if row[key] is not None})
        for row in rows)
    return module


@pytest.mark.parametrize("fmt", ["fp32", "int8"])
def test_fixture_bundles_are_admitted_with_bound_arguments(fmt):
    bundle = open_bundle(FIXTURES / fmt)
    assert bundle.format == fmt and bundle.workload == "merlin_fixture"
    (program,) = bundle.programs
    kinds = {a.kind for a in program.arguments}
    assert {"input", "parameter"} <= kinds
    inputs = [a for a in program.arguments if a.kind == "input"]
    assert [a.tensor.dtype for a in inputs] == ["f32", "i1"]
    assert [a.tensor.file for a in inputs] == ["inputs.npz", "inputs.npz"]
    assert program.results[0].tensor.shape == (1, 2)
    if fmt == "int8":
        assert any(a.tensor.dtype == "i8" for a in program.arguments)


def test_changed_file_is_refused(bundle_copy):
    root, _ = bundle_copy("fp32")
    np.savez(root / "programs" / "forward" / "outputs.npz", out0=np.zeros((1, 2), np.float32))
    with raises(BundleError, contains="outputs.npz differs from its recorded sha256"):
        open_bundle(root)


def test_declared_argument_must_match_stored_tensor(bundle_copy):
    root, _ = bundle_copy("fp32")
    manifest = json.loads((root / "bundle.json").read_text())
    manifest["programs"][0]["arguments"][0]["shape"] = [9]
    (root / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains="argument 0"):
        open_bundle(root)


def test_entry_is_resolved_beside_private_helper(bundle_copy):
    root, rewrite = bundle_copy("fp32")
    rows = json.loads((root / "bundle.json").read_text())["programs"][0]["arguments"]

    def add_helper(text):
        module = ir.parse(text)
        _annotate(module, rows)
        helper = FuncOp("helper", ([], []), Region(Block([ReturnOp()])), visibility="private")
        module.body.block.insert_op_before(helper, ir.entry_function(module))
        return ir.print_generic(module)

    rewrite("model.mlir", add_helper)
    assert open_bundle(root).programs[0].entry == "forward"


@pytest.fixture
def annotated_bundle(bundle_copy):
    root, rewrite = bundle_copy("fp32")
    path = root / "bundle.json"
    rows = json.loads(path.read_text())["programs"][0]["arguments"]
    rewrite("model.mlir", lambda text: ir.print_generic(_annotate(ir.parse(text), rows)))
    return root, rewrite, json.loads(path.read_text())


@pytest.mark.parametrize(("file", "missing"), [
    ("model.mlir", "record-and-file"),
    ("inputs.npz", "record"),
    ("weights.safetensors", "sha256-member"),
    ("outputs.npz", "record-and-file"),
])
def test_required_bundle_file_hash_is_missing(bundle_copy, file, missing):
    root, _ = bundle_copy("fp32")
    manifest = json.loads((root / "bundle.json").read_text())
    program = manifest["programs"][0]
    files = program["files"]
    if missing == "sha256-member":
        del files[file]["sha256"]
    else:
        del files[file]
    if missing == "record-and-file":
        (root / program["dir"] / file).unlink()
    (root / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError) as refusal:
        open_bundle(root)
    assert str(refusal.value) == f"forward: {file} lacks a recorded sha256"


@pytest.mark.parametrize(("edit", "reason"), [
    (lambda program: program.pop("files"), "forward: malformed or missing files table"),
    (lambda program: program.update(files=[]), "forward: malformed or missing files table"),
    (lambda program: program.pop("entry"), "forward: malformed or missing entry"),
    (lambda program: program.update(arguments={}), "forward: malformed or missing arguments"),
    (lambda program: program.update(dir="programs/\0"), "invalid bundle"),
])
def test_malformed_program_fields_are_refused_on_one_line(annotated_bundle, edit, reason):
    root, _, manifest = annotated_bundle
    edit(manifest["programs"][0])
    (root / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains=reason) as refusal:
        open_bundle(root)
    assert len(str(refusal.value).splitlines()) == 1


@pytest.mark.parametrize("strip_names", [False, True])
def test_swapped_lifted_arguments_are_refused(annotated_bundle, strip_names):
    root, rewrite, manifest = annotated_bundle
    bundle = open_bundle(root)
    (program,) = bundle.programs
    left, right, *_ = (a for a in program.arguments if a.kind == "buffer")
    assert (left.tensor.dtype, left.tensor.shape) == (right.tensor.dtype, right.tensor.shape)
    reason = (f"argument {left.index} ", " identity differs from the function signature")

    order = list(range(len(program.arguments)))
    order[left.index], order[right.index] = right.index, left.index
    if not strip_names:
        prepare(bundle)
        arguments = tuple(replace(program.arguments[j], index=i) for i, j in enumerate(order))
        with raises(FrontendRefusal, contains=reason):
            prepare(replace(bundle, programs=(replace(program, arguments=arguments),)))

    rows = manifest["programs"][0]["arguments"]
    manifest["programs"][0]["arguments"] = [{**rows[j], "index": i} for i, j in enumerate(order)]
    (root / "bundle.json").write_text(json.dumps(manifest))
    if strip_names:
        rewrite("model.mlir", lambda text: ir.print_generic(
            _annotate(ir.parse(text), rows, ("kind", "target"))))
        reason = ("argument ", " identity differs from the function signature")
    with raises(BundleError, contains=reason):
        open_bundle(root)


def test_redirected_annotated_argument_source_is_refused(annotated_bundle):
    root, _, manifest = annotated_bundle
    record = manifest["programs"][0]
    row = next(a for a in record["arguments"] if a["kind"] == "buffer")
    source = row["source"]
    row["source"] = f"../{source}"
    record["files"][row["source"]] = record["files"][source]
    (root / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains=('argument', 'source', 'is not a program-local')):
        open_bundle(root)


def test_invalid_manifest_fields_are_refused(bundle_copy):
    root, _ = bundle_copy("fp32")
    manifest = json.loads((root / "bundle.json").read_text())
    (root / "bundle.json").write_text(json.dumps({**manifest, "schema": "m2m.unknown"}))
    with raises(BundleError, contains="schema"):
        open_bundle(root)
    manifest["programs"][0]["entry"] = "missing"
    (root / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains="expected one definition of @missing"):
        open_bundle(root)
    manifest["programs"][0]["dir"] = "../elsewhere"
    (root / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains="leaves the bundle"):
        open_bundle(root)
