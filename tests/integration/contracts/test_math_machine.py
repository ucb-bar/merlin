"""Four independent instruction sets use the same graph matcher and reference harness."""

from dataclasses import replace

import numpy as np
import pytest

from merlin.compiler.semantic.saturation import Budget, saturate
from merlin.contracts import Design, load_design, write_design
from merlin.contracts.architecture import Compute, Execution, Storage, Transfers
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero, sum_over
from merlin.contracts.kernels import Kernel, kernels
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.programming import Memory, SoftwareTarget
from merlin.testgen.qualification.indexed import evaluate


def machine(*units, connected=True):
    """Each instruction is an exact full-tensor operation, with no hidden MAC interface."""
    i, j, k = Axis("i", 7), Axis("j", 4), Axis("k", 3)
    a = Tensor("a", (7, 3), "int8")
    b = Tensor("b", (3, 4), "int8")
    result = Tensor("result", (7, 4), "int32")
    matrix = Equation(result[i, j], sum_over(k, a[i, k] * b[k, j]), "exact")

    n, f, y, x = Axis("n", 1), Axis("f", 4), Axis("y", 7), Axis("x", 7)
    c, r, s = Axis("c", 3), Axis("r", 3), Axis("s", 3)
    image = Tensor("image", (1, 3, 9, 9), "int8")
    weight = Tensor("weight", (4, 3, 3, 3), "int8")
    accum = Tensor("accum", (1, 4, 7, 7), "int32")
    output = Tensor("output", accum.shape, "int32")
    filt = Equation(accum[n, f, y, x], sum_over(
        (c, r, s), image[n, c, y + r, x + s] * weight[f, c, r, s]), "exact")
    lanes = Equation(output[n, f, y, x], max_zero(accum[n, f, y, x]), "exact")
    hw = {
        "array": Kernel("product", matrix, "CONTRACT", ("bytes", "bytes"), "words"),
        "filter": Kernel("window", filt, "FILTER", ("bytes", "bytes"), "words"),
        "vector": Kernel("rectify", lanes, "RECTIFY", ("words",), "words"),
    }
    compute = Compute(indexed=tuple(hw[key] for key in units))
    flow = None
    if connected and {"filter", "vector"} <= set(units):
        flow = hw["filter"].engine("stream").feeds(hw["vector"].engine("lanes"))
    memory = (Memory("bytes", 4096, 4, 4, "byte", banks=1), Memory("words", 4096, 4, 1, "word", banks=1))
    software = SoftwareTarget("fixture", None, Storage(memory), compute, Transfers(), Execution(), flow=flow)
    instructions = [{"id": binding.instruction, "priority": i, "encoding": "word", "width": 32,
                     "mask": 0xffffffff, "match": i + 1, "operands": [], "operand_domains": []}
                    for i, binding in enumerate(compute.indexed)]
    def view(key, **fields):
        return dict(schema=f"merlin.design.{key}", target="fixture", unresolved=[], **fields)
    return Design(software.software({"width": 4}),
                  view("nums", formats={"byte": signed(8), "word": signed(32)}, functions={}, reductions={}, policy={}),
                  view("isa", instructions=instructions, xlen=32),
                  view("app", matmuls=[], workloads=[], acceptance={}), {})


def examples():
    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def forward(self, image, weight):
            result = torch.nn.functional.conv2d(image.int(), weight.int())
            return result, torch.relu(result)

    class Product(torch.nn.Module):
        def forward(self, a, b):
            return torch.mm(a.int(), b.int())

    rng = torch.Generator().manual_seed(45)
    def draw(shape):
        return torch.randint(-128, 128, shape, generator=rng, dtype=torch.int8)
    args = (draw((1, 3, 9, 9)), draw((4, 3, 3, 3)))
    return [(Block(), args), (Product(), (draw((7, 3)), draw((3, 4)))),
            (torch.nn.ReLU(), (Block()(*args)[0],))]


@pytest.mark.parametrize("units, counts", [
    (("array",), [0, 1, 0]), (("vector",), [1, 0, 1]),
    (("filter",), [1, 0, 0]), (("filter", "vector"), [2, 0, 1]),
])
def test_independent_machines(units, counts, tmp_path):
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.matching import analyze

    design = machine(*units)
    rebuilt = load_design(write_design(design, tmp_path / "snapshot"))
    assert rebuilt.sha256 == design.sha256
    for (module, inputs), count in zip(examples(), counts, strict=True):
        report = analyze(torch.export.export(module, inputs), rebuilt)
        assert not report["refusals"], report
        assert report["complete"] and len(report["matches"]) == count
        assert not report["product_candidates"]
        if count == 2:
            path, = report["fusion_candidates"]
            assert path["preserve_intermediate"]
            assert path["mappings"] == ["window", "rectify"]
        else:
            assert not report["fusion_candidates"]
        outputs = module(*inputs)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for binding in kernels(rebuilt):
            if binding.name in {m["mapping"] for m in report["matches"]}:
                args = (outputs[0],) if binding.name == "rectify" and len(outputs) == 2 else inputs
                expected = outputs[-1] if binding.name == "rectify" else outputs[0]
                actual = evaluate(binding.equation, tuple(a.numpy() for a in args))
                np.testing.assert_array_equal(actual, expected.numpy(), strict=True)


def test_guarded_exchange_and_cutoffs():
    binding, = kernels(machine("filter"))
    eq = binding.equation
    swapped = replace(eq, value=replace(eq.value, arguments=eq.value.arguments[::-1]))
    found = saturate((swapped,), (binding,))
    assert found["complete"] and found["matches"][0]["mapping"] == "window"
    assert found["equalities"][0]["rule"] == "integer_operand_exchange"
    other = replace(swapped, numerical_policy="rounded", input_policies=("rounded", "rounded"))
    assert not saturate((other,), (binding,))["matches"]
    for limit, cap in (("nodes", 2), ("checks", 1), ("iterations", 1)):
        result = saturate((eq,), (binding,), Budget(**{limit: cap}))
        assert not result["complete"] and result["limit"] == limit
    with pytest.raises(ValueError):
        Budget(milliseconds=0)


def test_filter_and_vector_do_not_imply_connectivity(tmp_path):
    torch = pytest.importorskip("torch")
    from merlin.testgen.qualification.suite import generate
    from merlin.testgen.support.matching import analyze

    module, args = examples()[0]
    design = machine("vector", "filter", connected=False)
    report = analyze(torch.export.export(module, args), design)
    assert len(report["matches"]) == 2
    assert not report["fusion_candidates"]
    suite = generate(design, tmp_path / "suite")
    assert suite["counts"] == {"evaluated": 2}
    assert all(not row["device_executed"] for row in suite["cases"])
    design.software["indexed"]["window"]["instruction"] = "UNDECLARED"
    with pytest.raises(ValueError, match="unavailable instruction"):
        design.validate()


def test_lane_composition_and_guarded_alternative():
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.coverage")
    from merlin.testgen.support.matching import analyze

    class Activation(torch.nn.Module):
        def forward(self, x):
            return (torch.where(torch.signbit(x), 0.0, x), torch.relu(x),
                    torch.maximum(x, torch.zeros_like(x)), torch.where(torch.signbit(x), -0.0, x))

    source = torch.export.export(Activation(), (torch.ones(32, 32, dtype=torch.bfloat16),))
    report = analyze(source, load_design("examples/designs/atlas/spec"))
    by_guard = {c["evidence"]["guard"]: c for c in report["lanes"]["candidates"]}
    assert by_guard["all"]["requires"] == ["compiler_admission"]
    assert "input_domain" in by_guard["finite_except_negative_zero"]["requires"]
    assert by_guard["finite"]["evidence"]["source"] == "aten.maximum.default(x, aten.zeros_like.default(x))"
    assert all(c["source_site"] != "where_1" for c in report["lanes"]["candidates"])


def test_shared_product_is_an_obligation_not_a_native_filter():
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.matching import analyze

    block, args = examples()[0]
    report = analyze(torch.export.export(block, args), load_design("examples/designs/gemmini/spec"))
    assert not report["matches"]
    candidate, = report["product_candidates"]
    assert candidate["proof"]["reduction_length"] == 27
    assert "window_indexing" in candidate["requires"]


def test_mlir_and_export_agree_without_using_source_labels():
    torch = pytest.importorskip("torch")
    convert = pytest.importorskip("m2m.api").convert
    from merlin.compiler.discovery import discover
    from merlin.testgen.support.matching import analyze

    design = machine("array", "filter", "vector")
    for module, inputs in examples():
        program = torch.export.export(module, inputs)
        fx = analyze(program, design)
        text = convert(program, inputs).mlir_text
        report = discover(design, text.replace("aten.relu.default", "misleading"))
        mlir = report["indexed_candidates"]
        assert mlir["matches"] and not report["regions"]
        for field in ("mapping", "equation_sha256"):
            assert [m[field] for m in fx["matches"]] == [m[field] for m in mlir["matches"]]
        if fx["fusion_candidates"]:
            assert mlir["fusion_candidates"][0]["preserve_intermediate"]
            changed = text.replace("predicate = 2 :", "predicate = 4 :")
            bad = discover(design, changed)["indexed_candidates"]
            assert [m["mapping"] for m in bad["matches"]] == ["window"]
            assert not bad["fusion_candidates"]
            assert not discover(machine("array"), text)["indexed_candidates"]["matches"]


def test_cca_requires_explicit_choices_for_the_same_machine():
    torch = pytest.importorskip("torch")
    from merlin.contracts.isa.semantics import describe
    from merlin.testgen.support.matching import analyze
    from merlin.tools.cca.equations import declarations, plan_declarations, project

    design = machine("filter", "vector")
    module, args = examples()[0]
    report = analyze(torch.export.export(module, args), design)
    choices = [(m["site"], m["mapping"], m["term"]) for m in report["matches"]]
    spec = {"semantics": {"instructions": describe(design)}}
    declared = declarations(design, report, choices)
    plan, = report["extraction"]["frontier"]
    assert plan_declarations(design, report, plan["id"]) == declared
    plan["groups"][0]["allocation"]["placements"][0]["offset"] += 1
    with pytest.raises(ValueError, match="cover changed"):
        plan_declarations(design, report, plan["id"])
    events = [{"seq": 0, "name": "FILTER"}]
    result = project(spec, events, complete=True, declared=declared)
    assert [r["status"] for r in result["declarations"]] == ["candidate_observed", "absent"]
    assert declarations(design, report, []) == []
    with pytest.raises(ValueError):
        declarations(machine("filter"), report, choices)
    with pytest.raises(ValueError):
        declarations(design, report, choices * 2)
    report["matches"][0]["equation_sha256"] = "changed"
    with pytest.raises(ValueError):
        declarations(design, report, choices)


def test_duplicate_expressions_and_storage_validation():
    binding, = kernels(machine("vector"))
    eq = binding.equation
    copy = replace(eq, output=replace(eq.output, tensor=replace(eq.output.tensor, name="copy")))
    report = saturate((eq, copy), (binding,))
    assert len(report["matches"]) == 2
    assert report["values"]["copy"] == report["values"][eq.output.tensor.name]
    design = machine("filter")
    design.software["indexed"]["window"]["output"] = "bytes"
    with pytest.raises(ValueError, match="incompatible signed format"):
        design.validate()


def test_equation_driven_support_includes_connected_export_and_mlir(tmp_path):
    import runpy

    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    design = machine("filter", "vector")
    out = tmp_path / "support"
    cases = generate_support(design, out)["cases"]
    assert [row["form"] for row in cases] == ["single", "single", "connected"]
    for row in cases:
        assert row["status"] == "checked" and row["export_match"] and row["mlir_match"]
        assert row["eager_exact"] and row["export_exact"] and row["mlir_exact"]
        assert (out / row["directory"] / "math.json").is_file()
    assert cases[-1]["outputs"] == 2
    replay = runpy.run_path(str(out / "tests/test_support.py"))
    replay["test_execution"](cases[-1], design)


def demonstrate(out):
    """Write inspectable fixtures and discovery reports for every machine/program pair."""
    import torch
    from m2m.api import convert

    from merlin.common.digest import write_pretty_json
    from merlin.compiler.discovery import discover
    from merlin.contracts.isa.semantics import describe
    from merlin.testgen.qualification.suite import generate
    from merlin.testgen.support import generate_support
    from merlin.testgen.support.matching import analyze
    from merlin.tools.cca.equations import declarations, project

    out.mkdir(parents=True)
    programs = {}
    for name, (module, args) in zip(("block", "product", "vector"), examples(), strict=True):
        program = torch.export.export(module, args)
        torch.export.save(program, out / f"{name}.pt2")
        text = convert(program, args).mlir_text
        (out / f"{name}.mlir").write_text(text)
        programs[name] = program, text

    summary = {}
    for units in (("array",), ("filter",), ("vector",), ("filter", "vector")):
        folder = out / "-".join(units)
        design = load_design(write_design(machine(*units), folder / "spec"))
        suite = generate(design, folder / "suite")
        support = generate_support(design, folder / "support")
        summary[folder.name] = {"cpu_cases": suite["counts"], "matches": {},
                                "generated": {r["overload"]: r["status"] for r in support["cases"]}}
        for name, (program, text) in programs.items():
            report = analyze(program, design)
            indexed = discover(design, text)["indexed_candidates"]
            write_pretty_json(folder / f"{name}.json", report)
            write_pretty_json(folder / f"{name}.mlir.json", indexed)
            summary[folder.name]["matches"][name] = [m["mapping"] for m in report["matches"]]
            if name == "block" and len(units) == 2:
                # Omit the second selected instruction deliberately.
                choices = [(m["site"], m["mapping"], m["term"]) for m in indexed["matches"]]
                events = [{"name": "FILTER", "seq": 0}]
                observed = project({"semantics": {"instructions": describe(design)}}, events,
                                   complete=True, declared=declarations(design, indexed, choices))
                write_pretty_json(folder / "cca-control.json", {"synthetic_events": events, "report": observed})
    write_pretty_json(out / "summary.json", summary)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=demonstrate.__doc__)
    parser.add_argument("out", type=Path)
    demonstrate(parser.parse_args().out)


def test_decomposed_column_dot_keeps_the_original_reduction_order():
    torch = pytest.importorskip("torch")
    from merlin.testgen.support.matching import analyze

    class Columns(torch.nn.Module):
        def forward(self, a, b):
            p = a.int() * b.int()
            return p, p.sum(dim=0, dtype=torch.int32)

    design = machine("array")
    i, k = Axis("i", 4), Axis("k", 3)
    a, b = (Tensor(name, (3, 4), "int8") for name in ("a", "b"))
    out = Tensor("output", (4,), "int32")
    eq = Equation(out[i], sum_over(k, a[k, i] * b[k, i]), "exact")
    bind = Kernel("columns", eq, "CONTRACT", ("bytes", "bytes"), "words")
    design.software["indexed"] = {bind.name: bind.record()}
    design.validate()
    args = tuple(torch.arange(-6, 6, dtype=torch.int8).reshape(3, 4) for _ in range(2))
    report = analyze(torch.export.export(Columns(), args), design)
    assert any(m["mapping"] == "columns" for m in report["matches"])
    assert any(e["rule"] == "exact_widening_product_sum" for e in report["equalities"])
    assert len(report["outputs"]) == 2
    np.testing.assert_array_equal(evaluate(eq, tuple(t.numpy() for t in args)), Columns()(*args)[1].numpy())

    # A narrowing product has observable overflow before the reduction.
    tmp = Tensor("tmp", (3, 4), "int8")
    product = Equation(tmp[k, i], a[k, i] * b[k, i], "wrap")
    reduction = Equation(out[i], sum_over(k, tmp[k, i]), "exact", ("wrap",))
    assert not saturate((product, reduction), (bind,))["matches"]
