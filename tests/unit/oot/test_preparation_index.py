import json

from tests.assertions import raises

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.oot.repository.preparation import publish
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.study_tests import publish_study_tests


def test_preparation_index_uses_the_lowering_target_and_relative_paths(tmp_path):
    repository = tmp_path / "oot/chip"
    create(repository, target="chip", flavor="xdsl", levels=["tile", "isa"], input="merlin.placed")
    rtl = tmp_path / "rtl/chip"
    rtl.mkdir(parents=True)
    (rtl / "facts.json").write_text("{}")
    case = tmp_path / "numerical/a case"
    case.mkdir(parents=True)
    files = {role: case / name for role, name in {
        "bundle": "bundle.json", "pytorch": "program.pt2", "golden": "outputs.npz",
        "interface": "interface.mlir", "verification": "lowering.json",
    }.items()}
    for file in files.values():
        file.write_text("{}")
    write_pretty_json(files["verification"], {"units": {"chip": "spec_digest"}})
    timing = tmp_path / "timing.json"
    write_pretty_json(timing, {"engine": "spike", "cycles": 10})
    corpus = tmp_path / "functional-corpus.json"
    write_pretty_json(corpus, {"programs": [{
        "program": "forward", "group": "numerical/a case",
        "sha256": {role: sha256_file(file) for role, file in files.items()},
        **{role: file.relative_to(tmp_path).as_posix() for role, file in files.items()},
    }]})
    write_pretty_json(tmp_path / "experiment-inputs.json", {
        "targets": {"chip": {"spec": [],
                             "native_checks": [{"path": timing.name, "sha256": sha256_file(timing)}]}},
        "functional_corpus": {"path": corpus.name, "sha256": sha256_file(corpus)},
    })

    assert publish(tmp_path) == [repository / "PREPARED.md"]
    index = repository / "tests/kernel/functional.json"
    program, = json.loads(index.read_text())["programs"]
    assert (index.parent / program["interface"]).resolve() == files["interface"]
    assert "a%20case/interface.mlir" in index.with_name("README.md").read_text()
    assert "facts.json" in (repository / "rtl/README.md").read_text()
    tree = (repository / "experiment/repository-tree.txt").read_text()
    assert "PREPARED.md" in tree
    assert all(f"{scope}/" in tree for scope in ("aten", "op", "kernel", "layer", "model"))
    assert all((repository / "tests" / scope / "perf.json").is_file()
               for scope in ("op", "kernel", "layer", "model"))
    (measurement,) = json.loads(index.with_name("perf.json").read_text())["measurements"]
    assert (index.parent / measurement["path"]).resolve() == timing
    assert measurement["sha256"] == sha256_file(timing)
    assert not (repository / "tests/aten/perf.json").exists()
    (indexed,) = json.loads((repository / "tests/index.json").read_text())["programs"]
    assert indexed["scope"] == "kernel"
    assert (repository / "tests" / indexed["interface"]).resolve() == files["interface"]
    assert publish(tmp_path) == [repository / "PREPARED.md"]
    assert (repository / "README.md").read_text().count("(PREPARED.md)") == 1


def test_study_gate_indexes_source_and_requires_pinned_target(tmp_path):
    repository = tmp_path / "chip"
    create(repository, target="chip", flavor="xdsl", levels=["tile", "isa"], input="merlin.placed")
    declaration = tmp_path / "program.py"
    declaration.write_text("def forward(x):\n    return x\n")
    functional = tmp_path / "functional.json"
    write_pretty_json(functional, {
        "schema": "merlin.functional_gate.v1", "target": "chip", "selected": ["op/head"],
        "design_sha256": "design", "facts_sha256": "facts", "full_cases": {
            "op/head": {"family": "op", "placement": "host", "artifacts": {
                "declaration": {"path": declaration.name, "sha256": sha256_file(declaration)},
            }},
        },
    })
    timing = tmp_path / "timing.json"
    measured = {"schema": "merlin.measured_performance_gate.v1", "target": "chip", "selected_cases": [],
                "design_sha256": "design", "facts_sha256": "facts"}
    write_pretty_json(timing, measured | {"gate_sha256": canonical_sha256(measured)})
    page = publish_study_tests(repository, functional=functional, performance=timing)
    assert "../op/study-functional.md" in page.read_text()
    index = repository / "tests/op/study-functional.json"
    case = json.loads(index.read_text())["cases"]["op/head"]
    assert case["selected"]
    copied = index.parent / case["artifacts"]["declaration"]["path"]
    assert copied.is_relative_to(repository) and copied.read_bytes() == declaration.read_bytes()
    write_pretty_json(timing, measured | {"gate_sha256": "different"})
    with raises(ValueError, contains="performance gate digest"):
        publish_study_tests(repository, functional=functional, performance=timing)


def test_cca_inventory_uses_recorded_inputs_instead_of_target_conventions(tmp_path):
    from merlin.oot.repository.prepared_kernels import inventory, publish_kernels, record_fixtures

    run = tmp_path / "capture"
    folder = run / "nonstandard"
    folder.mkdir(parents=True)
    source, obj = run / "example.S", folder / "assembled.o"
    source.write_text("ret")
    obj.write_bytes(b"fixture")
    write_pretty_json(folder / "lifted.json", {
        "target": {"design": "array"}, "program": {"sha256": sha256_file(obj)},
    })
    index = record_fixtures(run, "array", source, {"checked": obj})
    assert str(run) not in index.read_text()
    publish_kernels(tmp_path / "oot", "array", run)
    assert "checked/assembled.o" in inventory(tmp_path / "oot")
    obj.write_bytes(b"changed")
    with raises(ValueError, contains="differs from its recorded digest"):
        publish_kernels(tmp_path / "changed", "array", run)
    record = json.loads(index.read_text())
    record["fixtures"][0]["input"] = "../outside"
    (tmp_path / "outside").write_bytes(b"fixture")
    write_pretty_json(index, record)
    with raises(ValueError, contains="escapes the run"):
        publish_kernels(tmp_path / "invalid", "array", run)


def test_batch_publication_checks_spec_identity_and_generated_data(tmp_path):
    from merlin.oot.repository.prepared_kernels import inventory, publish_kernels, record_batch

    files = {key: tmp_path / filename for key, filename in {
        "source": "example.c", "input": "object.elf", "lift": "lifted.json",
        "license": "LICENSE", "data": "inputs.h",
    }.items()}
    for key, path in files.items():
        path.write_text(key)
    write_pretty_json(files["lift"], {
        "target": {"design": "rtl-name", "spec": {"target": "unit"}},
        "program": {"sha256": sha256_file(files["input"])},
    })
    record_batch(tmp_path, "unit", {"example": files})
    publish_kernels(tmp_path / "oot", "unit", tmp_path)
    assert {"example/inputs.h", "example/LICENSE"} <= inventory(tmp_path / "oot").keys()
    files["data"].write_text("replacement")
    with raises(ValueError, contains="differs from its recorded digest"):
        publish_kernels(tmp_path / "changed", "unit", tmp_path)
    record_batch(tmp_path, "other", {"example": files})
    with raises(ValueError, contains="does not match"):
        publish_kernels(tmp_path / "other", "other", tmp_path)
