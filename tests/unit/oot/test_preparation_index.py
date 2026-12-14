import json

from tests.assertions import raises

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.oot.repository.preparation import publish
from merlin.oot.repository.scaffold import create
from merlin.oot.repository.study_tests import publish_study_tests


def test_preparation_index_uses_the_lowering_target_and_relative_paths(tmp_path):
    repository = tmp_path / "oot/chip"
    create(repository, target="chip", flavor="xdsl", levels=["tile", "isa"], input="merlin_iface")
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
    create(repository, target="chip", flavor="xdsl", levels=["tile", "isa"], input="merlin_iface")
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
