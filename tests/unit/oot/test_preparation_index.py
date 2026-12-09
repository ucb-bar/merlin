import json

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.repository.preparation import publish
from merlin.oot.repository.scaffold import create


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
    corpus = tmp_path / "functional-corpus.json"
    write_pretty_json(corpus, {"programs": [{
        "program": "forward", "group": "numerical/a case",
        "sha256": {role: sha256_file(file) for role, file in files.items()},
        **{role: file.relative_to(tmp_path).as_posix() for role, file in files.items()},
    }]})
    write_pretty_json(tmp_path / "experiment-inputs.json", {
        "targets": {"chip": {"spec": []}},
        "functional_corpus": {"path": corpus.name, "sha256": sha256_file(corpus)},
    })

    assert publish(tmp_path) == [repository / "PREPARED.md"]
    index = repository / "tests/functional/index.json"
    program, = json.loads(index.read_text())["programs"]
    assert (index.parent / program["interface"]).resolve() == files["interface"]
    assert "a%20case/interface.mlir" in index.with_name("README.md").read_text()
    assert "facts.json" in (repository / "rtl/README.md").read_text()
    tree = (repository / "experiment/repository-tree.txt").read_text()
    assert "PREPARED.md" in tree and "functional/" in tree
    assert publish(tmp_path) == [repository / "PREPARED.md"]
    assert (repository / "README.md").read_text().count("(PREPARED.md)") == 1
