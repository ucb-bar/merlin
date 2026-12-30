import json

import pytest

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.verification.optimization_ranking import analyze
from merlin.verification.ranking_study import variants


def test_pass_omissions_require_unique_names(tmp_path):
    repo = tmp_path / "compiler"
    pipeline = "dialect/transforms/pipeline.json"
    (repo / pipeline).parent.mkdir(parents=True)
    write_pretty_json(repo / pipeline, {"passes": [{"name": "x"}, {"name": "y"}]})
    with pytest.raises(ValueError, match="exactly one"):
        variants(repo, tmp_path / "bad", {"variant": "missing"})
    package = (repo / pipeline).parent / "passes" / "independent"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("def run(text): return text\n")
    registration = package / "pass.json"
    write_pretty_json(registration, {"name": "z", "after": "isa", "order": 10})
    variants(repo, tmp_path / "ok", {"one": "x", "two": "y", "three": "z"})
    assert not (tmp_path / "ok/three" / registration.relative_to(repo)).exists()
    assert (tmp_path / "ok/three" / pipeline).read_bytes() == (repo / pipeline).read_bytes()
    assert (tmp_path / "ok/full" / registration.relative_to(repo)).read_bytes() == registration.read_bytes()
    for arm, names in [("one", ["y"]), ("two", ["x"]), ("full", ["x", "y"])]:
        actual = json.loads((tmp_path / "ok" / arm / pipeline).read_text())
        assert [p["name"] for p in actual["passes"]] == names


def test_rank_reversal_unchanged_code_and_tamper(tmp_path):
    engines = ["model", "rtl"]
    for arm, blob, predicted, cycles in [
        ("full", b"A", 9, 11),
        ("a", b"B", 10, 10),
        ("b", b"A", 9, 11),
    ]:
        write_pretty_json(
            tmp_path / f"{arm}.json",
            {"programs": [{"name": "x"}], "passed": True, "seed": 5},
        )
        build = tmp_path / "rank" / arm / "x"
        (build / "compile").mkdir(parents=True)
        (build / "harness.c").write_text("same")
        (build / "compile/input.interface.mlir").write_text("same")
        binary = build / "x.elf"
        binary.write_bytes(blob)
        digest = sha256_file(binary)
        for path in [tmp_path / "replayed" / arm / "x", tmp_path / "cost" / digest]:
            runs = []
            for name, count in zip(engines, (predicted, cycles), strict=True):
                (path / name).mkdir(parents=True, exist_ok=True)
                (path / name / "x.elf").write_bytes(blob)
                runs.append(
                    {
                        "engine": name,
                        "passed": True,
                        "timed_cycles": count,
                        "execution_seconds": 0.1,
                        "fidelity": "cycle-approx"
                        if name == "model"
                        else "cycle-accurate",
                        "engine_build": {"pinned": True, "sha256": {"model": "m"}},
                        "profile": {
                            "timing_complete": True,
                            "estimated_cycles": count,
                            "model_sha256": "m",
                        },
                    }
                )
            write_pretty_json(
                path / "elf-replay.json", {"elf_sha256": digest, "runs": runs}
            )

    args = {"control": "full", "ablations": ["a", "b"], "engines": engines}
    pairs, choices = analyze(tmp_path, **args)
    assert not pairs[0]["agree"] and pairs[1]["status"] == "unchanged"
    assert choices[0]["regret_pct"] == pytest.approx(10)
    (build / "harness.c").write_text("other")
    with pytest.raises(ValueError, match="different inputs"):
        analyze(tmp_path, **args)
    (build / "harness.c").write_text("same")
    (tmp_path / "replayed/b/x/rtl/x.elf").write_bytes(b"B")
    with pytest.raises(ValueError, match="invalid replay"):
        analyze(tmp_path, **args)
