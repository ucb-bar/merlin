"""One physical mapping with an independent numerical reference."""

import os
from pathlib import Path

import pytest

pytest.importorskip("ml_dtypes")

from mxu0 import golden, inputs, verify


def test_order_and_operand_domain():
    a, w = inputs()
    assert golden(a, w)[:2] == b"\x00\x00"  # 256 + 1 - 256
    reordered_a = a[:1] + a[2:3] + a[1:2] + a[3:]
    reordered_w = w[:1] + w[2:3] + w[1:2] + w[3:]
    assert golden(reordered_a, reordered_w)[:2] == b"\x80\x3f"  # 256 - 256 + 1
    assert golden(bytes([0x07]) * 1024, w) == bytes(2048)  # device subnormal flush
    with pytest.raises(ValueError, match="exponent 15"):
        golden(bytes([0x78]) + a[1:], w)


def test_generated_mxu0_in_rust(tmp_path):
    oot = os.environ.get("MERLIN_TEST_ATLAS_OOT")
    if not oot or not os.environ.get("MERLIN_PENGUIN_MODEL"):
        pytest.skip("set MERLIN_TEST_ATLAS_OOT and the pinned Penguin bindings for real execution")
    report = verify(Path(oot), tmp_path / "mxu0")
    assert report["engine_build"]["pinned"]
    assert report["outcome"]["passed"] and report["checked_bf16_words"] == 1024


def test_device_layout_rejects_contract_mismatches_before_launch(tmp_path):
    from copy import deepcopy
    from dataclasses import replace

    from merlin.contracts import load_design
    from merlin.oot.grading.atlas_capsule import execute_tile

    design = Path(__file__).resolve().parents[1]
    spec = load_design(design / "spec")
    lhs, weights = inputs()
    expected = golden(lhs, weights)
    dest = tmp_path / "device"
    image = tmp_path / "program.bin"
    with pytest.raises(ValueError, match="byte count"):
        execute_tile(image, dest, lhs, weights, expected[:-2], design)
    software = deepcopy(spec.software)
    software["mappings"]["mxu0_matmul"]["tile"][0] //= 2
    with pytest.raises(ValueError, match="readout layout"):
        execute_tile(image, dest, lhs, weights, expected, design, spec=replace(spec, software=software))
    assert not dest.exists()


def test_captured_programs_in_penguin(tmp_path):
    atlas_bin = os.environ.get("MERLIN_TEST_ATLAS_BIN")
    if not atlas_bin:
        pytest.skip("set MERLIN_TEST_ATLAS_BIN and the pinned Penguin bindings")
    from penguin_capsules import study

    out = tmp_path / "capsules"
    results = study(Path(atlas_bin), out)
    for name in ("basic", "tail", "rounding"):
        assert results[name]["checked_words"] == 1024 and results[name]["engine_build"]["pinned"]
    assert [len(results["fusion"][name]) for name in ("two-tiles", "row-packed")] == [2, 1]
    assert results["fusion"]["distinct_weights_refused"]


def test_basic_capsule_grading_tier(tmp_path, monkeypatch):
    if not os.environ.get("MERLIN_PENGUIN_MODEL"):
        pytest.skip("set the pinned Penguin bindings for the standalone compiler test")
    import shutil

    import numpy as np
    from mxu0_loop import SPEC, prepare

    from merlin.agent.architect import Architect
    from merlin.agent.config import load_config
    from merlin.contracts import load_design
    from merlin.testgen.quantization.floating import capture

    monkeypatch.delenv("MERLIN_ATLAS_BIN", raising=False)
    design = load_design(SPEC)
    capsule, trial = tmp_path / "capsule", tmp_path / "trial"
    capture(design, "mxu0_matmul", capsule)
    prepare(capsule, trial)
    starter = trial / "starter"
    run = trial / "run"
    run.mkdir()
    grader = Architect(load_config(trial / "config.json", run_dir=run)).grader
    empty = grader.grade(starter, 0, run)
    assert not empty.passed and "MXU0 lowering required" in empty.summary

    shutil.copyfile(Path(__file__).with_name("mxu0_standalone.py"), starter / "tools/mapping.py")
    correct = grader.grade(starter, 1, run)
    assert correct.passed, correct.summary
    assert correct.metrics["checked_words"] == 1024 and correct.metrics["guard_bytes"] == 64

    with np.load(capsule / "tensors.npz") as data:
        tensors = dict(data)
    tensors["result_bf16"][0, 0] ^= 1
    np.savez(capsule / "tensors.npz", **tensors)
    wrong = grader.grade(starter, 2, run)
    assert not wrong.passed and "1 bytes differ" in wrong.summary


def test_row_pair_dispatches(tmp_path):
    """Compile the row pair once per policy/weight binding; count completed Penguin launches."""
    import json
    import shutil

    from mxu0_loop import SPEC, create_starter
    from penguin_capsules import row_dialect, run_rows
    from xdsl.parser import Parser

    from merlin.oot import designs
    from merlin.oot.grading.probe import _jail
    from merlin.oot.repository.driver import run_command
    from merlin.oot.repository.manifest import load
    from merlin.testgen.eqsat.rows import row_pair_program

    if not designs.env("MERLIN_PENGUIN_MODEL", SPEC.parent):
        pytest.skip("set the pinned Penguin bindings for row dispatch execution")

    repo = tmp_path / "oot"
    create_starter(repo)
    shutil.copyfile(Path(__file__).with_name("mxu0_standalone.py"), repo / "tools/mapping.py")
    tile, ctx = row_dialect(repo)
    template = Parser(ctx, (repo / "tests/tile/mxu0_matmul.mlir").read_text()).parse_module()
    product = next(op for op in template.walk() if isinstance(op, tile.Tile_mxu0_matmul))

    a, w = inputs()
    b, v = a[::-1], w[::-1]
    lhs_rows = golden(a, w)[1024:]
    shared = lhs_rows + golden(b, w)[:1024]
    distinct = lhs_rows + golden(b, v)[:1024]
    assert shared != distinct

    for policy, same_weight, expected_launches in (("source", True, 2), ("pack", True, 1), ("pack", False, 2)):
        name = f"{policy}-{'shared' if same_weight else 'distinct'}"
        folder = tmp_path / name
        folder.mkdir()
        source = folder / "input.mlir"
        source.write_text(str(row_pair_program(type(product), product, shared_rhs=same_weight)))
        out = folder / "compiled"
        out.mkdir()
        command = (*load(repo).compile, "--row-policy", policy)
        error = run_command(command, repo, {"input": str(source), "out": str(out)}, 90,
                            _jail(()), {"MERLIN_OOT_DESIGN": str(SPEC)})
        assert not error, f"{name}: {error}"
        record = json.loads((out / "compile.json").read_text())
        assert record["abi"] == "atlas.mxu0.rows"
        plan = Parser(ctx, (out / record["host_plan"]).read_text()).parse_module()
        plan.verify()
        args = (a, b, w) if same_weight else (a, b, w, v)
        actual, runs = run_rows(tile, plan, args, out / record["artifact"], folder)
        assert actual == (shared if same_weight else distinct), name
        assert len(runs) == expected_launches, name


def test_unavailable_sandbox_is_a_grader_setup_error(tmp_path, monkeypatch):
    import sys

    from merlin.oot.engines.declarations import ToolsMissing
    from merlin.oot.grading import atlas_capsule

    monkeypatch.setattr(atlas_capsule, "_jail", lambda _: [sys.executable, "-c", "raise SystemExit('no namespaces')"])
    with pytest.raises(ToolsMissing, match="compiler sandbox is unavailable"):
        atlas_capsule.grade(tmp_path, tmp_path / "case", tmp_path / "out", sandbox=True)
    assert not (tmp_path / "out").exists()


def test_grade_captured_workloads(tmp_path):
    """Check the five workload contracts and distinguish a correct but unfused compiler."""
    import json
    import shutil

    from mxu0_loop import SPEC, create_starter
    from mxu0_suite import prepare

    from merlin.oot import designs
    from merlin.oot.grading.atlas_capsule import grade

    if not designs.env("MERLIN_PENGUIN_MODEL", SPEC.parent):
        pytest.skip("set the pinned Penguin bindings to execute captured row plans")
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    repo = tmp_path / "compiler"
    create_starter(repo)
    shutil.copyfile(Path(__file__).with_name("mxu0_standalone.py"), repo / "tools/mapping.py")
    suite = tmp_path / "workloads"
    manifest = prepare(suite, seed=19, split=9, tail_mnk=(7, 11, 17))
    result = grade(repo, suite, tmp_path / "grade", sandbox=False, check_policy=True)
    assert result["checked_words"] == 4 * 1024 + 7 * 11
    tail = result["cases"]["tail"]
    assert tail["logical_mnk"] == [7, 11, 17] and tail["checked_words"] == 77 and tail["launches"] == 1
    assert tail["device"]["checked_words"] == 1024 and tail["device"]["guard_bytes"] == 64
    for name in ("basic", "rounding"):
        case = result["cases"][name]
        assert case["checked_words"] == 1024 and case["guard_bytes"] == 64
        assert case["checked_operand_bytes"] == 2048
        assert case["result_bindings"] == ["lhs_fp8", "rhs_fp8", "result_bf16"]
    for name, expected in (("shared", {"source": 2, "pack": 1}), ("distinct", {"pack": 2})):
        case = result["cases"][name]
        assert {policy: run["launches"] for policy, run in case["executions"].items()} == expected
        operand_bytes = 3072 if name == "shared" else 4096
        assert all(run["checked_operand_bytes"] == operand_bytes for run in case["executions"].values())

    driver = repo / "tools/compile.py"
    driver.rename(driver.with_name("original_driver.py"))
    # A compiler can hash its own binary correctly while reporting a different ISA stream.
    driver.write_text(
        "import hashlib, json, sys\nfrom pathlib import Path\nfrom original_driver import main\nmain()\n"
        "dest = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "image = dest / 'program.bin'\nwords = bytearray(image.read_bytes())\nwords[0] ^= 1\nimage.write_bytes(words)\n"
        "record = dest / 'compile.json'\ndata = json.loads(record.read_text())\n"
        "data['image_sha256'] = hashlib.sha256(words).hexdigest()\nrecord.write_text(json.dumps(data))\n"
    )
    with pytest.raises(ValueError, match="device image differs from the spec encoding"):
        grade(repo, suite / "basic", tmp_path / "wrong-image", sandbox=False)

    # A full tile and its guard bytes can be correct while the logical result begins one row too late.
    wrong_crop = """builtin.module {
      func.func @forward(%tile: tensor<32x32xbf16>) -> tensor<7x11xbf16> {
        %out = tensor.extract_slice %tile[1, 0] [7, 11] [1, 1] : tensor<32x32xbf16> to tensor<7x11xbf16>
        func.return %out : tensor<7x11xbf16>
      }
    }"""
    driver.write_text("from pathlib import Path\nimport sys\nfrom original_driver import main\nmain()\n"
                      f"(Path(sys.argv[sys.argv.index('--out') + 1]) / 'result.mlir').write_text({wrong_crop!r})\n")
    # Early suites also froze a logical tail before the manifest had explicit origins.
    legacy = {"schema": "merlin.atlas.mxu0_suite.v1", "design_sha256": manifest["design_sha256"],
              "cases": manifest["cases"]}
    (suite / "suite.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="tail: compiled tail crop differs"):
        grade(repo, suite, tmp_path / "wrong-crop", sandbox=False)

    # This compiler produces the right result while ignoring the requested dispatch choice.
    driver.write_text("import sys\nfrom original_driver import main\n"
                      "sys.argv.extend(['--row-policy', 'source'])\nmain()\n")
    # In a standard index the directory is only a label, never a dispatch selector.
    indexed = tmp_path / "indexed"
    source = shutil.copytree(suite / "shared", indexed / "projection")
    hashes = manifest["cases"]["shared"]
    index = {
        "schema": "merlin.oot.capsules.v1", "target": "atlas", "design_sha256": manifest["design_sha256"],
        "programs": [{"directory": "projection", "origin": manifest["origins"]["shared"],
                      "program_sha256": hashes["program.mlir"], "tensors_sha256": hashes["tensors.npz"]}],
    }
    (indexed / "index.json").write_text(json.dumps(index))
    normal = grade(repo, indexed, tmp_path / "legal-source", sandbox=False)
    run = normal["cases"]["projection"]["executions"]["default"]
    assert run["launches"] == 2
    assert run["tile_input_bytes"] == run["tile_output_bytes"] == 4096
    assert all(r["utilization"]["Matrix0"] > 0 for r in run["runs"])
    with pytest.raises(ValueError, match="pack: expected 1 MXU0 launches, observed 2"):
        grade(repo, suite / "shared", tmp_path / "always-source", sandbox=False, check_policy=True)

    (source / "tensors.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the frozen index"):
        grade(repo, indexed, tmp_path / "corrupt", sandbox=False)
    assert not (tmp_path / "corrupt").exists()

    del manifest["cases"]["tail"]
    (suite / "suite.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen workload manifest"):
        grade(repo, suite, tmp_path / "missing-tail", sandbox=False)


def test_declared_matrix_in_standard_index(tmp_path):
    """The application must reach Penguin, including every reduction panel and live output."""
    import shutil

    import numpy as np
    from mxu0_loop import SPEC, create_starter

    from merlin.contracts import load_design
    from merlin.oot.grading.atlas_capsule import grade
    from merlin.testgen.capsules import write_capsules

    if not os.environ.get("MERLIN_PENGUIN_MODEL"):
        pytest.skip("set the pinned Penguin binding to execute the matrix workload")
    pytest.importorskip("m2m")
    pytest.importorskip("torchao.float8.float8_utils")
    design = load_design(SPEC)
    repo = tmp_path / "compiler"
    create_starter(repo)
    shutil.copyfile(Path(__file__).with_name("mxu0_standalone.py"), repo / "tools/mapping.py")
    index = write_capsules(design, repo)
    root = repo / "tests/capsules"
    result = grade(repo, root, tmp_path / "grade", sandbox=False)
    for case in design.application["matmuls"]:
        if case["mapping"] != "mxu0_matmul":
            continue
        name, = (c["directory"] for c in index["programs"] if c["origin"].get("application_case") == case["name"])
        report = result["cases"][name]
        assert report["checked_fp32_words"] == case["m"] * case["n"]
        assert report["device"]["utilization"]["Matrix0"] > 0
        actual = np.fromfile(tmp_path / "grade" / name / "output.fp32le", dtype="<u4")
        assert actual.size == report["checked_fp32_words"]
