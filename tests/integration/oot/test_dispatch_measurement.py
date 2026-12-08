"""Opt-in paired complete-program test of the OOT runner with two real RV64 implementations."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def make_raw_compiler(directory):
    """The existing single-GEMM CPU and Gemmini fixtures, selected by the measured placement."""
    sys.path.insert(0, str(ROOT / "tests/unit/oot"))
    try:
        from gemmini_fixture import make_gemmini_compiler
        from oot_fixtures import EMIT, PRODUCTS
    finally:
        sys.path.pop(0)
    repo = make_gemmini_compiler(directory)
    emitter = repo / "conversion/isa_to_llvm/__init__.py"
    device = emitter.read_text().replace("C_SOURCE", "DEVICE_SOURCE").replace("def emit(", "def device(")
    cpu = EMIT.replace("{product}", PRODUCTS["normal"]).replace("def emit(", "def host(")
    emitter.write_text(
        device
        + cpu
        + """
def emit(text, out):
    import json, os
    from pathlib import Path
    selection = json.loads(Path(os.environ['MERLIN_DISPATCH_SELECTION']).read_text())
    if selection['regions']:
        return device(text, out)
    return host(text, out)
"""
    )
    driver = repo / "tools/compile.py"
    driver.write_text(
        driver.read_text().replace(
            "    if artifact:",
            """    import os
    record["dispatch_trial_sha256"] = json.loads(Path(os.environ["MERLIN_DISPATCH_SELECTION"]).read_text())["trial_sha256"]
    if artifact:""",
        )
    )
    return repo


@pytest.mark.skipif(
    "MERLIN_TEST_DISPATCH_BUNDLE" not in os.environ,
    reason="requires a captured raw GEMM and target simulator",
)
def test_compare_real_compiled_arms(tmp_path, monkeypatch):
    from merlin.compiler.pipeline import lower
    from merlin.compiler.placement.experiment import DispatchRunner
    from merlin.contracts import load_design

    repo = make_raw_compiler(tmp_path / "compiler")
    monkeypatch.setenv("MERLIN_DISPATCH_OOT", str(repo))
    path = tmp_path / "measure_oot_dispatch.py"
    script = (ROOT / "tests/fixtures/oot/measure_dispatch.py").read_text()
    path.write_text(f"#!{sys.executable}\n" + script.split("\n", 1)[1])
    path.chmod(0o755)
    runner = DispatchRunner(path, budget=1, repeats=1)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}, "units": ["gemmini"]}}
    (result,) = lower(
        Path(os.environ["MERLIN_TEST_DISPATCH_BUNDLE"]),
        [load_design(ROOT / "examples/designs/gemmini/spec")],
        plan,
        dispatch_runner=runner,
    )
    samples = result.dispatch_search["comparisons"][0]["samples"]
    for arm in ("baseline", "candidate"):
        assert samples[arm][0]["exact"] and samples[arm][0]["elf_sha256"]
    assert samples["baseline"][0]["elf_sha256"] != samples["candidate"][0]["elf_sha256"]
