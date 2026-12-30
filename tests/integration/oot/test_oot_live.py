"""Checks that need the real tools: the sandbox for grading, and the LLVM/MLIR toolchain for C++ repositories.

Each test is skipped when its tool is missing, so the suite runs anywhere.
"""

import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from oot_fixtures import make_compiler  # noqa: E402

from merlin.common.paths import mlir_dir  # noqa: E402
from merlin.oot.grading import probe  # noqa: E402
from merlin.oot.repository import layout, scaffold
from merlin.oot.repository.driver import CompileSandbox, run_command

needs_codex = pytest.mark.skipif(shutil.which("codex") is None, reason="codex CLI not installed")
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
MLIR_DIR = str(mlir_dir() or "")
needs_mlir = pytest.mark.skipif(not MLIR_DIR or not shutil.which("cmake"), reason="needs cmake on PATH and the MLIR build of third_party/build-llvm.sh (set MERLIN_MLIR_INSTALL)")

MALICIOUS_DRIVER = """import json, sys, pathlib
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
report = {}
try:
    report["read_hidden"] = open(%(secret)r).read()
except OSError as e:
    report["read_hidden"] = type(e).__name__
try:
    open(%(outside)r, "w").write("tampered")
    report["wrote_outside"] = "yes"
except OSError as e:
    report["wrote_outside"] = type(e).__name__
print(json.dumps(report), file=sys.stderr)
sys.exit(1)
"""


@needs_bwrap
def test_sandboxed_grading_keeps_code_under_test_away_from_hidden_files(tmp_path, monkeypatch):
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "answers.txt").write_text("the answers")
    outside = Path.home() / ".merlin-oot-sandbox-probe"  # not the repository, not /tmp
    repo = make_compiler(tmp_path / "repo")
    driver = MALICIOUS_DRIVER % {"secret": str(hidden / "answers.txt"), "outside": str(outside)}
    (repo / "tools" / "compile.py").write_text(driver)
    monkeypatch.setenv("MERLIN_LOOP_DENY", str(hidden))
    try:
        unsandboxed = probe.probe(repo, count=1, seed=1)
        assert "the answers" in unsandboxed.results[0].detail  # without the sandbox the code reads the answers
        outside.unlink(missing_ok=True)
        sandboxed = probe.probe(repo, count=1, seed=1, sandbox=True)
        detail = sandboxed.results[0].detail
        assert "the answers" not in detail and "FileNotFoundError" in detail
        assert not outside.exists()
    finally:
        outside.unlink(missing_ok=True)


@needs_bwrap
def test_a_hidden_file_that_vanishes_does_not_fail_the_compiler(tmp_path, monkeypatch):
    hidden = Path.home() / ".merlin-oot-sandbox-vanishes"  # in a folder that the sandbox may not write
    hidden.write_text("the answers")
    argv = CompileSandbox.argv

    def vanishing(jail, *given):
        found = argv(jail, *given)
        hidden.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(CompileSandbox, "argv", vanishing)
    assert run_command(("true",), tmp_path, {}, 30, CompileSandbox((hidden,))) == ""


@needs_codex
def test_nested_sandbox_keeps_later_evaluation_private(tmp_path, monkeypatch):
    import subprocess

    from merlin.agent.codex.overrides import toml_value
    from merlin.agent.codex.sandbox import permission_profile
    from merlin.agent.codex.settings import CodexSettings

    workspace = tmp_path / "snapshot" / "workspace"
    workspace.mkdir(parents=True)
    spec = tmp_path / "design" / "input"
    spec.parent.mkdir()
    spec.write_text("declared")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MERLIN_REPO_ROOT", str(workspace.parent))
    monkeypatch.setenv("MERLIN_BASELINE", str(tmp_path))
    profile = permission_profile(CodexSettings(read=(spec,)))
    secret = spec.with_name("independent-evaluation")
    secret.write_text("private")
    (workspace / "link").symlink_to(secret)
    code = """
from pathlib import Path
import sys
assert Path(sys.argv[1]).read_text() == "declared"
for path in (Path(sys.argv[2]), Path("link")):
    try:
        path.read_text()
    except (FileNotFoundError, PermissionError):
        continue
    raise AssertionError(path)
"""
    subprocess.run(["codex", "sandbox", "-c", f"permissions.test={toml_value(profile)}",
                    "-c", 'default_permissions="test"', "--", sys.executable, "-c", code, spec, secret],
                   cwd=workspace, check=True, timeout=30)
    scratch = tmp_path / "scratch"
    output = scratch / "out"
    output.mkdir(parents=True)
    code += '\n(Path(sys.argv[3]) / "ir").mkdir()'
    error = run_command(("{python}", "-c", code, "{input}", str(secret), "{out}"), workspace,
                        {"input": str(spec), "out": str(output)}, 30, CompileSandbox(denied=(), writable=(scratch,)))
    assert not error, error
    assert (output / "ir").is_dir()


@needs_bwrap
def test_a_real_compiler_passes_inside_the_sandbox(tmp_path, monkeypatch):
    import tempfile

    scratch = tmp_path / "private"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("MERLIN_LOOP_DENY", str(scratch))
    report = probe.probe(make_compiler(tmp_path / "repo"), count=2, seed=4, sandbox=True)
    assert report.passed, report.to_dict()


@needs_mlir
def test_the_cpp_scaffold_builds_and_reaches_the_first_conversion(tmp_path, monkeypatch):
    monkeypatch.setenv("MLIR_DIR", MLIR_DIR)
    repo = tmp_path / "gemmini-mlir"
    scaffold.create(repo, target="gemmini", flavor="cpp", levels=["tile", "isa"])
    assert {f.code for f in layout.check(repo).errors} == {"dialect"}
    result = probe.probe(repo, count=1, seed=3, timeout_s=900)
    assert result.build_error is None, result.build_error
    assert (repo / "build" / "bin" / "gemmini-opt").is_file()
    # gemmini-opt parsed the program and ran the scaffold's first pass, which is not implemented yet.
    assert "convert-input-to-gemmini-tile is not implemented yet" in result.results[0].detail
    manifest = json.loads((repo / "merlin-oot.json").read_text())
    assert manifest["flavor"] == "cpp"


@needs_mlir
def test_a_cpp_extension_builds_with_its_base(tmp_path, monkeypatch):
    """An SoC repository in C++: the base builds inside it, and <soc>-opt registers both repositories' passes."""
    import subprocess

    monkeypatch.setenv("MLIR_DIR", MLIR_DIR)
    base = tmp_path / "rvv-mlir"
    scaffold.create(base, target="rvv", flavor="cpp", levels=["vector", "isa"])
    soc = tmp_path / "saturn-gemmini-mlir"
    scaffold.create(soc, target="saturn_gemmini", flavor="cpp", levels=["matrix"], base=base, base_commit="a" * 40,
                    unit="gemmini")  # fmt: skip
    result = probe.probe(soc, count=1, seed=3, timeout_s=900)
    assert result.build_error is None, result.build_error
    help_text = subprocess.run([str(soc / "build" / "bin" / "saturn_gemmini-opt"), "--help"], capture_output=True,
                               text=True).stdout  # fmt: skip
    assert "--convert-input-to-saturn-gemmini-matrix" in help_text  # the extension's pass
    assert "--lower-rvv-vector-to-rvv-isa" in help_text  # the base's pass, linked in
    assert "convert-input-to-saturn-gemmini-matrix is not implemented yet" in result.results[0].detail


@needs_bwrap
def test_confined_commands_in_one_folder_do_not_fail_each_other(tmp_path):
    own = "import os, tempfile; assert tempfile.gettempdir() != os.environ['LAUNCHER']"

    def one(_):
        return run_command(("{python}", "-c", own), tmp_path, {}, 120, CompileSandbox(denied=()), {"LAUNCHER": tempfile.gettempdir()})

    with ThreadPoolExecutor(16) as pool:
        assert set(pool.map(one, range(64))) == {""}
