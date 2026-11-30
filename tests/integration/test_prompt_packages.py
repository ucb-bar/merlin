"""The distribution preserves both independently authored prompt collections."""

from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


def test_wheel_preserves_run_templates_and_optimization_guides(tmp_path):
    pytest.importorskip("setuptools", minversion="70.1")
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "NOTICE"):
        shutil.copyfile(root / name, source / name)
    collections = {
        "src/merlin/agent/prompts": "merlin/agent/prompts",
        "lib/prompts": "merlin/_optimization_prompts",
    }
    for directory in collections:
        shutil.copytree(root / directory, source / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for directory in ("src/merlin", "src/merlin/agent"):
        shutil.copyfile(root / directory / "__init__.py", source / directory / "__init__.py")

    subprocess.run([sys.executable, "-c", "from setuptools.build_meta import build_wheel; build_wheel('.')"],
                   cwd=source, capture_output=True, text=True, check=True)
    wheel, = source.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for directory, package in collections.items():
            for path in (source / directory).rglob("*"):
                if path.suffix in (".md", ".json"):
                    resource = f"{package}/{path.relative_to(source / directory).as_posix()}"
                    assert archive.read(resource) == path.read_bytes()
        assert not any(name.startswith("merlin/prompts/") for name in archive.namelist())
