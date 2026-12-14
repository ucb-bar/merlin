"""Make a repository importable as ``<target>_mlir`` without installing it.

``dialect/``, ``conversion/`` and ``global-opt/`` become ``<target>_mlir.dialect``,
``.conversion`` and ``.global_opt``, the same names ``pyproject.toml`` installs. A
composed repository installs its base the same way, under the base's own name.
"""

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(root=ROOT, target=None):
    import json

    root = Path(root)
    target = target or json.loads((root / "merlin-oot.json").read_text())["target"]
    package = f"{target}_mlir"
    if package in sys.modules:
        return package
    top = types.ModuleType(package)
    top.__path__ = []
    sys.modules[package] = top
    for name, directory in (("dialect", "dialect"), ("conversion", "conversion"), ("global_opt", "global-opt")):
        module = types.ModuleType(f"{package}.{name}")
        module.__path__ = [str(root / directory)]
        sys.modules[module.__name__] = module
        setattr(top, name, module)
    return package
