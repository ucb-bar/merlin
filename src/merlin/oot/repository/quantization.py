"""Load the numerical recipe and section capture supplied by an explicitly selected OOT."""

import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from . import hooks, manifest
from .scheme_contracts import SCHEMAS, design_contracts


def schemes_for(oot, design):
    """Read the numerical schemes published for this target and design revision."""
    root = Path(oot)
    backend = manifest.load(root)
    if backend.target != design.name:
        raise ValueError("quantization provider and design target differ")
    schemes = hooks.load_schemes(root, backend)
    if schemes.get("schema") in SCHEMAS and design.sha256 not in design_contracts(schemes):
        declared = ", ".join(sorted(schemes.get("designs", [schemes.get("design_sha256")])))
        raise ValueError("OOT numerical contracts were generated from a different design: "
                         f"{root / hooks.SCHEMES} declares {declared}, and the selected design is {design.sha256}")
    return schemes


class QuantizationProvider:
    """An OOT may implement recipe_for, capture_section and optionally capture_full_reduction."""

    def __init__(self, oot, design):
        self.root = Path(oot).resolve()
        self.design = design
        self.schemes = schemes_for(self.root, design)
        provider = self.root / "global-opt/quantization/capture.py"
        if not provider.is_file():
            raise ValueError(f"OOT has no quantization capture provider at {provider}")
        self._functions = run_path(str(provider))

    def _function(self, name):
        function = self._functions.get(name)
        if not callable(function):
            raise ValueError(f"OOT quantization provider does not implement {name}")
        return function

    def recipe(self, mapping):
        if mapping not in self.design.software["mappings"]:
            raise ValueError(f"unknown design mapping {mapping}")
        body = self._function("recipe_for")(self.design, mapping)
        if not isinstance(body, dict) or (body.get("mapping"), body.get("design_sha256")) != (mapping, self.design.sha256):
            raise ValueError("OOT recipe does not identify the selected mapping and design")
        problems = hooks.admit_recipe(self.schemes, body)
        if problems:
            raise hooks.HookRefusal(problems)
        return body

    def capture(self, mapping, lhs, rhs, directory, *, full_reduction=False):
        """Publish a section only when the backend records the admitted recipe it used."""
        selected = self.recipe(mapping)
        capture = self._function("capture_full_reduction" if full_reduction else "capture_section")
        directory = Path(directory)
        if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
            raise FileExistsError(f"quantization capture requires an empty output: {directory}")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent, prefix=".quant-section-") as temporary:
            stage = Path(temporary) / "section"
            result = capture(self.root, self.design, mapping, lhs, rhs, stage)
            if json.loads((stage / "recipe.json").read_text()) != selected:
                raise ValueError("OOT section capture used a different numerical recipe")
            stage.rename(directory)
        return result
