"""Check a spec-derived recipe against an OOT's data-only numerical contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import hooks, manifest
from .scheme_contracts import SCHEMAS, design_contracts


def schemes_for(oot, design):
    """Read the numerical schemes published for this target and design revision."""
    root = Path(oot)
    backend = manifest.load(root)
    if backend.target != design.name:
        raise ValueError("OOT and design target differ")
    schemes = hooks.load_schemes(root, backend)
    if schemes.get("schema") in SCHEMAS and design.sha256 not in design_contracts(schemes):
        declared = ", ".join(sorted(schemes.get("designs", [schemes.get("design_sha256")])))
        raise ValueError("OOT numerical contracts were generated from a different design: "
                         f"{root / hooks.SCHEMES} declares {declared}, and the selected design is {design.sha256}")
    return schemes


def tile_recipe(oot, design, mapping):
    """The design defines the arithmetic. An OOT only attests to a recipe digest."""
    from merlin.compiler.interface.tiles import reference_recipe

    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping}")
    body = reference_recipe(design, mapping)
    problems = hooks.admit_recipe(schemes_for(oot, design), body)
    if problems:
        raise hooks.HookRefusal(problems)
    return body


def capture_section(oot, design, mapping, lhs, rhs, directory, *, full_reduction=False):
    """Publish a checked chain of seeded tiles without evaluating repository Python."""
    from merlin.testgen.quantization.seeded import capture

    selected = tile_recipe(oot, design, mapping)
    directory = Path(directory)
    if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise FileExistsError(f"quantization capture requires an empty output: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".quant-section-") as temporary:
        stage = Path(temporary) / "section"
        result = capture(design, mapping, lhs, rhs, stage, full_reduction=full_reduction)
        if json.loads((stage / "recipe.json").read_text()) != selected:
            raise ValueError("section capture used a different numerical recipe")
        stage.rename(directory)
    return result
