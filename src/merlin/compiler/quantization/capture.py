"""Verify the policy a model2MLIR PT2E capture recorded against the requested experiment."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256


def check_capture(directory, selected, *, workload, phases=None):
    """Check recipe contents, policy digest, workload identity and ordered phase roster."""
    directory = Path(directory)
    manifest = json.loads((directory / "bundle.json").read_text())
    if manifest.get("format") != "int8" or manifest.get("workload", {}).get("name") != workload:
        raise ValueError(f"captured bundle differs from the requested int8 workload {workload!r}")
    reference = manifest.get("quantization", {}).get("recipe", {})
    if reference.get("path") != "recipe.json" or reference.get("schema") != "quant_recipe":
        raise ValueError("captured bundle does not pin a PT2E recipe.json")
    stored = json.loads((directory / "recipe.json").read_text())
    if stored != selected:
        raise ValueError("capture did not use the selected recipe")
    digest = canonical_sha256({k: v for k, v in stored.items() if k not in {"why", "recipe_sha256"}})
    if digest != reference.get("sha256") or digest != stored.get("recipe_sha256"):
        raise ValueError("captured recipe digest differs from its numerical policy")
    if phases is not None and [p["name"] for p in manifest["programs"]] != list(phases):
        raise ValueError("the captured programs are not the phases the application lists, in the same order")
    return manifest
