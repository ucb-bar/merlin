"""Run a library entry by name on program text, as a pipeline's ``"library"`` pass does."""

import json
from importlib import import_module
from inspect import signature
from pathlib import Path


def apply(name: str, text: str, design, unchanged: dict | None = None) -> str:
    """``text`` after the entry ``name``, for ``design``: a design or the directory it is in.

    ``unchanged`` gets, by routine, why an entry that reports it found nothing to do.
    """
    if isinstance(design, str | Path):
        from merlin.contracts import load_design

        design = load_design(Path(design))
    catalog = json.loads((Path(__file__).resolve().parents[2] / "catalog.json").read_text())["entries"]
    entry = next((row for row in catalog if row["id"] == name and row.get("interface") == "mlir"), None)
    if entry is None:
        raise ValueError(f"{name!r} is not a library entry over program text")
    module, function = entry["call"].split(":")
    run = getattr(import_module(module), function)
    return run(text, design, unchanged) if "unchanged" in signature(run).parameters else run(text, design)
