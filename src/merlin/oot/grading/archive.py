"""Pinned historical measurement metadata for benchmark replay."""
import json

from merlin.contracts.authored import _DESIGNS, bundled_designs


def study(file):
    """Resolve an archived study by dataset, without target selection by convention."""
    if not all(part.isidentifier() for part in file.split("-")):
        raise ValueError("invalid study identifier")

    paths = [_DESIGNS / name / "provenance" / (file + ".json") for name in bundled_designs()]
    found = [p for p in paths if p.is_file() and not p.is_symlink() and not p.parent.is_symlink()]
    if len(found) != 1:
        raise ValueError(f"expected exactly one bundled {file!r} dataset")
    return json.loads(found[0].read_bytes()) | {"target": found[0].parents[1].name}


ARCHIVE = study("benchmark-inputs")
