"""Pinned historical measurement metadata for benchmark replay."""
import json

from merlin.contracts.authored import _DESIGNS, bundled_designs
from merlin.oot import designs


def _study_path(file):
    """Resolve an archived study by dataset, without target selection by convention."""
    if not all(part.isidentifier() for part in file.split("-")):
        raise ValueError("invalid study identifier")

    paths = [_DESIGNS / name / "provenance" / (file + ".json") for name in bundled_designs()]
    found = [p for p in paths if p.is_file() and not p.is_symlink() and not p.parent.is_symlink()]
    if len(found) != 1:
        raise ValueError(f"expected exactly one bundled {file!r} dataset")
    return found[0]


def _read(path):
    design = path.parents[1]
    record = json.loads(path.read_bytes()) | {"target": design.name}
    return {key: _configured(value, design) for key, value in record.items()}


def _configured(value, design):
    """A value only the host knows (``{"env": NAME}``, see ``merlin.oot.engines.declarations.configured``).

    Unset, it stays as declared, which equals nothing a platform reports.
    """
    if isinstance(value, dict) and set(value) == {"env"}:
        return designs.env(value["env"], design) or value
    return value


def study(file):
    return _read(_study_path(file))


def __getattr__(name):
    """``ARCHIVE_PATH`` and ``ARCHIVE``, found and read on first use and then kept."""
    if name not in ("ARCHIVE_PATH", "ARCHIVE"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    path = _study_path("benchmark-inputs")
    globals().update(ARCHIVE_PATH=path, ARCHIVE=_read(path))
    return globals()[name]
