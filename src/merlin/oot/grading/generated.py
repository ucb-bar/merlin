"""Whether a repository's generated machine dialect still matches its design's ISA (``merlin oot check``).

``merlin oot new --design`` (and ``merlin design machine``) write ``machine.json`` next to the
generated ``<target>_isa`` dialect, recording ``isa_sha256``: the hash of the target name and the
ISA view it was generated from (:func:`merlin.contracts.dialects.machine.isa_digest`). A design change that
leaves the ISA alone (a mapping, a numerical policy) keeps it valid. The ISA view includes each
instruction's ``compiler_use``, which the catalog carries, so a changed policy makes it stale too.
When the ISA changed, or the catalog records no ``isa_sha256``, the format check fails and says
how to regenerate it.
"""

from __future__ import annotations

import json
from pathlib import Path

CODE = "generated-isa"
SCHEMA = "merlin.machine"


def check_machine(repo: Path, manifest, design: Path | str | None = None) -> list[tuple[str, str, str]]:
    """``(severity, code, message)`` for every generated catalog of ``design``'s target whose ISA is stale.

    ``design`` is a design directory or its ``spec/``, else ``$MERLIN_OOT_DESIGN``; without one nothing
    is checked."""
    import os

    from merlin.contracts import load_design
    from merlin.contracts.dialects.machine import isa_digest
    from merlin.oot import designs
    from merlin.oot.grading.forbidden import spec_dir

    if manifest is None:
        return []
    spec = spec_dir(design if design is not None else os.environ.get(designs.ENV))
    if spec is None:
        return []
    loaded = load_design(spec)
    current = isa_digest(loaded)
    regenerate = (f"regenerate it with `merlin design machine {spec} --out <fresh directory>` and copy that "
                  f"directory's dialect/isa/ over the repository's, or scaffold anew with `merlin oot new "
                  f"--design {spec}`")
    findings = []
    for dialect in manifest.dialects:
        path = repo / dialect.path / "machine.json"
        try:
            catalog = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(catalog, dict) or catalog.get("schema") != SCHEMA or catalog.get("target") != loaded.name:
            continue
        where = path.relative_to(repo)
        recorded = catalog.get("isa_sha256")
        if recorded is None:
            findings.append(("error", CODE, f"{where} records no isa_sha256, so whether it matches the ISA of "
                                            f"{spec} ({current[:12]}) is unknown: {regenerate}"))
        elif recorded != current:
            findings.append(("error", CODE, f"{where} was generated from ISA {recorded[:12]}, but the ISA of {spec} "
                                            f"is now {current[:12]}: {regenerate}"))
    return findings


__all__ = ["CODE", "check_machine"]
