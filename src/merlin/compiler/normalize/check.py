"""Check that normalization changed no value: the independent interpreter on both programs.

The prepared program runs on the bundle's arguments and the normalized program on
the same arguments bound through its weight layouts. Every output must agree bit for
bit, and so must every recorded int8 conversion an output depends on. A conversion
no output reads is removed with the rest of the unread work; it is reported, not
compared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from merlin.compiler.normalize import Normalized


def _arguments(bundle_dir: Path, program: str) -> list[np.ndarray]:
    """The program's bound arguments in function order (goldens and conversions are not needed here)."""
    import json

    from merlin.verification.numerical import read_npz, read_safetensors

    record = next(p for p in json.loads((bundle_dir / "bundle.json").read_text())["programs"] if p["name"] == program)
    directory, files = bundle_dir / record["dir"], {}
    for row in record["arguments"]:
        if row["source"] not in files:
            path = directory / row["source"]
            files[row["source"]] = read_safetensors(path) if path.suffix == ".safetensors" else read_npz(path)
    return [files[row["source"]][row["key"]] for row in record["arguments"]]


def read_conversions(text: str, *, dialects=()) -> set[int]:
    """Indices of the recorded int8 conversions some result of the function depends on."""
    from xdsl.ir import Operation

    from merlin.compiler.frontend import ir

    function = ir.entry_function(ir.parse(text, dialects=dialects))
    block = function.body.block
    live, stack = set(), [block.last_op]
    while stack:
        op = stack.pop()
        if id(op) in live:
            continue
        live.add(id(op))
        values = [*op.operands, *(v for region in op.regions for inner in region.walk() for v in inner.operands)]
        stack.extend(v.owner for v in values if isinstance(v.owner, Operation) and v.owner.parent_block() is block)
    return {int(op.attributes["prov.int8_conversion"].value.data) for op in block.ops
            if "prov.int8_conversion" in op.attributes and id(op) in live}


def check(bundle_dir: str | Path, prepared: Any, normalized: Normalized) -> dict[str, Any]:
    from merlin.verification import reference
    from merlin.verification.numerical import conversion_index

    arguments = _arguments(Path(bundle_dir), prepared.name)
    dialects = getattr(prepared, "dialects", ())

    def run(text: str, args: list[np.ndarray]) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
        conversions: dict[int, np.ndarray] = {}

        def observe(op, _index, results):
            if (k := conversion_index(op)) is not None:
                conversions[k] = np.array(results[0], copy=True)

        return reference.evaluate(reference.parse(text, dialects=dialects), args, observe=observe), conversions

    before, before_conv = run(prepared.prepared_text, arguments)
    after, after_conv = run(normalized.text, normalized.bind(arguments))
    outputs = [bool(np.array_equal(a, b, equal_nan=np.issubdtype(np.asarray(a).dtype, np.floating)))
               for a, b in zip(before, after, strict=True)]
    # The run above meets every conversion of the prepared program, so without one there is none to read.
    read = read_conversions(prepared.prepared_text, dialects=dialects) if before_conv else set()
    differing = sorted(k for k in read | (set(after_conv) & set(before_conv))
                       if k not in after_conv or not np.array_equal(before_conv[k], after_conv[k]))
    removed = sorted(set(before_conv) - set(after_conv) - read)
    return {"ok": all(outputs) and not differing and set(after_conv) <= set(before_conv),
            "outputs_bit_exact": outputs, "conversions": len(before_conv), "differing_conversions": differing[:20],
            "removed_unread_conversions": removed}


__all__ = ["check"]
