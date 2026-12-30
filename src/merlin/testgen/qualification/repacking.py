"""Check an update-sized packing against direct byte codes with one scale per panel."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from merlin.common.digest import sha256_bytes
from merlin.contracts.numerics.continuation import ReductionOrder
from merlin.contracts.views import Record

Panel = tuple[bytes, bytes]
Codes = NDArray[np.uint8]


def _arrays(fold: ReductionOrder, panel: Panel) -> tuple[Codes, Codes]:
    width = fold.panel_k + 1
    if fold.scale_k != fold.panel_k or fold.operation != "add_scaled_partial":
        raise ValueError("requires one explicit scale per row or column of a panel")
    if any(not isinstance(p, bytes) or not p or len(p) % width for p in panel):
        raise ValueError("expected direct code bytes with one appended scale byte")
    a, b = panel
    return np.frombuffer(a, "u1").reshape(-1, width), np.frombuffer(b, "u1").reshape(width, -1)


def isolate_updates(fold: ReductionOrder, panels: Sequence[Panel]) -> Iterator[Panel]:
    """Test inputs for a zero-preserving direct code ABI. Never requantize a subpanel."""
    for panel in panels:
        a, b = _arrays(fold, panel)
        for start in range(0, fold.panel_k, fold.update_k):
            active = slice(start, start + fold.update_k)
            x, y = np.zeros_like(a), np.zeros_like(b)
            x[:, :fold.update_k], x[:, -1] = a[:, active], a[:, -1]
            y[:fold.update_k], y[-1] = b[active], b[-1]
            yield x.tobytes(), y.tobytes()


def verify_updates(fold: ReductionOrder, sources: Sequence[Panel], calls: Sequence[Panel]) -> Record:
    """Check actual inputs independently by removing padding and reconstructing the source."""
    per_panel = fold.panel_k // fold.update_k
    if not sources or len(calls) != len(sources) * per_panel:
        raise ValueError("expected exactly one returned tile per accumulator update")
    shape = tuple(map(len, sources[0]))
    for i, source in enumerate(sources):
        a, b = _arrays(fold, source)
        if tuple(map(len, source)) != shape:
            raise ValueError("inconsistent output geometry")
        for j, arg in enumerate(calls[i * per_panel:(i + 1) * per_panel]):
            x, y = _arrays(fold, arg)
            for before, after in ((a, x), (b.T, y.T)):
                width = fold.update_k
                if after.shape != before.shape or not np.array_equal(before[:, -1], after[:, -1]):
                    raise ValueError(f"panel {i} update {j} changed scale binding")
                if np.any(after[:, width:-1]):
                    raise ValueError(f"panel {i} update {j} has nonzero padding")
                if not np.array_equal(after[:, :width], before[:, j * width:(j + 1) * width]):
                    raise ValueError(f"panel {i} update {j} changed ordered operand codes")
    return {
        "scope": "direct_codes_and_scale_bytes", "updates": len(calls), "source_panels": len(sources),
        "payload_bytes": sum(shape) * len(calls), "source_bytes": sum(shape) * len(sources),
        "operands": [[sha256_bytes(a), sha256_bytes(b)] for a, b in calls],
    }
