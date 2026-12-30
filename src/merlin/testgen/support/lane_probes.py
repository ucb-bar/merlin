"""Bounded BF16 comparisons. A counterexample disproves equality, a sample cannot prove it."""

from hashlib import sha256

import numpy as np

from merlin.contracts.numerics.arithmetic import floating
from merlin.contracts.numerics.elementwise import BINARY, ROUNDED, ROWS
from merlin.verification.command_stream import Abstained
from merlin.verification.tile_numerics import evaluate

_BINARY = {"add": "add.Tensor", "subtract": "sub.Tensor", "multiply": "mul.Tensor",
           "maximum": "maximum.default", "minimum": "minimum.default"}
_ROWS = {"row_max_total_broadcast": "amax.default", "row_sum_f32_tree_broadcast": "sum.dim_IntList"}


def _samples(width: int) -> np.ndarray:
    # Zero, subnormals, ties near 1, large cancellation, infinities and NaN payloads of both signs.
    positive = np.array([0, 1, 0x7f, 0x80, 0x3b80, 0x3b81, 0x3f00, 0x3f80, 0x3f81,
                         0x4000, 0x4b80, 0x7f7f, 0x7f80, 0x7f81, 0x7fc0], dtype=np.uint16)
    edge = np.concatenate((positive, positive | 0x8000))
    pairs = np.stack(np.meshgrid(edge, edge, indexing="ij"), axis=-1).reshape(-1, 2)
    cases = np.tile(pairs, (1, width // 2))
    if width >= 4:
        cancellation = np.array([[0x4b80, 0x3f80, 0xcb80, 0x3f80],
                                 [0x4b80, 0xcb80, 0x3f80, 0x3f80]], dtype=np.uint16)
        cases = np.vstack((cases, np.pad(cancellation, ((0, 0), (0, width - 4)))))
    random = np.random.Generator(np.random.PCG64(0)).integers(65536, size=(1024, width), dtype=np.uint16)
    return np.vstack((cases, random))


def _digest(words: np.ndarray) -> str:
    return sha256(words.astype("<u2", copy=False).tobytes()).hexdigest()


def _probe(numerics: dict, rule: dict, op: str, width: int) -> dict:
    import torch

    if not 2 <= width <= 1024 or width & (width - 1):
        raise ValueError("requires a declared power-of-two width from 2 to 1024")
    words = _samples(width)
    reduction = op in ROWS
    args = [words] if reduction else list(np.hsplit(words, 2))
    result = evaluate(numerics, dict(rule, operations=[op]), args, args[0].shape)
    expected = result[:, 0]  # Every reduction output is broadcast across its row.
    checked = np.ones(len(words), dtype=bool)
    if op in ROUNDED or op == "row_sum_f32_tree_broadcast":
        nan = (expected & 0x7fff) > 0x7f80
        if "nan" in rule:
            expected = np.where(nan, rule["nan"], expected)
        else:
            checked &= ~nan

    name, overload = (_ROWS if reduction else _BINARY)[op].split(".")
    call = getattr(getattr(torch.ops.aten, name), overload)
    tensors = [torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16) for a in args]
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        out = call(tensors[0], [1], True).expand_as(tensors[0]) if reduction else call(*tensors)
    if out.dtype != torch.bfloat16 or out.shape != tensors[0].shape:
        raise ValueError("unexpected ATen result signature")
    actual = out.view(torch.uint16).numpy()[:, 0]
    different = (expected != actual) & checked
    finite = ((words & 0x7fff) < 0x7f80).all(axis=1) & checked

    def witness(mask):
        if not mask.any():
            return None
        i = int(mask.argmax())
        return {"inputs": words[i].tolist(), "reference": int(expected[i]), "source": int(actual[i])}

    return {
        "source": f"{call}(x, [1], True).expand_as(x)" if reduction else f"{call}(x, y)",
        "domain": "ordered BF16 edge pairs, cancellation for widths >= 4, 1024 random rows (PCG64 seed 0)",
        "width": width, "domain_bits": width * 16, "samples": len(words), "checked": int(checked.sum()),
        "excluded_unspecified_nan": int((~checked).sum()), "mismatches": int(different.sum()),
        "finite_inputs": int(finite.sum()), "finite_mismatches": int((different & finite).sum()),
        "input_sha256": _digest(words), "reference_sha256": _digest(expected[checked]),
        "source_sha256": _digest(actual[checked]), "counterexample": witness(different),
        "finite_counterexample": witness(different & finite),
    }


def bounded_rows(design) -> list[dict]:
    """Keep bounded results out of the equivalence matches consumed by graph matching."""
    rows = []
    for lane, rule in sorted(design.numerics.get("elementwise", {}).items()):
        for op in rule["operations"]:
            if op not in BINARY | ROWS or design.numerics["formats"][rule["format"]] != floating("bf16.raw", 16):
                continue
            widths = {2}
            if op in ROWS:
                mappings = design.software.get("elementwise_mappings", {}).values()
                widths = {m["columns"] for m in mappings if m["semantics"] == lane}
            for width in sorted(widths or {0}):
                row = {"lane": lane, "operation": op, "kind": "reduction" if op in ROWS else "binary",
                       "complete": False, "matches": [], "refusals": [], "status": "refused"}
                rows.append(row)
                try:
                    probe = row["probe"] = _probe(design.numerics, rule, op, width)
                except (Abstained, AttributeError, RuntimeError, TypeError, ValueError) as error:
                    row["reason"] = str(error)
                    continue
                row["status"] = "counterexample" if probe["mismatches"] else "sample_agreement"
    return rows
