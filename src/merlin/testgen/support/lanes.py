"""Compare declared lane arithmetic with installed CPU ATen calls on every BF16 word."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from merlin.contracts.numerics.arithmetic import ScalarEvaluator, floating
from merlin.contracts.numerics.elementwise import reference_table

from .lane_probes import bounded_rows

_WORDS = 1 << 16
_BF16 = floating("bf16.raw", 16)


def _reference(numerics: dict, row: dict) -> np.ndarray:
    formats = numerics["formats"]
    if formats[row["format"]] != _BF16:
        raise ValueError("requires a BF16 input")
    if row["rounding"] == "table":
        return np.frombuffer(reference_table(row), dtype="<u2")
    function = numerics["functions"][row["function"]]
    if ("reduction" in row or formats[row["output"]] != _BF16
            or len(function["arguments"]) != 1 or list(function["arguments"][0][1:]) != [16, False]
            or list(function["result"]) != [16, False]):
        raise ValueError("requires one BF16 input and one BF16 result without a reduction")
    evaluate = ScalarEvaluator(function)
    return np.fromiter(map(evaluate, range(_WORDS)), dtype="<u2", count=_WORDS)


def _sources(inventory: dict) -> dict:
    """Functional, deterministic unary pointwise calls plus a small expression grammar."""
    import torch

    calls = {}
    for key in sorted(inventory):
        _, name, overload = key.split(".")
        op = getattr(getattr(torch.ops.aten, name), overload)
        schema = op._schema
        args = schema.arguments
        if (torch.Tag.pointwise in op.tags and torch.Tag.nondeterministic_seeded not in op.tags
                and not schema.is_mutable and args and not args[0].kwarg_only and str(args[0].type) == "Tensor"
                and all(a.has_default_value() for a in args[1:])
                and len(schema.returns) == 1 and str(schema.returns[0].type) == "Tensor"
                and not any(a.alias_info for a in [*args, *schema.returns])):
            calls[f"{key}(x)"] = op

    aten = torch.ops.aten
    if "aten.mul.Tensor" in inventory:
        calls["aten.mul.Tensor(x, x)"] = lambda x: aten.mul.Tensor(x, x)
        calls["aten.mul.Tensor(aten.mul.Tensor(x, x), x)"] = lambda x: aten.mul.Tensor(aten.mul.Tensor(x, x), x)
    if {"aten.signbit.default", "aten.where.ScalarSelf"} <= inventory.keys():
        calls["aten.where.ScalarSelf(aten.signbit.default(x), 0.0, x)"] = (
            lambda x: aten.where.ScalarSelf(aten.signbit.default(x), 0.0, x))
    if {"aten.maximum.default", "aten.zeros_like.default"} <= inventory.keys():
        calls["aten.maximum.default(x, aten.zeros_like.default(x))"] = (
            lambda x: aten.maximum.default(x, aten.zeros_like.default(x)))
    if {"aten.sqrt.default", "aten.abs.default"} <= inventory.keys():
        calls["aten.sqrt.default(aten.abs.default(x))"] = lambda x: aten.sqrt.default(aten.abs.default(x))
    return calls


def _compare(expected: np.ndarray, actual: np.ndarray, guards: dict) -> dict:
    different = actual != expected
    count = int(np.count_nonzero(different))
    if not count:
        return {"mismatches": 0, "guard": "all", "counterexample": None}
    first = int(different.argmax())
    guard = next((name for name, mask in guards.items() if not (mask & different).any()), None)
    return {"mismatches": count, "guard": guard, "counterexample": {
        "input": first, "reference": int(expected[first]), "source": int(actual[first]),
    }}


def qualify_lanes(design, *, max_candidates: int = 128) -> dict:
    """Certify raw output words for this CPU invocation, independently of compiler admission."""
    import torch
    from m2m.coverage import registry

    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    report = {
        "schema": "merlin.testgen.lane_equivalence.v1", "design_sha256": design.sha256,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_version": str(torch.__version__), "device_status": "requires_separate_admission",
        "domain_words": _WORDS, "candidates_tested": 0, "rows": [], "truncated": False, "excluded": {},
        "execution": "CPU ATen, exhaustive unary BF16 words in ascending order, sampled pairs and reductions",
    }
    references = []
    for name, rule in sorted(design.numerics.get("elementwise", {}).items()):
        if rule["rounding"] not in ("table", "function"):
            continue
        row = {"lane": name, "status": "refused", "matches": [], "refusals": []}
        report["rows"].append(row)
        try:
            expected = _reference(design.numerics, rule)
        except ValueError as error:
            row["reason"] = str(error)
            continue
        row["reference_sha256"] = sha256(expected.tobytes()).hexdigest()
        references.append((row, expected))
    report["rows"].extend(bounded_rows(design))
    if not references:
        return report

    words = np.arange(_WORDS, dtype=np.uint16)
    finite = (words & 0x7fff) < 0x7f80
    guards = {"finite": finite, "finite_except_negative_zero": finite & (words != 0x8000),
              "finite_sign_clear": words < 0x7f80}
    report["guard_words"] = {"all": _WORDS, **{name: int(mask.sum()) for name, mask in guards.items()}}
    x = torch.from_numpy(words).view(torch.bfloat16)
    sources = _sources(registry())
    report["truncated"] = len(sources) > max_candidates
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        for source, call in list(sources.items())[:max_candidates]:
            try:
                output = call(x)
            except (RuntimeError, TypeError, ValueError) as error:
                report["excluded"][source] = type(error).__name__
                continue
            if not isinstance(output, torch.Tensor) or output.dtype != x.dtype or output.shape != x.shape:
                report["excluded"][source] = "other_result_signature"
                continue
            actual = output.view(torch.uint16).numpy().astype("<u2", copy=False)
            digest = sha256(actual.tobytes()).hexdigest()
            report["candidates_tested"] += 1
            for row, expected in references:
                result = {"source": source, "source_sha256": digest, **_compare(expected, actual, guards)}
                if result["guard"]:
                    row["matches"].append(result)
                else:
                    row["refusals"].append(result)

    for row, _ in references:
        # Record the closest refusal and any misleading same-name overload.
        failures = sorted(row["refusals"], key=lambda r: r["mismatches"])
        row["refusals"] = [r for i, r in enumerate(failures)
                           if i == 0 or r["source"].startswith(f"aten.{row['lane']}.")]
        if row["matches"]:
            row["matches"].sort(key=lambda r: -report["guard_words"][r["guard"]])
            row["status"] = "exact" if row["matches"][0]["guard"] == "all" else "guarded"
        else:
            row["reason"] = "no tested source agreed on a declared domain"
    return report
