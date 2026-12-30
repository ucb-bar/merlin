"""Compare declared lane arithmetic with installed CPU ATen calls on every BF16 word."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from merlin.contracts.numerics.arithmetic import ScalarEvaluator, floating
from merlin.contracts.numerics.elementwise import reference_table

from .lane_probes import bounded_rows
from .lane_search import synthesize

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
    return evaluate.batch(np.arange(_WORDS, dtype=np.uint16)).astype("<u2")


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


def register_handoffs(design, mapping, sample, folder, lanes) -> list[dict]:
    """Probe a declared handoff using the exact BF16 results of the physical product."""
    from merlin.contracts.dataflow import handoffs
    from merlin.testgen.qualification.application import register_program
    from merlin.verification.command_stream import Abstained, Refuted

    sw = design.software
    flow = sw.get("dataflow")
    if not flow or lanes.get("design_sha256") != design.sha256:
        return []
    exact = {r["lane"]: r for r in lanes["rows"] if r["status"] == "exact" and "reference_sha256" in r}
    results = []
    for name, binding in sorted(sw.get("elementwise_mappings", {}).items()):
        edges = handoffs(flow, {mapping}, {name})
        rule = binding["semantics"]
        if not edges or rule not in exact:
            continue
        row = exact[rule]
        table = _reference(design.numerics, design.numerics["elementwise"][rule])
        digest = sha256(table.tobytes()).hexdigest()
        match = next((m for m in row["matches"] if m["guard"] == "all" and m["mismatches"] == 0
                      and m["source_sha256"] == digest), None)
        if match is None or digest != row["reference_sha256"]:
            raise ValueError("lane evidence disagrees with the complete BF16 table")
        output = table[sample.expected]
        changed = int(np.count_nonzero(output != sample.expected))
        item = {"consumer": name, "edges": edges, "source": match["source"], "table_sha256": digest,
                "changed_words": changed, "device_executed": False}
        results.append(item)
        if not changed:
            item.update(status="indistinguishable")
            continue
        directory = folder / f"handoff-{len(results) - 1:03d}"
        directory.mkdir(parents=True)
        lhs, rhs, initial = sample.packed
        try:
            probe = register_program(design, mapping, [(lhs, rhs)], sample.expected.tobytes(), directory,
                                     initial=initial, follow=(name, output.tobytes()))
        except (ValueError, Abstained, Refuted) as error:
            item.update(status="blocked", reason=str(error))
        else:
            item.update(status="predicted", directory=directory.name, probe=probe)
    return results


def qualify_lanes(design, *, max_candidates: int = 128, max_compositions: int = 8192) -> dict:
    """Validate at most max_candidates unary expressions on all 65,536 words.

    max_compositions limits the small-sample ranking stage. Pair and row probes
    stay separate. Every result requires independent compiler admission.
    """
    import torch
    from m2m.coverage import registry

    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if type(max_compositions) is not int or max_compositions < 0:
        raise ValueError("max_compositions must be a nonnegative integer")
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
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        terms, search = synthesize(registry(), x, references, max_candidates, max_compositions)
        report["search"] = search
        report["truncated"] = search["truncated"]
        for call in terms:
            source = call.source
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
