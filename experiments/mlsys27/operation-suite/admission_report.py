#!/usr/bin/env python3
"""Compare the stored device-operation list with what the target's declarations admit.

    admission_report.py --software-spec SPEC --facts FACTS --host-capabilities HOST [--programs CASES.jsonl ...]

Each captured program goes through the two existing screens: ``admission_plan`` for contractions and
``non_contraction_sites`` for everything else.  Both read the software spec, the selected contract and the facts.  An
operation then falls in one group:

- ``agree``: the list and the declarations give the same answer for every program of the operation.
- ``conflict``: a listed operation has a refused program, or an unlisted one has every program admitted.
- ``unknown``: a program holds work the screens do not judge, or a declaration does not settle it.

An operation with a refused and an unknown program is a conflict.  Unknown never means that the work belongs on the CPU.
Run with merlin's ``src`` on PYTHONPATH; ``MERLIN_TARGET_CONTRACT`` selects the contract.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

SUITE = Path(__file__).resolve().parent
#: Carriers of a program that are not work: its frame, its constants and its quantization markers.
FRAME = {"builtin.module", "func.func", "func.return", "arith.constant"}
MARKERS = {"quant_ext.quantize_per_tensor", "quant_ext.dequantize_per_tensor"}


def unjudged_work(module, screened):
    """Names of the top-level operations that neither screen judged and that are not views."""
    from merlin.common import mlir_query as mq
    from merlin.targetgen import core_aten_spec_int8 as screens

    names = []
    for ordinal, op in enumerate(module.walk()):
        name = mq.op_name(op)
        if ordinal in screened or name in FRAME | MARKERS | screens._NON_SITE_CARRIERS or screens._nested_in_linalg(op):
            continue
        if screens._site_family(op) is None:
            names.append(name)
    return names


def screen(program, selection):
    """``(status, reasons)`` of one program: admitted, refused or unknown."""
    from merlin.frontends.linalg_mlir import parse_mlir_text
    from merlin.targetgen.core_aten_spec_int8 import admission_plan, non_contraction_sites

    try:
        module = parse_mlir_text(program)
        sites = admission_plan(module, selection, planned_exact_readout=True)["sites"]
        contract = selection["capability_contract"]
        sites += non_contraction_sites(module, selection, contract=contract, prospective=True)
    except Exception as failure:  # noqa: BLE001 -- a program the screens cannot read is not judged
        return "unknown", [f"not screened: {type(failure).__name__}: {' '.join(str(failure).split())[:100]}"]
    unjudged = unjudged_work(module, {site["source_operation_ordinal"] for site in sites})
    for status in ("refused", "unknown"):
        reasons = [reason for site in sites if site["status"] == status for reason in site["reasons"][:1]]
        if status == "unknown":
            reasons += [f"not judged by the screens: {name}" for name in unjudged]
            reasons += [] if sites else ["the program holds only views, which the screens do not judge"]
        if reasons:
            return status, reasons
    return "admitted", []


def compare(listed, statuses):
    """The group of one operation, from its place on the list and the statuses of its programs."""
    if "refused" in statuses:
        return "conflict" if listed else "agree"
    if "unknown" in statuses or not statuses:
        return "unknown"
    return "agree" if listed else "conflict"


def report(operations, cases, selection):
    programs = {}
    for case in cases:
        programs.setdefault(case["overload"], []).append((case["name"], *screen(case["program"], selection)))
    rows = []
    for overload in sorted({*operations, *programs}):
        results = programs.get(overload, [])
        listed, statuses = overload in operations, [status for _, status, _ in results]
        # Refusals first, then what is unknown; one program per distinct reason.
        ordered = sorted(results, key=lambda result: result[1])
        reasons = {}
        for name, status, found in ordered:
            for reason in found:
                reasons.setdefault(reason, dict(status=status, reason=reason, program=name))
        rows.append(
            dict(
                operation=overload,
                listed=listed,
                group=compare(listed, statuses),
                programs=dict(sorted(Counter(statuses).items())),
                reasons=list(reasons.values()),
            )
        )
    return rows


def main():
    from merlin.common.yaml import load_yaml
    from merlin.targetgen.core_aten_spec_int8 import select_spec
    from merlin.targetgen.rtl.facts import observed_facts

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--software-spec", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--host-capabilities", type=Path, required=True)
    parser.add_argument("--operations", type=Path, default=SUITE / "device_operations.json")
    parser.add_argument(
        "--programs", type=Path, nargs="+", default=[SUITE / "form-cases.jsonl", SUITE / "spec-cases.jsonl"]
    )
    parser.add_argument("--out", type=Path, help="write every row and reason as JSON")
    args = parser.parse_args()
    target = load_yaml(args.software_spec)["target"]
    facts = json.loads(args.facts.read_text())
    cases = [json.loads(line) for path in args.programs for line in path.read_text().splitlines()]
    with observed_facts(target, facts, args.facts):
        selection = select_spec(target, facts, args.software_spec, args.host_capabilities)
        selection["identities"] = {}  # else every refusal parses the whole spec again to cite a line number
        rows = report(set(json.loads(args.operations.read_text())), cases, selection)
    for group in ("agree", "conflict", "unknown"):
        found = [row for row in rows if row["group"] == group]
        print(f"{group}: {len(found)} ({sum(row['listed'] for row in found)} on the list)")
        for row in found if group != "agree" else []:
            counts = ", ".join(f"{count} {status}" for status, count in row["programs"].items())
            first = row["reasons"][0]["reason"] if row["reasons"] else "admitted but not listed" if counts else ""
            print(f"  {row['operation']}: {counts or 'no program'}; {first[:200]}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
