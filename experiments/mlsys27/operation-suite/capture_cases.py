#!/usr/bin/env python3
"""Capture the generated integer cases of the device operations as programs, inputs and PyTorch results.

    build_tools/scripts/build_bounded_core_aten_suite.py --software-spec SPEC --facts FACTS \\
        --operations device_operations.json --output-dir DIR
    capture_cases.py --suite DIR/bounded_core_aten_suite.json --software-spec SPEC \\
        --m2m MODEL2MLIR --m2m-python PYTHON --out spec-cases.jsonl

The generator chooses every case and value; this step only records them.  It skips cases without any result element,
calls the frontend cannot express, programs the software spec excludes from the accelerator, and cases that repeat
another one exactly after capture.  It prints each skipped case, except repeated ones, with the reason.
A fresh draw (``--draw-seed`` of the generator writes ``fresh_draw_suite.json``) is captured the same way, and every
case records its seed.
Run with merlin's ``src`` on PYTHONPATH.
"""

import argparse
import hashlib
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Factors with one value in a target suite.
UNNAMED = {"layout", "values"}


def has_result_element(expected):
    if isinstance(expected, list):
        return any(map(has_result_element, expected))
    if not isinstance(expected, dict):
        return True
    if expected.get("kind") == "tensor":
        return 0 not in expected["shape"]
    return has_result_element(expected["items"]) if expected.get("kind") == "tuple" else True


def result_types(expected):
    """The recorded result without its values: the grader reads values from the captured PyTorch run."""
    if isinstance(expected, list):
        return [result_types(item) for item in expected]
    if isinstance(expected, dict) and expected.get("kind") == "tuple":
        return dict(kind="tuple", items=result_types(expected["items"]))
    if isinstance(expected, dict) and expected.get("kind") == "tensor":
        return {key: expected[key] for key in ("kind", "dtype", "shape")}
    return expected


class NotExpressible(Exception):
    """The frontend has no program for this call."""


def capture(case, m2m, python):
    from merlin.targetgen.capsule_source import M2MUnavailable, PytorchRefSource
    from merlin.targetgen.core_aten_bounded_runner import bounded_loader_source

    with tempfile.TemporaryDirectory(prefix="spec-case-") as temporary:
        loader = Path(temporary) / "capsule.pytorch.py"
        loader.write_text(bounded_loader_source(case))
        source = PytorchRefSource(m2m_dir=m2m, python=python, timeout=300)
        source._cache_slot = lambda *_, **__: None
        try:
            artifact = source.capture_loader(loader, "fp32", workdir=Path(temporary) / "work")
        except M2MUnavailable as failure:
            _, named, operations = str(failure).partition("Opaque ops: aten_")
            if not named:
                raise
            raise NotExpressible(f"the frontend leaves aten_{operations} in the program") from failure
    program = re.sub(r', prov\.weights_file = "[^"]*"', "", artifact.linalg_mlir)
    expected = result_types(case["expected"])
    return dict(program=program, inputs=artifact.inputs, golden=artifact.golden, expected=expected)


def captured_or_reason(case, m2m, python):
    try:
        return capture(case, m2m, python)
    except NotExpressible as reason:
        return str(reason)


def canonical(program):
    """The program without provenance attributes, input layout notes and value names."""
    text = re.sub(r"m2m\.result_layout = .*", "", program)
    text = re.sub(r"prov\.[\w.]+ = (\[[^\]]*\]|\"[^\"]*\"|[^,}]*),? ?", "", text)
    names = {}
    text = re.sub(r"%\w+", lambda m: names.setdefault(m[0], f"%{len(names)}"), text)
    return re.sub(r"\s+", " ", re.sub(r"\{\s*\}", "", text))


def excluded_reasons(program, excluded):
    """Why the software spec keeps this program off the accelerator; empty when it does not."""
    from merlin.frontends.linalg_mlir import parse_mlir_text
    from merlin.targetgen.native_unit_policy import construction_evidence

    decision = construction_evidence(parse_mlir_text(program), excluded=excluded)
    return sorted({item["reason"] for item in decision["evidence"]}) if decision["status"] == "host" else []


def case_name(case):
    assignment = case["partition_assignment"]
    rest = {k.removeprefix("control:"): v for k, v in assignment.items() if k not in {"dtype", "shape", *UNNAMED}}
    controls = ",".join(f"{name}={value}" for name, value in rest.items())
    parts = [case["overload"].removeprefix("aten."), assignment["dtype"], assignment["shape"], controls]
    return "/".join(filter(None, parts))


def main():
    from merlin.targetgen.software_spec import load_software_spec

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--software-spec", type=Path, required=True)
    parser.add_argument("--m2m", type=Path, required=True)
    parser.add_argument("--m2m-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    suite = json.loads(args.suite.read_text())
    dtypes = set(suite["profile"]["dtypes"])
    cases = [case for case in suite["selected_cases"] if case["partition_assignment"]["dtype"] in dtypes]
    without = {case["overload"] for case in suite["selected_cases"]} - {case["overload"] for case in cases}
    print("no case in the declared dtypes:", ", ".join(sorted(without)) or "none")
    checked = [case for case in cases if has_result_element(case["expected"])]
    with ThreadPoolExecutor(args.workers) as pool:
        captured = list(pool.map(lambda case: captured_or_reason(case, args.m2m, args.m2m_python), checked))
    semantics = load_software_spec(args.software_spec)["numerical_semantics"]
    excluded = semantics.get("native_unit_contract", {}).get("excluded_constructions", [])
    seed = {"draw_seed": suite["draw_seed"]} if "draw_seed" in suite else {}
    rows, refused, inexpressible = {}, 0, []
    for case, result in zip(checked, captured, strict=True):
        if isinstance(result, str):
            print("not captured:", case_name(case), result)
            inexpressible.append(case["overload"])
            continue
        if reasons := excluded_reasons(result["program"], excluded):
            print("excluded by the software spec:", case_name(case), *reasons)
            refused += 1
            continue
        key = case["overload"], canonical(result["program"]), json.dumps(result["inputs"])
        named = dict(name=case_name(case), overload=case["overload"], case_id=case["case_id"], **seed)
        named |= {"not_shown": case["not_shown"]} if "not_shown" in case else {}
        rows.setdefault(key, named | result)
    if lost := set(inexpressible) - {row["overload"] for row in rows.values()}:
        raise SystemExit(f"no case left for {sorted(lost)}")
    ordered = sorted(rows.values(), key=lambda row: (row["name"], row["case_id"]))
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in ordered))
    repeated = len(checked) - refused - len(inexpressible) - len(ordered)
    print(
        f"{len(cases)} generated, {len(cases) - len(checked)} without a result, {len(inexpressible)} not captured, "
        f"{refused} excluded, {repeated} repeated"
    )
    print(f"{len(ordered)} cases", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
