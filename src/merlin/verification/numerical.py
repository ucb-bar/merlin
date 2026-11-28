"""Numerical checks of a prepared program against its capture, independent of the frontend.

Arguments and goldens are read from the bundle here, from ``bundle.json`` and the
stored files, not from the frontend's binding. Programs are executed with
``merlin.verification.reference``.

Checks per program:

* ``rewrite``: the received and prepared programs agree bit for bit on every output,
  every quantize result and every integer contraction result (int8 programs);
* ``capture``: the prepared program reproduces the capture's golden outputs: integer
  and boolean outputs exactly, floating outputs within the caller's policy;
* ``anchored`` (int8): the prepared program is run with every quantize result replaced
  by the capture's value for that quantize. Each computed quantize may differ from it
  only by one code at a rounding tie (a different floating-point summation order
  upstream, e.g. in a normalization), and the outputs must meet the float policy. An
  int8 program is discontinuous at quantization ties, so without anchoring a one-ulp
  difference early on can flip codes that compound through later layers; ``capture``
  is then reported but the anchored check decides;
* ``quality`` (int8, reported, never a pass/fail check): outputs against the float
  program's outputs.
"""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from merlin.verification import reference

_SAFETENSORS = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
                "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


@dataclass(frozen=True)
class FloatPolicy:
    """When a floating output agrees with its golden."""

    min_cosine: float = 0.9999
    max_rel_l2: float = 1e-3


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor of a safetensors file, memory-mapped read-only."""
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    tensors = {}
    for key, entry in header.items():
        start, end = entry["data_offsets"]
        dtype = _SAFETENSORS[entry["dtype"]]
        if end == start:
            tensors[key] = np.zeros(entry["shape"], dtype)
            continue
        tensors[key] = np.memmap(path, dtype=dtype, mode="r", offset=8 + size + start,
                                 shape=tuple(entry["shape"]))
    return tensors


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@dataclass
class ProgramData:
    arguments: list[np.ndarray]
    goldens: list[np.ndarray]
    reference_fp32: list[np.ndarray] | None
    quantize_goldens: list[np.ndarray] | None


def load_program(bundle_dir: str | Path, program: str) -> ProgramData:
    """A program's arguments (function order), goldens and float reference, from the bundle files."""
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    record = next(p for p in manifest["programs"] if p["name"] == program)
    directory = bundle_dir / record["dir"]
    files: dict[str, dict[str, np.ndarray]] = {}

    def tensor(file: str, key: str) -> np.ndarray:
        if file not in files:
            files[file] = read_safetensors(directory / file) if file.endswith(".safetensors") \
                else read_npz(directory / file)
        return files[file][key]

    arguments = [tensor(row["source"], row["key"]) for row in record["arguments"]]
    goldens = [tensor(row["golden"], row["key"]) for row in record["results"]]
    reference_fp32 = quantize_goldens = None
    if "reference_fp32.npz" in record["files"]:
        reference_fp32 = [tensor("reference_fp32.npz", row["key"]) for row in record["results"]]
    if "quantize_goldens.npz" in record["files"]:
        recorded = read_npz(directory / "quantize_goldens.npz")
        quantize_goldens = [recorded[f"q{i}"] for i in range(len(recorded))]
    return ProgramData(arguments, goldens, reference_fp32, quantize_goldens)


def compare(actual: np.ndarray, expected: np.ndarray, policy: FloatPolicy) -> dict[str, Any]:
    """Agreement of one output: exact for integer/boolean values, metrics and policy for floats."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    row: dict[str, Any] = {"dtype": str(expected.dtype), "shape": list(expected.shape)}
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {**row, "ok": False, "error": f"got {actual.dtype}{list(actual.shape)}"}
    exact = bool(np.array_equal(actual, expected, equal_nan=np.issubdtype(expected.dtype, np.floating)))
    row["exact"] = exact
    if not np.issubdtype(expected.dtype, np.floating):
        return {**row, "ok": exact, "mismatches": int(np.count_nonzero(actual != expected))}
    a, e = actual.astype(np.float64).ravel(), expected.astype(np.float64).ravel()
    finite = np.isfinite(a) & np.isfinite(e)
    same_nonfinite = bool(np.array_equal(a[~finite], e[~finite], equal_nan=True))
    a, e = a[finite], e[finite]
    norms = float(np.linalg.norm(a) * np.linalg.norm(e))
    cosine = float(a @ e / norms) if norms else float(np.array_equal(a, e))
    rel_l2 = float(np.linalg.norm(a - e) / (np.linalg.norm(e) or 1.0))
    row.update(max_abs=float(np.max(np.abs(a - e), initial=0.0)), rel_l2=rel_l2, cosine=cosine,
               exact_fraction=float(np.mean(a == e)) if a.size else 1.0,
               argmax_equal=bool(np.argmax(actual.reshape(-1, actual.shape[-1]), -1).tolist()
                                 == np.argmax(expected.reshape(-1, expected.shape[-1]), -1).tolist())
               if actual.ndim and actual.shape[-1] > 1 else None)
    row["ok"] = exact or (same_nonfinite and cosine >= policy.min_cosine and rel_l2 <= policy.max_rel_l2)
    return row


def _observed_values(module, arguments) -> tuple[list[np.ndarray], dict[tuple, np.ndarray]]:
    """Outputs, and every quantize and integer contraction result keyed by kind, region and occurrence."""
    values: dict[tuple, np.ndarray] = {}
    seen: defaultdict[tuple, int] = defaultdict(int)

    def kind(op) -> str | None:
        if op.name == "builtin.unregistered" and op.op_name.data == reference.QUANTIZE:
            return "quantize"
        transform = op.attributes.get("prov.transform")
        if transform is not None and transform.data == "quantize_per_tensor":
            return "quantize"
        integer = op.name == "linalg.generic" and [str(v.type.element_type) for v in op.operands] == ["i8", "i8", "i32"]
        return "integer_contraction" if integer else None

    def observe(op, _index, results):
        if (found := kind(op)) is not None:
            region = op.attributes.get("prov.region_id")
            key = (found, getattr(region, "data", None))
            values[(*key, seen[key])] = np.array(results[0], copy=True)
            seen[key] += 1

    outputs = reference.evaluate(module, arguments, observe=observe)
    return outputs, values


def rewrite_equivalence(received_text: str, prepared_text: str,
                        arguments: list[np.ndarray]) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Received and prepared programs agree bit for bit on outputs and observed intermediates.

    Returns the report and the prepared program's outputs."""
    received_out, received_values = _observed_values(reference.parse(received_text), arguments)
    prepared_out, prepared_values = _observed_values(reference.parse(prepared_text), arguments)
    output_ok = [bool(np.array_equal(a, b, equal_nan=np.issubdtype(np.asarray(b).dtype, np.floating)))
                 for a, b in zip(received_out, prepared_out, strict=True)]
    keys_match = sorted(received_values) == sorted(prepared_values)
    differing = [list(k) for k in sorted(received_values)
                 if k in prepared_values and not np.array_equal(received_values[k], prepared_values[k])]
    counts = defaultdict(int)
    for kind, *_ in received_values:
        counts[kind] += 1
    return ({"ok": all(output_ok) and keys_match and not differing, "outputs_bit_exact": output_ok,
             "observed": dict(counts), "intermediates_matched": keys_match, "differing": differing[:20]},
            prepared_out)


def binding_consistency(bundle_dir: str | Path) -> list[dict[str, Any]]:
    """Each input bound to an earlier program holds exactly that program's recorded result."""
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    records = {p["name"]: p for p in manifest["programs"]}
    rows = []
    for binding in manifest.get("bindings", []):
        source, target = binding["from"], binding["to"]
        row = {"from": source, "to": target}
        if source["program"] == target["program"]:
            rows.append({**row, "ok": True, "note": "recurrent state: the recorded input is the initial value"})
            continue
        producer, consumer = records[source["program"]], records[target["program"]]
        result = producer["results"][source["result"]]
        argument = [a for a in consumer["arguments"] if a["kind"] == "input"][target["input"]]
        produced = read_npz(bundle_dir / producer["dir"] / result["golden"])[result["key"]]
        consumed = read_npz(bundle_dir / consumer["dir"] / argument["source"])[argument["key"]]
        rows.append({**row, "ok": bool(produced.dtype == consumed.dtype and np.array_equal(produced, consumed))})
    return rows


#: A one-code quantization difference is accepted only this close (in codes) to a half-way tie.
TIE_DISTANCE = 1e-2


def _is_quantize(op) -> bool:
    if op.name == "builtin.unregistered" and op.op_name.data == reference.QUANTIZE:
        return True
    transform = op.attributes.get("prov.transform")
    return transform is not None and transform.data == "quantize_per_tensor"


def anchored_check(prepared_text: str, data: ProgramData, policy: FloatPolicy) -> dict[str, Any]:
    """Run with every quantize anchored to its captured value; see the module docstring."""
    module = reference.parse(prepared_text)
    goldens = list(data.quantize_goldens or [])
    seen: list[dict[str, Any]] = []

    def substitute(op, _index, results, env):
        if not _is_quantize(op):
            return None
        k = len(seen)
        if k >= len(goldens):
            seen.append({"error": "more quantize ops than recorded goldens"})
            return None
        golden, computed = goldens[k], np.asarray(results[0])
        row: dict[str, Any] = {"index": k, "elements": int(golden.size)}
        if golden.shape != computed.shape or golden.dtype != computed.dtype:
            row["error"] = f"golden {golden.dtype}{list(golden.shape)}, computed {computed.dtype}{list(computed.shape)}"
            seen.append(row)
            return None
        differs = computed != golden
        row["mismatches"] = int(np.count_nonzero(differs))
        if row["mismatches"]:
            value, inverse = np.asarray(env[id(op.operands[0])], np.float32), np.asarray(env[id(op.operands[1])], np.float32)
            if op.name == "builtin.unregistered":  # received form: operand 1 is the scale itself
                inverse = np.float32(1.0) / inverse
            scaled = (value * inverse)[differs].astype(np.float64)
            row["max_code_difference"] = int(np.max(np.abs(computed[differs].astype(np.int64)
                                                           - golden[differs].astype(np.int64))))
            row["max_tie_distance"] = float(np.max(np.abs(np.abs(scaled - np.floor(scaled)) - 0.5)))
        seen.append(row)
        return [golden]

    outputs = reference.evaluate(module, data.arguments, substitute=substitute)
    rows = [compare(a, e, policy) for a, e in zip(outputs, data.goldens, strict=True)]
    flipped = [r for r in seen if r.get("mismatches")]
    ties_only = all(r.get("max_code_difference") == 1 and r["max_tie_distance"] <= TIE_DISTANCE for r in flipped)
    complete = len(seen) == len(goldens) and not any("error" in r for r in seen)
    return {"ok": complete and ties_only and all(r["ok"] for r in rows),
            "quantizes": len(seen), "recorded": len(goldens),
            "mismatched_elements": sum(r.get("mismatches", 0) for r in seen),
            "max_tie_distance": max((r["max_tie_distance"] for r in flipped), default=0.0),
            "flipped": flipped[:20], "outputs": rows}


def verify_program(bundle_dir: str | Path, program: str, received_text: str, prepared_text: str, *,
                   policy: FloatPolicy = FloatPolicy()) -> dict[str, Any]:
    data = load_program(bundle_dir, program)
    report: dict[str, Any] = {"program": program, "policy": asdict(policy)}
    if received_text == prepared_text:
        report["rewrite"] = {"ok": True, "note": "no rewrite: prepared text equals received text"}
        outputs = reference.evaluate(reference.parse(prepared_text), data.arguments)
    else:
        report["rewrite"], outputs = rewrite_equivalence(received_text, prepared_text, data.arguments)
    report["capture"] = [compare(a, e, policy) for a, e in zip(outputs, data.goldens, strict=True)]
    capture_ok = all(row["ok"] for row in report["capture"])
    if data.quantize_goldens is not None:
        report["anchored"] = anchored_check(prepared_text, data, policy)
        capture_ok = report["anchored"]["ok"]
    if data.reference_fp32 is not None:
        report["quality"] = [compare(a, e, policy) for a, e in zip(data.goldens, data.reference_fp32, strict=True)]
    report["ok"] = report["rewrite"]["ok"] and capture_ok
    return report


__all__ = ["FloatPolicy", "ProgramData", "TIE_DISTANCE", "anchored_check", "binding_consistency", "compare", "load_program", "read_npz", "read_safetensors",
           "rewrite_equivalence", "verify_program"]
