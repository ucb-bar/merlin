"""Numerical checks of a prepared program against its capture, independent of the frontend.

Arguments and goldens are read from the bundle here, from ``bundle.json`` and the
stored files, not from the frontend's binding. Programs are executed with
``merlin.verification.reference``.

Checks per program:

* ``rewrite``: the received and prepared programs agree bit for bit on every output,
  every int8 conversion and every integer contraction result (int8 programs);
* ``capture``: the prepared program reproduces the capture's golden outputs: integer
  and boolean outputs exactly, floating outputs within the caller's policy;
* ``anchored`` (int8): the prepared program is run with every float -> int8 conversion
  (each op marked ``prov.int8_conversion = k``: a quantize, or an attention plane's
  rounded grid) replaced by the capture's value ``c<k>``. Each computed conversion may
  differ from it only by one code at a rounding tie (a different floating-point summation
  order upstream, e.g. in a normalization), and the outputs must meet the float policy.
  Tie distances are in codes of the operand's first plane: a plane on a grid ``refinement``
  times finer (recorded per conversion) magnifies an upstream ulp that many times.
  An int8 program is discontinuous at those ties, so without anchoring a one-ulp
  difference early on can flip codes that compound through later layers; ``capture`` is
  then reported but the anchored check decides;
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
    data = np.memmap(path, mode="r")[8 + size:]  # one map, since each holds a file descriptor
    tensors = {}
    for key, entry in header.items():
        start, end = entry["data_offsets"]
        element = {"F8_E4M3": "f8E4M3FN", "F8_E5M2": "f8E5M2", "BF16": "bf16"}.get(entry["dtype"])
        dtype = reference.storage_dtype(element) if element else _SAFETENSORS[entry["dtype"]]
        if end == start:
            tensors[key] = np.zeros(entry["shape"], dtype)
            continue
        tensors[key] = data[start:end].view(dtype).reshape(entry["shape"])
    return tensors


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_arguments(program, *, inputs_only=False) -> list[np.ndarray]:
    """Read argument values in the order of an admitted frontend program."""
    files, values = {}, []
    for argument in program.arguments:
        if inputs_only and argument.kind != "input":
            continue
        ref = argument.tensor
        if ref.file not in files:
            read = read_safetensors if ref.file.endswith(".safetensors") else read_npz
            files[ref.file] = read(program.directory / ref.file)
        values.append(files[ref.file][ref.key])
    return values


def phase_inputs(bundle):
    """Hash the ordered input tensors independently of packaging, labels and weights."""
    from merlin.common.digest import sha256_bytes

    return {program.name: [sha256_bytes(value.tobytes()) for value in load_arguments(program, inputs_only=True)]
            for program in bundle.programs}


@dataclass
class ProgramData:
    arguments: list[np.ndarray]
    goldens: list[np.ndarray]
    reference_fp32: list[np.ndarray] | None
    int8_conversions: list[np.ndarray] | None
    refinement: list[float] | None = None


def load_program(bundle_dir: str | Path, program: str, *, io_only: bool = False) -> ProgramData:
    """Read the function arguments and goldens. With io_only, skip optional calibration and reference traces."""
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
    if io_only:
        return ProgramData(arguments, goldens, None, None)
    reference_fp32 = conversions = None
    if "reference_fp32.npz" in record["files"]:
        reference_fp32 = [tensor("reference_fp32.npz", row["key"]) for row in record["results"]]
    if "int8_conversions.npz" in record["files"]:
        recorded = read_npz(directory / "int8_conversions.npz")
        conversions = [recorded[f"c{i}"] for i in range(len(recorded))]
    refinement = None
    if conversions is not None:
        refinement = list((record.get("quantization") or {}).get("int8_conversion_refinement") or [])
        if len(refinement) != len(conversions):
            raise ValueError(f"{program}: {len(refinement)} conversion refinements for {len(conversions)} conversions")
    return ProgramData(arguments, goldens, reference_fp32, conversions, refinement)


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


def tile_error(actual, expected, tile):
    """Graham Anderson's local error check (7bd429faba), generalized to rectangular tiles.

    Compare against both local and average energy. Overlap the final tile with its
    predecessor so a short tail cannot dominate the score.
    """
    if not expected.size:
        return 0.0
    columns = (expected.shape or (1,))[-1]
    wanted = expected.astype(np.float64).reshape(-1, columns)
    observed = actual.astype(np.float64).reshape(wanted.shape)
    finite = np.isfinite(wanted) & np.isfinite(observed)
    wanted = np.where(finite, wanted, 0)
    squared = np.square(wanted)
    average = (squared.sum() or 1.0) / squared.size
    height, width = (min(n, limit) for n, limit in zip(wanted.shape, tile, strict=True))

    def energy(values):
        for axis, step in enumerate((height, width)):
            tail = values.shape[axis] % step
            if tail:
                head, _ = np.split(values, [-tail], axis=axis)
                last = np.take(values, range(-step, 0), axis=axis)
                values = np.concatenate((head, last), axis=axis)
        return values.reshape(values.shape[0] // height, height, -1, width).sum(axis=(1, 3))

    delta = np.where(finite, observed, 0) - wanted
    ratio = energy(np.square(delta)) / (energy(squared) + average * height * width)
    return float(np.sqrt(ratio.max()))


def conversion_index(op) -> int | None:
    """``k`` of an op marked ``prov.int8_conversion = k`` (a recorded float -> int8 conversion)."""
    mark = op.attributes.get("prov.int8_conversion")
    return None if mark is None else int(mark.value.data)


def _observed_values(module, arguments) -> tuple[list[np.ndarray], dict[tuple, np.ndarray]]:
    """Outputs, every int8 conversion by index, and every integer contraction result by region and occurrence."""
    values: dict[tuple, np.ndarray] = {}
    seen: defaultdict[tuple, int] = defaultdict(int)

    def observe(op, _index, results):
        if (k := conversion_index(op)) is not None:
            values[("int8_conversion", k)] = np.array(results[0], copy=True)
        elif op.name == "linalg.generic" and [str(v.type.element_type) for v in op.operands] == ["i8", "i8", "i32"]:
            key = ("integer_contraction", getattr(op.attributes.get("prov.region_id"), "data", None))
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
    """Each input bound to an earlier program holds exactly that program's floating-point result.

    A stage is captured on the model's own state at that point: the producer's float
    reference (``reference_fp32.npz``) for a quantized producer, else its golden outputs.
    """
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    records = {p["name"]: p for p in manifest["programs"]}
    files = {}

    def load_tensor(program, file, key):
        directory = bundle_dir / program["dir"]
        path = directory / file
        if path not in files:
            read = read_safetensors if path.suffix == ".safetensors" else read_npz
            files[path] = read(path)
        return files[path][key]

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
        source_file = "reference_fp32.npz" if "reference_fp32.npz" in producer["files"] else result["golden"]
        produced = load_tensor(producer, source_file, result["key"])
        consumed = load_tensor(consumer, argument["source"], argument["key"])
        rows.append({**row, "ok": bool(produced.dtype == consumed.dtype and np.array_equal(produced, consumed))})
    return rows


#: A one-code quantization difference is accepted only this close (in codes) to a half-way tie.
TIE_DISTANCE = 1e-2


def is_quantize(op) -> bool:
    if op.name == "builtin.unregistered" and op.op_name.data == reference.QUANTIZE:
        return True
    transform = op.attributes.get("prov.transform")
    return transform is not None and transform.data == "quantize_per_tensor"


def rounded_operand(op) -> Any:
    """The value a non-quantize int8 conversion's rounding received: walking back through
    single-input elementwise ``linalg.generic`` steps (a clamp) to the one whose body rounds."""
    from xdsl.ir import Operation

    value = op.operands[0]
    for _ in range(4):
        producer = value.owner
        if not isinstance(producer, Operation) or producer.name != "linalg.generic":
            return None
        if any(inner.name == "math.roundeven" for inner in producer.body.walk()):
            return producer.operands[0]
        value = producer.operands[0]
    return None


def _pre_rounding(op, env) -> np.ndarray | None:
    """The values a conversion rounds, in codes (``x / scale`` of a quantize)."""
    if is_quantize(op):
        value, scale = np.asarray(env[id(op.operands[0])], np.float32), np.asarray(env[id(op.operands[1])], np.float32)
        inverse = np.float32(1.0) / scale if op.name == "builtin.unregistered" else scale  # received: the scale
        return value * inverse
    source = rounded_operand(op)
    return None if source is None else np.asarray(env[id(source)], np.float32)


def anchored_check(prepared_text: str, data: ProgramData, policy: FloatPolicy) -> dict[str, Any]:
    """Run with every int8 conversion anchored to its captured value; see the module docstring."""
    module = reference.parse(prepared_text)
    goldens = list(data.int8_conversions or [])
    seen: list[dict[str, Any]] = []
    # A quantize is anchored at its int8 result. A cast of a rounded float grid is anchored at
    # that grid (the captured code as f32, exact), which also feeds the next residual plane.
    anchors: dict[int, tuple[int, Any]] = {}
    rounded: dict[int, Any] = {}  # id(pre-rounding value) -> its value, kept for the tie check
    for op in module.walk():
        if (k := conversion_index(op)) is not None:
            grid = op if is_quantize(op) else op.operands[0].owner
            anchors[id(grid)] = (k, op)
            if not is_quantize(op) and (source := rounded_operand(op)) is not None:
                rounded[id(source)] = None

    def substitute(op, _index, results, env):
        for result, value in zip(op.results, results):
            if id(result) in rounded:
                rounded[id(result)] = np.asarray(value, np.float32)
        if id(op) not in anchors:
            return None
        k, conversion = anchors[id(op)]
        if k >= len(goldens):
            seen.append({"index": k, "error": "no recorded value"})
            return None
        computed = np.asarray(results[0])
        golden = goldens[k] if op is conversion else goldens[k].astype(computed.dtype)
        row: dict[str, Any] = {"index": k, "elements": int(golden.size)}
        if golden.shape != computed.shape or golden.dtype != computed.dtype:
            row["error"] = f"golden {golden.dtype}{list(golden.shape)}, computed {computed.dtype}{list(computed.shape)}"
            seen.append(row)
            return None
        differs = computed != golden
        row["mismatches"] = int(np.count_nonzero(differs))
        if row["mismatches"]:
            row["max_code_difference"] = int(np.max(np.abs(computed[differs].astype(np.int64)
                                                           - golden[differs].astype(np.int64))))
            codes = _pre_rounding(conversion, env) if op is conversion else \
                (None if (source := rounded_operand(conversion)) is None else rounded.get(id(source)))
            scaled = codes[differs].astype(np.float64) if codes is not None else None
            row["max_tie_distance"] = float(np.max(np.abs(np.abs(scaled - np.floor(scaled)) - 0.5))
                                            / data.refinement[k]) if scaled is not None else None
        seen.append(row)
        return [golden]

    outputs = reference.evaluate(module, data.arguments, substitute=substitute)
    rows = [compare(a, e, policy) for a, e in zip(outputs, data.goldens, strict=True)]
    flipped = [r for r in seen if r.get("mismatches")]
    ties_only = all(r.get("max_code_difference") == 1 and r["max_tie_distance"] is not None
                    and r["max_tie_distance"] <= TIE_DISTANCE for r in flipped)
    complete = sorted(r["index"] for r in seen) == list(range(len(goldens))) and not any("error" in r for r in seen)
    return {"ok": complete and ties_only and all(r["ok"] for r in rows),
            "conversions": len(seen), "recorded": len(goldens),
            "mismatched_elements": sum(r.get("mismatches", 0) for r in seen),
            "max_tie_distance": max((r["max_tie_distance"] or 0.0 for r in flipped), default=0.0),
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
    if data.int8_conversions is not None:
        report["anchored"] = anchored_check(prepared_text, data, policy)
        capture_ok = report["anchored"]["ok"]
    if data.reference_fp32 is not None:
        report["quality"] = [compare(a, e, policy) for a, e in zip(data.goldens, data.reference_fp32, strict=True)]
    report["ok"] = report["rewrite"]["ok"] and capture_ok
    return report


__all__ = ["FloatPolicy", "ProgramData", "TIE_DISTANCE", "anchored_check", "binding_consistency", "compare",
           "conversion_index", "is_quantize", "load_program", "read_npz", "read_safetensors", "rewrite_equivalence",
           "rounded_operand", "verify_program"]
