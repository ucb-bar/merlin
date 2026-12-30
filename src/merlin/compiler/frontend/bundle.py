"""Read a model2MLIR capture bundle (``m2m.bundle``) without importing model2MLIR.

``open_bundle`` checks the manifest, every recorded file hash, and that each function
argument and result names a stored tensor of the declared dtype and shape. Tensor
payloads are never read here: argument binding uses the safetensors and ``.npy``
headers only.
"""

from __future__ import annotations

import json
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, StringAttr
from xdsl.dialects.func import FuncOp
from xdsl.ir import Dialect
from xdsl.utils.exceptions import ParseError
from xdsl.utils.hints import isa

from merlin.compiler.frontend import ir
from merlin.infra.artifacts import file_sha256

SCHEMA = "m2m.bundle"
_MAX_HEADER_BYTES = 16 << 20

# safetensors and numpy dtypes -> MLIR element type spelling used in bundle.json.
_SAFETENSORS_DTYPES = {"F64": "f64", "F32": "f32", "F16": "f16", "BF16": "bf16", "F8_E4M3": "f8E4M3FN",
                       "F8_E5M2": "f8E5M2", "I64": "i64",
                       "I32": "i32", "I16": "i16", "I8": "i8", "U8": "ui8", "BOOL": "i1"}
_NUMPY_DTYPES = {"float64": "f64", "float32": "f32", "float16": "f16", "int64": "i64",
                 "int32": "i32", "int16": "i16", "int8": "i8", "uint8": "ui8", "bool": "i1"}


def stored_element(dtype: str) -> str:
    """The MLIR element type that holds a bundle's ``dtype``. MLIR integers state no sign."""
    return "i8" if dtype == "ui8" else dtype


class BundleError(ValueError):
    """The bundle cannot be admitted; the message lists every problem found."""


@dataclass(frozen=True)
class TensorRef:
    """Where one tensor of a program is stored."""

    dtype: str
    shape: tuple[int, ...]
    file: str  # file name within the program directory
    key: str


@dataclass(frozen=True)
class Argument:
    index: int
    name: str
    kind: str  # input | parameter | buffer | constant
    tensor: TensorRef
    target: str | None = None


@dataclass(frozen=True)
class Result:
    index: int
    tensor: TensorRef  # the golden output


@dataclass(frozen=True)
class Program:
    name: str
    directory: Path
    entry: str
    arguments: tuple[Argument, ...]
    results: tuple[Result, ...]
    record: dict[str, Any]  # this program's bundle.json entry

    @property
    def mlir_path(self) -> Path:
        return self.directory / "model.mlir"

    def file_sha256(self, name: str) -> str:
        return self.record["files"][name]["sha256"]


@dataclass(frozen=True)
class Bundle:
    path: Path
    manifest: dict[str, Any]
    programs: tuple[Program, ...]
    dialects: tuple[Dialect, ...] = ()

    @property
    def format(self) -> str:
        return self.manifest["format"]

    @property
    def workload(self) -> str:
        return self.manifest["workload"]["name"]

    @property
    def bindings(self) -> list[dict[str, Any]]:
        """Data flow between programs: ``{"from": {program, result}, "to": {program, input}}``."""
        return list(self.manifest.get("bindings", []))

    @property
    def feedback_bindings(self) -> list[dict[str, Any]]:
        """Same-phase recurrence edges used only after the first invocation."""
        return list(self.manifest.get("feedback_bindings", []))

    def program(self, name: str) -> Program:
        for program in self.programs:
            if program.name == name:
                return program
        raise KeyError(f"bundle has no program {name!r}")


def safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """The JSON header of a safetensors file and the byte offset of its payload."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise BundleError(f"{path.name}: truncated safetensors length prefix")
        size = struct.unpack("<Q", prefix)[0]
        if size > _MAX_HEADER_BYTES:
            raise BundleError(f"{path.name}: safetensors header of {size} bytes")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def numpy_element_type(dtype) -> str:
    """Return the canonical bundle spelling of an array's storage dtype."""
    return _NUMPY_DTYPES.get(dtype.name, dtype.name)


def npz_headers(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``{key: (dtype, shape)}`` of an ``.npz`` archive, read from each member's header."""
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as member:
                major, _minor = np.lib.format.read_magic(member)
                read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
                shape, _fortran, dtype = read(member)
            headers[name.removesuffix(".npy")] = (numpy_element_type(dtype), tuple(shape))
    return headers


def _stored_tensors(directory: Path, file: str, cache: dict) -> dict[str, tuple[str, tuple[int, ...]]]:
    if file not in cache:
        path = directory / file
        if file.endswith(".safetensors"):
            header, _ = safetensors_header(path)
            cache[file] = {k: (_SAFETENSORS_DTYPES.get(v["dtype"], v["dtype"]), tuple(v["shape"]))
                           for k, v in header.items()}
        else:
            cache[file] = npz_headers(path)
    return cache[file]


def _argument_identity_problem(function: FuncOp, program: Program) -> str | None:
    attrs = function.arg_attrs
    if attrs is None:
        return None
    if not isa(attrs, ArrayAttr[DictionaryAttr]):
        return "malformed function argument identities"
    fields = ("prov.arg_name", "prov.arg_kind", "prov.arg_target")
    if not any(key in entry.data for entry in attrs.data for key in fields):
        return None
    if len(attrs.data) != len(function.function_type.inputs.data) or len(attrs.data) != len(program.arguments):
        return "argument identity count differs from the function signature or manifest"

    for argument, entry in zip(program.arguments, attrs.data):
        label = f"argument {argument.index} ({argument.name})"
        target = argument.target
        valid_target = target is None if argument.kind == "input" else isinstance(target, str)
        expected = (StringAttr(argument.name), StringAttr(argument.kind),
                    StringAttr(target) if isinstance(target, str) else None)
        if (not valid_target or argument.tensor.key != argument.name
                or tuple(entry.data.get(key) for key in fields) != expected):
            return f"{label} identity differs from the function signature"
        archive = "inputs" if argument.kind == "input" else "weights"
        file = argument.tensor.file
        if (file not in (f"{archive}.npz", f"{archive}.safetensors")
                or not (program.directory / file).resolve().is_relative_to(program.directory)):
            return f"{label} source {file!r} is not a program-local {archive} archive"
        if file not in program.record["files"]:
            return f"{file} lacks a recorded sha256"
    return None


def _fields(value: Any, where: str, **expected: type) -> None:
    for key, kind in expected.items():
        if type(value.get(key)) is not kind:
            raise BundleError(f"{where}: malformed or missing {key}")


def _verify_file(directory: Path, file: str, record: Any, name: str) -> None:
    digest = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(digest, str) or not digest:
        raise BundleError(f"{name}: {file} lacks a recorded sha256")
    path = directory / file
    if not path.is_file():
        raise BundleError(f"{name}: missing {file}")
    if file_sha256(path) != digest:
        raise BundleError(f"{name}: {file} differs from its recorded sha256")


def _program(bundle_dir: Path, record: dict[str, Any], problems: list[str],
             dialects: tuple[Dialect, ...]) -> Program | None:
    name = record.get("name")
    _fields(record, name if isinstance(name, str) else "program", name=str, dir=str, entry=str, arguments=list, results=list)
    files = record.get("files")
    if not isinstance(files, dict):
        raise BundleError(f"{name}: malformed or missing files table")
    directory = (bundle_dir / record["dir"]).resolve()
    if bundle_dir.resolve() not in directory.parents:
        problems.append(f"{name}: directory {record['dir']!r} leaves the bundle")
        return None
    if "model.mlir" not in files:
        raise BundleError(f"{name}: model.mlir lacks a recorded sha256")
    arguments = []
    for index, row in enumerate(record["arguments"]):
        label = f"{name}: argument {index}"
        _fields(row, label, index=int, name=str, kind=str, dtype=str, shape=list, source=str, key=str)
        if row.get("target") is not None:
            _fields(row, label, target=str)
        if row["index"] != index:
            problems.append(f"{name}: arguments are not in function order at {index}")
        ref = TensorRef(row["dtype"], tuple(row["shape"]), row["source"], row["key"])
        arguments.append(Argument(index, row["name"], row["kind"], ref, row.get("target")))
    results = []
    for index, row in enumerate(record["results"]):
        _fields(row, f"{name}: result {index}", dtype=str, shape=list, golden=str, key=str)
        ref = TensorRef(row["dtype"], tuple(row["shape"]), row["golden"], row["key"])
        results.append(Result(index, ref))
    program = Program(name, directory, record["entry"], tuple(arguments), tuple(results), record)
    if problems:
        return program
    _verify_file(directory, "model.mlir", files["model.mlir"], name)
    try:
        module = ir.parse(program.mlir_path.read_text(), dialects=dialects)
    except (OSError, ParseError, ValueError) as error:
        problems.append(f"{name}: cannot read the model.mlir signature: {error}")
        return program
    entries = [op for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == program.entry and op.body.blocks]
    if len(entries) != 1:
        problems.append(f"{name}: expected one definition of @{program.entry}, found {len(entries)}")
    elif problem := _argument_identity_problem(entries[0], program):
        problems.append(f"{name}: {problem}")
    if problems:
        return program
    tensors = [(f"argument {arg.index} ({arg.name})", arg.tensor, "stored") for arg in arguments]
    tensors.extend((f"result {res.index}", res.tensor, "golden") for res in results)
    for file, expected in files.items():
        relative = Path(file)
        if not relative.parts or relative.is_absolute() or ".." in relative.parts or "\0" in file:
            raise BundleError(f"{name}: malformed program file path {file!r}")
        if file != "model.mlir":
            _verify_file(directory, file, expected, name)
    cache: dict = {}
    for label, ref, storage in tensors:
        if ref.file not in files:
            raise BundleError(f"{name}: {ref.file} lacks a recorded sha256")
        if any(type(dim) is not int for dim in ref.shape):
            raise BundleError(f"{name}: {label} has a malformed shape")
        stored = _stored_tensors(directory, ref.file, cache).get(ref.key)
        if stored != (ref.dtype, ref.shape):
            problems.append(f"{name}: {label} declares {ref.dtype}{list(ref.shape)}, {storage} {stored}")
    return program


def open_bundle(path: str | Path, *, dialects: tuple[Dialect, ...] = ()) -> Bundle:
    """Admit a bundle: schema, file hashes and argument/result storage; raises ``BundleError``."""
    try:
        return _open_bundle(path, dialects)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, EOFError, zipfile.BadZipFile) as error:
        prefix = "" if isinstance(error, BundleError) else "invalid bundle: "
        raise BundleError(prefix + " ".join(str(error).splitlines())) from error


def _check_policy(path: Path, manifest: dict) -> None:
    """Bind the data formats recorded at each product to the captured recipe."""
    recipe = manifest["quantization"]["recipe"]
    if recipe.get("schema") != "format_policy" or recipe.get("path") != "recipe.json":
        raise BundleError("expected a format_policy in recipe.json")
    _verify_file(path, "recipe.json", recipe, "format policy")
    policy = json.loads((path / "recipe.json").read_bytes())
    if policy.get("schema") != "format_policy":
        raise BundleError("recipe.json is not a format_policy")
    _fields(policy, "format policy", choices=dict, formats=dict)
    for program in manifest["programs"]:
        _fields(program["quantization"], "format policy", sites=list)
        for site in program["quantization"]["sites"]:
            choice = policy["choices"][site["choice"]]
            expected = None if choice is None else {key: choice[key] for key in "abc"}
            if site["formats"] != expected or (expected and not set(expected.values()) <= policy["formats"].keys()):
                raise BundleError(f"{program['name']}: site formats differ from recipe.json")


def _open_bundle(path: str | Path, dialects: tuple[Dialect, ...]) -> Bundle:
    path = Path(path)
    manifest_path = path / "bundle.json"
    if not manifest_path.is_file():
        raise BundleError(f"{path} has no bundle.json")
    manifest = json.loads(manifest_path.read_text())
    _fields(manifest, "bundle manifest", format=str, programs=list)
    _fields(manifest["workload"], "workload", name=str)
    if manifest.get("schema") != SCHEMA:
        raise BundleError(f"bundle schema {manifest.get('schema')!r} is not {SCHEMA!r}")
    if manifest["format"] == "policy":
        _check_policy(path, manifest)
    problems: list[str] = []
    programs = []
    for field in ("bindings", "feedback_bindings"):
        if field in manifest:
            _fields(manifest, "bundle manifest", **{field: list})
    names = [record["name"] for record in manifest["programs"]]
    if not names or len(set(names)) != len(names):
        problems.append(f"programs must be non-empty and uniquely named, got {names}")
    for record in manifest["programs"]:
        program = _program(path, record, problems, dialects)
        if program is not None:
            programs.append(program)
    by_name = {program.name: program for program in programs}
    positions = {name: index for index, name in enumerate(names)}
    initial, feedback = set(), set()
    for field in ("bindings", "feedback_bindings"):
        for binding in manifest.get(field, []):
            source, target = binding["from"], binding["to"]
            _fields(source, "binding source", program=str, result=int)
            _fields(target, "binding target", program=str, input=int)
            producer, consumer = by_name.get(source["program"]), by_name.get(target["program"])
            if producer is None or consumer is None:
                problems.append(f"binding {binding} names an unknown program")
                continue
            recurrent = source["program"] == target["program"]
            if field == "feedback_bindings" and not recurrent:
                problems.append(f"feedback binding {binding} must stay in one phase")
                continue
            if positions[source["program"]] > positions[target["program"]]:
                problems.append(f"binding {binding} reads a later program")
                continue
            inputs = [a for a in consumer.arguments if a.kind == "input"]
            if not (0 <= source["result"] < len(producer.results) and 0 <= target["input"] < len(inputs)):
                problems.append(f"binding {binding} names a missing result or input")
                continue
            destinations = feedback if recurrent else initial
            sink = target["program"], target["input"]
            if sink in destinations:
                problems.append(f"binding {binding} duplicates a {'feedback' if recurrent else 'initial'} source")
            destinations.add(sink)
            result, argument = producer.results[source["result"]].tensor, inputs[target["input"]].tensor
            if (result.dtype, result.shape) != (argument.dtype, argument.shape):
                problems.append(f"binding {binding}: result {result.dtype}{list(result.shape)} feeds input "
                                f"{argument.dtype}{list(argument.shape)}")
    if problems:
        raise BundleError("; ".join(problems))
    return Bundle(path, manifest, tuple(programs), dialects)


__all__ = ["Argument", "Bundle", "BundleError", "Program", "Result", "SCHEMA", "TensorRef",
           "npz_headers", "open_bundle", "safetensors_header"]
