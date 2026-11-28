"""Read a model2MLIR capture bundle (``m2m.bundle.v1``) without importing model2MLIR.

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

from merlin.infra.artifacts import file_sha256

SUPPORTED_SCHEMAS = ("m2m.bundle.v1",)
_MAX_HEADER_BYTES = 16 << 20

# safetensors and numpy dtypes -> MLIR element type spelling used in bundle.json.
_SAFETENSORS_DTYPES = {"F64": "f64", "F32": "f32", "F16": "f16", "BF16": "bf16", "I64": "i64",
                       "I32": "i32", "I16": "i16", "I8": "i8", "U8": "ui8", "BOOL": "i1"}
_NUMPY_DTYPES = {"float64": "f64", "float32": "f32", "float16": "f16", "int64": "i64",
                 "int32": "i32", "int16": "i16", "int8": "i8", "uint8": "ui8", "bool": "i1"}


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


def npz_headers(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``{key: (dtype, shape)}`` of an ``.npz`` archive, read from each member's header."""
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as member:
                major, _minor = np.lib.format.read_magic(member)
                read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
                shape, _fortran, dtype = read(member)
            headers[name.removesuffix(".npy")] = (_NUMPY_DTYPES.get(dtype.name, dtype.name), tuple(shape))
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


def _program(bundle_dir: Path, record: dict[str, Any], problems: list[str]) -> Program | None:
    name = record["name"]
    directory = (bundle_dir / record["dir"]).resolve()
    if bundle_dir.resolve() not in directory.parents:
        problems.append(f"{name}: directory {record['dir']!r} leaves the bundle")
        return None
    for file, expected in record["files"].items():
        path = directory / file
        if not path.is_file():
            problems.append(f"{name}: missing {file}")
        elif file_sha256(path) != expected["sha256"]:
            problems.append(f"{name}: {file} differs from its recorded sha256")
    if problems:
        return None
    cache: dict = {}
    arguments = []
    for index, row in enumerate(record["arguments"]):
        if row["index"] != index:
            problems.append(f"{name}: arguments are not in function order at {index}")
        ref = TensorRef(row["dtype"], tuple(row["shape"]), row["source"], row["key"])
        stored = _stored_tensors(directory, ref.file, cache).get(ref.key)
        if stored != (ref.dtype, ref.shape):
            problems.append(f"{name}: argument {index} ({row['name']}) declares {ref.dtype}{list(ref.shape)}, "
                            f"stored {stored}")
        arguments.append(Argument(index, row["name"], row["kind"], ref))
    results = []
    for index, row in enumerate(record["results"]):
        ref = TensorRef(row["dtype"], tuple(row["shape"]), row["golden"], row["key"])
        stored = _stored_tensors(directory, ref.file, cache).get(ref.key)
        if stored != (ref.dtype, ref.shape):
            problems.append(f"{name}: result {index} declares {ref.dtype}{list(ref.shape)}, golden {stored}")
        results.append(Result(index, ref))
    return Program(name, directory, record["entry"], tuple(arguments), tuple(results), record)


def open_bundle(path: str | Path) -> Bundle:
    """Admit a bundle: schema, file hashes and argument/result storage; raises ``BundleError``."""
    path = Path(path)
    manifest_path = path / "bundle.json"
    if not manifest_path.is_file():
        raise BundleError(f"{path} has no bundle.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") not in SUPPORTED_SCHEMAS:
        raise BundleError(f"bundle schema {manifest.get('schema')!r} is not one of {SUPPORTED_SCHEMAS}")
    problems: list[str] = []
    programs = []
    names = [record["name"] for record in manifest.get("programs", [])]
    if not names or len(set(names)) != len(names):
        problems.append(f"programs must be non-empty and uniquely named, got {names}")
    for record in manifest.get("programs", []):
        program = _program(path, record, problems)
        if program is not None:
            programs.append(program)
    by_name = {program.name: program for program in programs}
    for binding in manifest.get("bindings", []):
        source, target = binding["from"], binding["to"]
        producer, consumer = by_name.get(source["program"]), by_name.get(target["program"])
        if producer is None or consumer is None:
            problems.append(f"binding {binding} names an unknown program")
            continue
        if names.index(source["program"]) > names.index(target["program"]):
            problems.append(f"binding {binding} reads a later program")
            continue
        inputs = [a for a in consumer.arguments if a.kind == "input"]
        if not (0 <= source["result"] < len(producer.results) and 0 <= target["input"] < len(inputs)):
            problems.append(f"binding {binding} names a missing result or input")
            continue
        result, argument = producer.results[source["result"]].tensor, inputs[target["input"]].tensor
        if (result.dtype, result.shape) != (argument.dtype, argument.shape):
            problems.append(f"binding {binding}: result {result.dtype}{list(result.shape)} feeds input "
                            f"{argument.dtype}{list(argument.shape)}")
    if problems:
        raise BundleError("; ".join(problems))
    return Bundle(path, manifest, tuple(programs))


__all__ = ["Argument", "Bundle", "BundleError", "Program", "Result", "SUPPORTED_SCHEMAS", "TensorRef",
           "npz_headers", "open_bundle", "safetensors_header"]
