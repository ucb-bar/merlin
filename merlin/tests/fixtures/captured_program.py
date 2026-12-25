"""Small captured programs as a directory on disk, and a device that computes only what it was asked for.

``capture`` writes a program, its weights file and manifest the way a frontend does. ``device_calls``
answers a routed call from the STATED entry alone, in numpy: whatever the statement leaves out of the
captured program is missing from the answer, so comparing with the program's own numpy value shows it.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "int8": ("I8", "i8"),
    "int32": ("I32", "i32"),
    "int64": ("I64", "i64"),
    "float32": ("F32", "f32"),
    "float64": ("F64", "f64"),
}


def tensor(shape, element: str) -> str:
    return "tensor<" + "".join(f"{extent}x" for extent in shape) + element + ">"


def capture(directory: Path, arguments, body: str, result: str) -> Path:
    """``arguments`` are ``(name, array, stored)``; ``body`` defines ``%y`` of type ``result``."""
    manifest, header, payload, types = {}, {}, b"", []
    for index, (name, array, stored) in enumerate(arguments):
        spelled, element = _DTYPES[str(array.dtype)]
        types.append(f"%{name}: {tensor(array.shape, element)}")
        manifest[str(index)] = {"kind": "input", "name": name}
        if stored:
            raw = array.tobytes()
            header[name] = {
                "dtype": spelled,
                "shape": list(array.shape),
                "data_offsets": [len(payload), len(payload) + len(raw)],
            }
            payload += raw
            manifest[str(index)] = {"kind": "buffer", "weight": name}
    encoded = json.dumps(header).encode()
    (directory / "weights.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    (directory / "weights.safetensors.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    signature = f"func.func @forward({', '.join(types)}) -> {result}"
    text = f"module {{\n {signature} {{\n{body}\n return %y : {result}\n }}\n}}\n"
    (directory / "model.mlir").write_text(text, encoding="utf-8")
    return directory / "model.mlir"


def device_calls(entries) -> dict:
    """``callee -> function`` for :func:`merlin.runtime.linalg_numpy.evaluate`, one per stated entry."""

    def answer(entry):
        def call(values):
            lhs, rhs, *more = (np.asarray(value).astype(np.int64) for value in values[:-1])
            destination = np.asarray(values[-1])
            product = lhs.reshape(-1, entry["M"], entry["K"]) @ rhs.reshape(-1, entry["K"], entry["N"])
            stages = entry.get("epilogue") or []
            if "bias_add" in stages:
                product = product + more[0].reshape(-1)
            if "acc_scale" in stages:
                scaled = np.rint(product.astype(np.float32) * np.float32(entry["acc_scale"]))
                product = np.clip(scaled, -128, 127).astype(np.int64)
            if "relu" in stages:
                product = np.maximum(product, 0)
            return [product.astype(destination.dtype).reshape(destination.shape)]

        return call

    return {symbol: answer(entry) for symbol, entry in entries.items()}


def contraction(
    lhs: str,
    rhs: str,
    shapes,
    *,
    maps: tuple[str, str, str] = ("(m, k)", "(k, n)", "(m, n)"),
    loops: str = "m, n, k",
    body: str | None = None,
    widen: tuple[str, str] = ("extsi", "extsi"),
    result: str = "%y",
    start: str | None = None,
) -> str:
    """An ``i8 x i8 -> i32`` accumulation; ``body`` defines ``%term`` from ``%a``, ``%b`` (i32: ``%lx``, ``%rx``)."""
    left, right, out = shapes
    kinds = ", ".join('"reduction"' if name == "k" else '"parallel"' for name in loops.split(", "))
    tag = result.removeprefix("%")
    return f"""  %zero_{tag} = arith.constant 0 : i32
  %fill_{tag} = tensor.splat %zero_{tag} : {tensor(out, "i32")}
  {result} = linalg.generic {{indexing_maps = [{", ".join(f"affine_map<({loops}) -> {m}>" for m in maps)}],
      iterator_types = [{kinds}]}} ins({lhs}, {rhs} : {tensor(left, "i8")}, {tensor(right, "i8")})
      outs({start or f"%fill_{tag}"} : {tensor(out, "i32")}) {{
  ^bb0(%a: i8, %b: i8, %acc: i32):
    %lx = arith.{widen[0]} %a : i8 to i32
    %rx = arith.{widen[1]} %b : i8 to i32
{body or "    %term = arith.muli %lx, %rx : i32"}
    %sum = arith.addi %acc, %term : i32
    linalg.yield %sum : i32
  }} -> {tensor(out, "i32")}"""


def scalar(name: str, scale: float, zero: int = 0, element: str = "f32") -> str:
    """A scale and a zero point, ``%{name}_s`` and ``%{name}_z``, as a static quantizer prints them."""
    return f"""  %{name}_sc = arith.constant {scale!r} : {element}
  %{name}_s = tensor.splat %{name}_sc : tensor<{element}>
  %{name}_zc = arith.constant {zero} : i64
  %{name}_z = tensor.splat %{name}_zc : tensor<i64>
"""


def dequantize(result: str, codes: str, shape, scale: float, zero: int = 0, *, element: str = "f32") -> str:
    tag = result.removeprefix("%")
    constants = scalar(tag, scale, zero, element)
    return f"""{constants}  {result} = "quant_ext.dequantize_per_tensor"({codes}, %{tag}_s, %{tag}_z)
      <{{quant_min = -128 : i64, quant_max = 127 : i64}}>
      : ({tensor(shape, "i8")}, tensor<{element}>, tensor<i64>) -> {tensor(shape, "f32")}
"""


def quantize(result: str, value: str, shape, scale: float, bounds=(-128, 127)) -> str:
    tag = result.removeprefix("%")
    return f"""{scalar(tag, scale)}  {result} = "quant_ext.quantize_per_tensor"({value}, %{tag}_s, %{tag}_z)
      <{{quant_min = {bounds[0]} : i64, quant_max = {bounds[1]} : i64, output_dtype = "int8"}}>
      : ({tensor(shape, "f32")}, tensor<f32>, tensor<i64>) -> {tensor(shape, "i8")}
"""


def transpose(result: str, value: str, shape, element: str = "f32") -> str:
    tag, turned = result.removeprefix("%"), tensor(shape[::-1], element)
    return f"""  %{tag}_e = tensor.empty() : {turned}
  {result} = linalg.transpose ins({value} : {tensor(shape, element)}) outs(%{tag}_e : {turned}) permutation = [1, 0]
"""


def matmul(lhs: str, rhs: str, shapes, *, result: str = "%mm", start: str | None = None) -> str:
    left, right, out = (tensor(shape, "f32") for shape in shapes)
    tag = result.removeprefix("%")
    return f"""  %{tag}_c = arith.constant 0.0 : f32
  %{tag}_f = tensor.splat %{tag}_c : {out}
  {result} = linalg.matmul ins({lhs}, {rhs} : {left}, {right}) outs({start or f"%{tag}_f"} : {out}) -> {out}
"""
