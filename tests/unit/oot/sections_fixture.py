"""A small int8 ``m2m.bundle`` with repeated blocks, written by hand for the section tests.

``build(dest)`` writes ``forward(w0, s0, ..., w{n-1}, s{n-1}, wh, sh, x)``: a ReLU stem
(``prov.fqn = "embed"``), ``layers`` residual blocks ``h = relu(h + dequant(q(h) @ w_i) * s_i)``
(``layers.<i>``, each with its own weights and quantize scale), and a head ``q(h) @ wh * sh`` that
carries no ``prov.fqn``, as model2MLIR leaves a model's last linear. Goldens and int8 conversions
come from Merlin's reference interpreter. ``fqn=False`` drops every ``prov.fqn``; ``rows``
changes every activation's shape; ``relu_zero`` changes the ReLU's constant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from merlin.infra.artifacts import file_sha256
from merlin.verification import reference

ID2 = "affine_map<(d0, d1) -> (d0, d1)>"
ROW = "affine_map<(d0, d1) -> (d1)>"
PAR2 = "[#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>]"
MATMUL_MAPS = ("[affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, "
               "affine_map<(d0, d1, d2) -> (d0, d1)>]")
MATMUL_ITERS = "[#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>]"


class _Text:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.count = 0

    def value(self) -> str:
        self.count += 1
        return f"%v{self.count}"

    def emit(self, line: str) -> None:
        self.lines.append("    " + line)


def _attrs(op: str, fqn: str | None, extra: str = "") -> str:
    items = [f'prov.op = "{op}"'] + ([f'prov.fqn = "{fqn}"'] if fqn else []) + ([extra] if extra else [])
    return "{" + ", ".join(items) + "}"


def _elementwise(t: _Text, inputs: list[tuple[str, str]], body: list[str], result: str, element: str, op: str,
                 fqn: str | None) -> str:
    """A rank-2 elementwise generic; ``inputs`` are (value, map); ``body`` uses %a0.. and yields %y."""
    empty, out = t.value(), t.value()
    t.emit(f'{empty} = "tensor.empty"() {_attrs(op, fqn)} : () -> {result}')
    maps = ", ".join([m for _, m in inputs] + [ID2])
    types = ", ".join([ty for ty in _types(inputs)] + [result])
    args = ", ".join(f"%a{i}: {_scalar(ty)}" for i, ty in enumerate(_types(inputs))) + f", %o: {element}"
    t.emit(f'{out} = "linalg.generic"({", ".join(v for v, _ in inputs)}, {empty}) <{{indexing_maps = [{maps}], '
           f'iterator_types = {PAR2}, operandSegmentSizes = array<i32: {len(inputs)}, 1>}}> ({{')
    t.emit(f"^bb0({args}):")
    for line in body:
        t.emit("  " + line)
    t.emit(f'  "linalg.yield"(%y) : ({element}) -> ()')
    t.emit(f"}}) {_attrs(op, fqn)} : ({types}) -> {result}")
    return out


_TYPES: dict[str, str] = {}


def _types(inputs: list[tuple[str, str]]) -> list[str]:
    return [_TYPES[v] for v, _ in inputs]


def _scalar(tensor: str) -> str:
    return tensor.rsplit("x", 1)[-1].rstrip(">") if "x" in tensor else tensor.removeprefix("tensor<").rstrip(">")


def _quantize(t: _Text, h: str, shape: str, scale: float, mark: int) -> str:
    c, cs, z, zs, q = (t.value() for _ in range(5))
    t.emit(f'{c} = "arith.constant"() <{{value = {scale!r} : f32}}> {_attrs("quantize_per_tensor", None)} : () -> f32')
    t.emit(f'{cs} = "tensor.splat"({c}) {_attrs("quantize_per_tensor", None)} : (f32) -> tensor<f32>')
    t.emit(f'{z} = "arith.constant"() <{{value = 0 : i64}}> {_attrs("quantize_per_tensor", None)} : () -> i64')
    t.emit(f'{zs} = "tensor.splat"({z}) {_attrs("quantize_per_tensor", None)} : (i64) -> tensor<i64>')
    t.emit(f'{q} = "quant_ext.quantize_per_tensor"({h}, {cs}, {zs}) <{{quant_min = -128 : i64, quant_max = 127 : i64, '
           f'output_dtype = "int8"}}> {_attrs("quantize_per_tensor", None, f"prov.int8_conversion = {mark} : i64")} : '
           f"(tensor<{shape}xf32>, tensor<f32>, tensor<i64>) -> tensor<{shape}xi8>")
    _TYPES[q] = f"tensor<{shape}xi8>"
    return q


def _matmul(t: _Text, q: str, w: str, m: int, k: int, n: int) -> str:
    zero, acc, out = t.value(), t.value(), t.value()
    t.emit(f'{zero} = "arith.constant"() <{{value = 0 : i32}}> {_attrs("int_matmul", None)} : () -> i32')
    t.emit(f'{acc} = "tensor.splat"({zero}) {_attrs("int_matmul", None)} : (i32) -> tensor<{m}x{n}xi32>')
    t.emit(f'{out} = "linalg.generic"({q}, {w}, {acc}) <{{indexing_maps = {MATMUL_MAPS}, iterator_types = '
           f"{MATMUL_ITERS}, operandSegmentSizes = array<i32: 2, 1>}}> ({{")
    t.emit("^bb0(%l: i8, %r: i8, %o: i32):")
    t.emit('  %e1 = "arith.extsi"(%l) : (i8) -> i32')
    t.emit('  %e2 = "arith.extsi"(%r) : (i8) -> i32')
    t.emit('  %p = "arith.muli"(%e1, %e2) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32')
    t.emit('  %s = "arith.addi"(%o, %p) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32')
    t.emit('  "linalg.yield"(%s) : (i32) -> ()')
    t.emit(f'}}) {_attrs("int_matmul", None)} : (tensor<{m}x{k}xi8>, tensor<{k}x{n}xi8>, tensor<{m}x{n}xi32>) '
           f"-> tensor<{m}x{n}xi32>")
    _TYPES[out] = f"tensor<{m}x{n}xi32>"
    return out


def _dequant(t: _Text, mm: str, s: str, m: int, n: int, fqn: str | None) -> str:
    f32 = f"tensor<{m}x{n}xf32>"
    f = _elementwise(t, [(mm, ID2)], ['%y = "arith.sitofp"(%a0) : (i32) -> f32'], f32, "f32", "dtype_cast", None)
    _TYPES[f] = f32
    d = _elementwise(t, [(f, ID2), (s, ROW)],
                     ['%y = "arith.mulf"(%a0, %a1) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32'],
                     f32, "f32", "mul", fqn)  # fmt: skip
    _TYPES[d] = f32
    return d


def _relu(t: _Text, h: str, shape: str, zero: float, fqn: str | None) -> str:
    body = [f'%c = "arith.constant"() <{{value = {zero!r} : f32}}> : () -> f32',
            '%y = "arith.maximumf"(%a0, %c) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32']
    out = _elementwise(t, [(h, ID2)], body, f"tensor<{shape}xf32>", "f32", "relu", fqn)
    _TYPES[out] = f"tensor<{shape}xf32>"
    return out


def program_text(*, layers: int, rows: int, width: int, head: int, scales: list[float], fqn: bool = True,
                 relu_zero: float = 0.0) -> str:  # fmt: skip
    t = _Text()
    shape = f"{rows}x{width}"
    args = []
    for i in range(layers):
        args += [(f"%w{i}", f"tensor<{width}x{width}xi8>"), (f"%s{i}", f"tensor<{width}xf32>")]
    args += [("%wh", f"tensor<{width}x{head}xi8>"), ("%sh", f"tensor<{head}xf32>"), ("%x", f"tensor<{shape}xf32>")]
    for name, ty in args:
        _TYPES[name] = ty
    h = _relu(t, "%x", shape, relu_zero, "embed" if fqn else None)
    for i in range(layers):
        q = _quantize(t, h, shape, scales[i], i)
        mm = _matmul(t, q, f"%w{i}", rows, width, width)
        d = _dequant(t, mm, f"%s{i}", rows, width, f"layers.{i}.fc" if fqn else None)
        added = _elementwise(t, [(d, ID2), (h, ID2)],
                             ['%y = "arith.addf"(%a0, %a1) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32'],
                             f"tensor<{shape}xf32>", "f32", "add", f"layers.{i}" if fqn else None)  # fmt: skip
        _TYPES[added] = f"tensor<{shape}xf32>"
        h = _relu(t, added, shape, relu_zero, f"layers.{i}.act" if fqn else None)
    q = _quantize(t, h, shape, scales[-1], layers)
    mm = _matmul(t, q, "%wh", rows, width, head)
    out = _dequant(t, mm, "%sh", rows, head, None)
    t.emit(f'"func.return"({out}) : (tensor<{rows}x{head}xf32>) -> ()')
    signature = ", ".join(ty for _, ty in args)
    header = ['"builtin.module"() ({',
              f'  "func.func"() <{{sym_name = "forward", function_type = ({signature}) -> tensor<{rows}x{head}xf32>}}> ({{',
              "  ^bb0(" + ", ".join(f"{n}: {ty}" for n, ty in args) + "):"]  # fmt: skip
    return "\n".join(header + t.lines + ["  }) : () -> ()", "}) : () -> ()", ""])


def build(dest: Path, *, layers: int = 3, rows: int = 4, width: int = 8, head: int = 4, seed: int = 0,
          fqn: bool = True, relu_zero: float = 0.0) -> Path:  # fmt: skip
    """Write the bundle to ``dest`` and return it."""
    rng = np.random.default_rng(seed)
    scales = [float(np.float32(rng.uniform(0.02, 0.06))) for _ in range(layers + 1)]
    text = program_text(layers=layers, rows=rows, width=width, head=head, scales=scales, fqn=fqn, relu_zero=relu_zero)
    weights, kinds = {}, []
    for i in range(layers):
        weights[f"w{i}"] = rng.integers(-20, 20, (width, width), dtype=np.int8)
        weights[f"s{i}"] = rng.uniform(0.01, 0.05, width).astype(np.float32)
    weights["wh"] = rng.integers(-20, 20, (width, head), dtype=np.int8)
    weights["sh"] = rng.uniform(0.01, 0.05, head).astype(np.float32)
    x = rng.normal(0, 1, (rows, width)).astype(np.float32)
    arguments = [*weights.values(), x]
    conversions: list[np.ndarray] = []

    def observe(op, _index, results):
        if "prov.int8_conversion" in op.attributes:
            conversions.append(np.array(results[0]))

    (golden,) = reference.evaluate(reference.parse(text), arguments, observe=observe)
    directory = dest / "programs" / "forward"
    directory.mkdir(parents=True)
    (directory / "model.mlir").write_text(text)
    np.savez(directory / "weights.npz", **weights)
    np.savez(directory / "inputs.npz", x=x)
    np.savez(directory / "outputs.npz", out0=golden)
    np.savez(directory / "int8_conversions.npz", **{f"c{i}": c for i, c in enumerate(conversions)})
    element = {np.dtype(np.int8): "i8", np.dtype(np.float32): "f32"}
    rows_ = [{"index": i, "name": k, "kind": "parameter", "dtype": element[v.dtype], "shape": list(v.shape),
              "source": "weights.npz", "key": k, "target": k} for i, (k, v) in enumerate(weights.items())]  # fmt: skip
    rows_.append({"index": len(rows_), "name": "x", "kind": "input", "dtype": "f32", "shape": list(x.shape),
                  "source": "inputs.npz", "key": "x", "target": None})  # fmt: skip
    files = {f.name: {"bytes": f.stat().st_size, "sha256": file_sha256(f)} for f in sorted(directory.iterdir())}
    manifest = {
        "schema": "m2m.bundle", "format": "int8", "bindings": [],
        "workload": {"name": "repeated", "params": {"layers": layers, "rows": rows, "width": width}, "seed": seed},
        "ir": {"form": "generic", "level": "linalg-on-tensors"},
        "programs": [{"name": "forward", "dir": "programs/forward", "entry": "forward", "files": files,
                      "arguments": rows_,
                      "results": [{"index": 0, "dtype": "f32", "shape": list(golden.shape), "golden": "outputs.npz",
                                   "key": "out0"}],
                      "quantization": {"integer_contractions": layers + 1, "integerized": layers + 1,
                                       "int8_conversions": layers + 1,
                                       "int8_conversion_refinement": [1.0] * (layers + 1)}}],
    }  # fmt: skip
    (dest / "bundle.json").write_text(json.dumps(manifest, indent=1))
    return dest
