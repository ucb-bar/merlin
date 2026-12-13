"""Program families cut from a real model: the work around the contractions that a matmul probe never sees.

The probe's first families (``matmul``, ``matmul_bias``, ``matmul_chain``) exercise one
or two integer products. A quantized CNN is more than its products: after
Merlin's ``prepare`` every convolution arrives as an int8 im2col matmul wrapped in host
operations (padding, strided slices, NCHW/NHWC transposes and reshapes, a concat of the
kernel taps, the weight's own OIHW layout change), followed by a float epilogue
(``sitofp``, the activation scale, the per-channel weight scale, the bias add), and the
blocks add residuals, apply ReLU, quantize back to int8 (``roundeven``, clamp), max-pool,
average-pool and finish with a fully connected layer. A compiler graded on products alone
can win every product and still lose the model to that work (see ``docs/model-coverage.md``).

Each family here writes a program in the same prepared form as the model, op for op, at
generated extents scaled to fit ``max_dim``:

============  =================================================================================
``conv``      one quantized convolution layer: int8 NCHW input, OIHW weights, padding and the
              im2col slices, transposes and concat, the int8 product, the float epilogue
              (activation scale, per-channel scale, bias), ReLU, int8 quantization
``residual``  a bottleneck's last 1x1 convolution, its bias, the residual add (an identity
              shortcut in ``f32``, or a 1x1 projection of the block input at stride 1 or 2),
              ReLU; returns the ``f32`` sum and its int8 quantization, as the model's two users
``pool``      the stem's 3x3 stride-2 max pool on ``f32`` (padded with -inf) or the global
              average pool (``linalg.reduce`` then a divide), each quantized to int8
``fc``        the classifier: quantize the pooled ``f32`` features, transpose the ``[N, C]``
              weights, one-row int8 product, float epilogue; returns ``f32`` logits
``block``     a whole bottleneck block: three convolutions (1x1, 3x3 at stride 1 or 2, 1x1),
              each with its epilogue and quantization, the shortcut (identity or projection),
              the residual add and ReLU; ``f32`` in, ``f32`` out
============  =================================================================================

With a workload profile, the sampler weights observed template geometries by their
frequency in the selected phases. Without observations it exercises a small set of
generic cases uniformly. Channel counts and spatial sizes are uniform under
``max_dim``: the im2col rows ``Ho * Wo``, the input channels per kernel tap
(``k * k * C <= max_dim`` when it fits) and the output channels are each at most ``max_dim``.

Scales are ``arith.constant`` splats chosen from the shape so that values stay in range
(no family saturates most of its int8 outputs); per-channel weight scales and biases are
``f32`` arguments, as in the prepared model. Every family is checked like the others by
:mod:`merlin.oot.grading.run`: Merlin's reference evaluates the program on seeded inputs
(int8 over the full range, ``f32`` standard normal), integer outputs must match byte for
byte and ``f32`` outputs under ``merlin.verification``'s float policy.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

#: RMS of the int8 values a convolution reads: uniform full-range arguments, or values quantized at
#: :data:`QUANT` from roughly unit-variance floats (block internals).
UNIFORM_RMS, QUANTIZED_RMS = 74.0, 32.0
#: The reciprocal scale every family quantizes with: |x| > 4 saturates.
QUANT = 32.0


def _f32(value: float) -> str:
    """An f32 literal MLIR parses exactly (the value rounded to f32 first)."""
    import numpy as np

    return repr(float(np.float32(value)))


def _t(shape, element: str) -> str:
    dims = "x".join(str(d) for d in shape)
    return f"tensor<{dims}x{element}>" if dims else f"tensor<{element}>"


def _ids(rank: int) -> str:
    names = ", ".join(f"d{i}" for i in range(rank))
    return f"({names})"


class Writer:
    """Prepared-form ops, written one per line with fresh SSA names (the forms ``prepare`` emits)."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.count = 0

    def fresh(self, stem: str = "v") -> str:
        self.count += 1
        return f"%{stem}{self.count}"

    def emit(self, text: str) -> None:
        self.lines.extend("    " + line for line in text.splitlines())

    def constant(self, value: str, element: str) -> str:
        name = self.fresh("c")
        self.emit(f"{name} = arith.constant {value} : {element}")
        return name

    def splat(self, value: str, element: str, shape) -> str:
        scalar, name = self.constant(value, element), self.fresh("s")
        self.emit(f"{name} = tensor.splat {scalar} : {_t(shape, element)}")
        return name

    def empty(self, shape, element: str) -> str:
        name = self.fresh("e")
        self.emit(f"{name} = tensor.empty() : {_t(shape, element)}")
        return name

    def generic(self, inputs, output, maps, iterators, body: Callable[[list[str]], list[str]], init=None) -> str:
        """``linalg.generic`` over ``inputs`` ((name, shape, element)) into ``output`` (shape, element)."""
        shape, element = output
        init = init or self.empty(shape, element)
        name = self.fresh()
        args = [self.fresh("a") for _ in [*inputs, output]]
        block = ", ".join(f"{a}: {e}" for a, (_, _, e) in zip(args, [*inputs, (None, None, element)], strict=True))
        lines = body(args)
        affine = ", ".join(f"affine_map<{m}>" for m in maps)
        iters = ", ".join(f'"{i}"' for i in iterators)
        ins = ", ".join(n for n, _, _ in inputs)
        types = ", ".join(_t(s, e) for _, s, e in inputs)
        self.emit(f"""{name} = linalg.generic {{indexing_maps = [{affine}], iterator_types = [{iters}]}} \
ins({ins} : {types}) outs({init} : {_t(shape, element)}) {{
^bb0({block}):
""" + "\n".join("  " + line for line in lines) + f"""
}} -> {_t(shape, element)}""")
        return name

    # ---- layout ----------------------------------------------------------------------------

    def transpose(self, value: str, shape, element: str, permutation) -> tuple[str, list[int]]:
        out = [shape[p] for p in permutation]
        init, name = self.empty(out, element), self.fresh()
        perm = ", ".join(map(str, permutation))
        self.emit(f"{name} = linalg.transpose ins({value}:{_t(shape, element)}) outs({init}:{_t(out, element)}) "
                  f"permutation = [{perm}]")
        return name, out

    def reshape(self, value: str, shape, element: str, out) -> str:
        """Collapse to one dimension, then expand to ``out``: how ``prepare`` spells ``view``."""
        size, flat = math.prod(shape), value
        if len(shape) != 1:
            flat = self.fresh()
            group = ", ".join(f"{i} : i64" for i in range(len(shape)))
            self.emit(f"{flat} = tensor.collapse_shape {value} [[{group}]] : {_t(shape, element)} into "
                      f"{_t([size], element)}")
        if len(out) == 1:
            return flat
        name, group = self.fresh(), ", ".join(f"{i} : i64" for i in range(len(out)))
        dims = ", ".join(map(str, out))
        self.emit(f"{name} = tensor.expand_shape {flat} [[{group}]] output_shape [{dims}] : {_t([size], element)} "
                  f"into {_t(out, element)}")
        return name

    def slice(self, value: str, shape, element: str, offsets, sizes, strides) -> str:
        name = self.fresh()
        self.emit(f"{name} = tensor.extract_slice {value}[{', '.join(map(str, offsets))}] "
                  f"[{', '.join(map(str, sizes))}] [{', '.join(map(str, strides))}] : {_t(shape, element)} to "
                  f"{_t(sizes, element)}")
        return name

    def pad(self, value: str, shape, element: str, pad: int, fill: str) -> tuple[str, list[int]]:
        """Insert into a splat of ``fill``, ``pad`` on each side of the last two dimensions."""
        out = [*shape[:-2], shape[-2] + 2 * pad, shape[-1] + 2 * pad]
        base, name = self.splat(fill, element, out), self.fresh()
        offsets = ", ".join(map(str, [0] * (len(shape) - 2) + [pad, pad]))
        self.emit(f"{name} = tensor.insert_slice {value} into {base}[{offsets}] [{', '.join(map(str, shape))}] "
                  f"[{', '.join(['1'] * len(shape))}] : {_t(shape, element)} into {_t(out, element)}")
        return name, out

    # ---- compute -----------------------------------------------------------------------------

    def matmul(self, lhs: str, rhs: str, m: int, k: int, n: int) -> str:
        """``aten._int_mm``: int8 x int8 -> i32, accumulator initialised by a zero splat."""
        init = self.splat("0", "i32", [m, n])
        return self.generic(
            [(lhs, [m, k], "i8"), (rhs, [k, n], "i8")], ([m, n], "i32"),
            ["(d0, d1, d2) -> (d0, d2)", "(d0, d1, d2) -> (d2, d1)", "(d0, d1, d2) -> (d0, d1)"],
            ["parallel", "parallel", "reduction"],
            lambda a: [f"%wx = arith.extsi {a[0]} : i8 to i32", f"%wy = arith.extsi {a[1]} : i8 to i32",
                       "%prod = arith.muli %wx, %wy : i32",
                       f"%next = arith.addi {a[2]}, %prod : i32", "linalg.yield %next : i32"],
            init=init,
        )  # fmt: skip

    def elementwise(self, inputs, shape, element: str, line: Callable[[list[str]], list[str]],
                    maps: list[str] | None = None) -> str:  # fmt: skip
        rank = len(shape)
        identity = f"{_ids(rank)} -> {_ids(rank)}"
        maps = maps or [identity] * len(inputs)
        return self.generic(inputs, (shape, element), [*maps, identity], ["parallel"] * rank, line)

    def dequantize(self, acc: str, m: int, n: int, act_scale: float, channel_scale: str) -> str:
        """``sitofp``, times the activation scale (a full splat), times the per-channel scale."""
        wide = self.elementwise([(acc, [m, n], "i32")], [m, n], "f32",
                                lambda a: [f"%f = arith.sitofp {a[0]} : i32 to f32", "linalg.yield %f : f32"])
        splat = self.splat(_f32(act_scale), "f32", [m, n])
        scaled = self.elementwise([(wide, [m, n], "f32"), (splat, [m, n], "f32")], [m, n], "f32",
                                  lambda a: [f"%p = arith.mulf {a[0]}, {a[1]} : f32", "linalg.yield %p : f32"])
        return self.elementwise(
            [(scaled, [m, n], "f32"), (channel_scale, [n], "f32")], [m, n], "f32",
            lambda a: [f"%p = arith.mulf {a[0]}, {a[1]} : f32", "linalg.yield %p : f32"],
            maps=["(d0, d1) -> (d0, d1)", "(d0, d1) -> (d1)"],
        )  # fmt: skip

    def bias(self, value: str, shape, bias: str) -> str:
        """Add a per-channel bias: dimension 1 of NCHW (expanded to Cx1x1), or the last of a 2-D tensor."""
        if len(shape) == 4:
            wide = self.reshape(bias, [shape[1]], "f32", [1, shape[1], 1, 1])
            maps = [f"{_ids(4)} -> {_ids(4)}", "(d0, d1, d2, d3) -> (d0, d1, 0, 0)"]
            return self.elementwise([(value, shape, "f32"), (wide, [1, shape[1], 1, 1], "f32")], shape, "f32",
                                    lambda a: [f"%s = arith.addf {a[0]}, {a[1]} : f32", "linalg.yield %s : f32"],
                                    maps=maps)  # fmt: skip
        return self.elementwise([(value, shape, "f32"), (bias, [shape[-1]], "f32")], shape, "f32",
                                lambda a: [f"%s = arith.addf {a[0]}, {a[1]} : f32", "linalg.yield %s : f32"],
                                maps=["(d0, d1) -> (d0, d1)", "(d0, d1) -> (d1)"])  # fmt: skip

    def add(self, lhs: str, rhs: str, shape) -> str:
        return self.elementwise([(lhs, shape, "f32"), (rhs, shape, "f32")], shape, "f32",
                                lambda a: [f"%s = arith.addf {a[0]}, {a[1]} : f32", "linalg.yield %s : f32"])

    def relu(self, value: str, shape) -> str:
        return self.elementwise([(value, shape, "f32")], shape, "f32", lambda a: [
            "%zero = arith.constant 0.000000e+00 : f32", f"%neg = arith.cmpf olt, {a[0]}, %zero : f32",
            f"%r = arith.select %neg, %zero, {a[0]} : f32", "linalg.yield %r : f32"])  # fmt: skip

    def quantize(self, value: str, shape, scale: float) -> str:
        """``quantize_per_tensor`` as ``prepare`` lowers it: times 1/scale, round half to even, clamp, ``fptosi``."""
        scale_t, zero = self.splat(_f32(scale), "f32", []), self.splat("0", "i64", [])
        recip = self.generic([(scale_t, [], "f32")], ([], "f32"), ["() -> ()", "() -> ()"], [], lambda a: [
            "%one = arith.constant 1.000000e+00 : f32", f"%r = arith.divf %one, {a[0]} : f32",
            "linalg.yield %r : f32"])  # fmt: skip
        low, high = self.constant("-1.280000e+02", "f32"), self.constant("1.270000e+02", "f32")
        rank = len(shape)
        scalar = f"{_ids(rank)} -> ()"
        identity = f"{_ids(rank)} -> {_ids(rank)}"
        return self.generic(
            [(value, shape, "f32"), (recip, [], "f32"), (zero, [], "i64")], (shape, "i8"),
            [identity, scalar, scalar, identity], ["parallel"] * rank,
            lambda a: [f"%m = arith.mulf {a[0]}, {a[1]} : f32", "%r = math.roundeven %m : f32",
                       f"%z = arith.sitofp {a[2]} : i64 to f32", "%s = arith.addf %r, %z : f32",
                       f"%lo = arith.maximumf %s, {low} : f32", f"%hi = arith.minimumf %lo, {high} : f32",
                       "%ord = arith.cmpf ord, %hi, %hi : f32", "%nan = arith.constant 0.000000e+00 : f32",
                       "%c = arith.select %ord, %hi, %nan : f32", "%q = arith.fptosi %c : f32 to i8",
                       "linalg.yield %q : i8"],
        )  # fmt: skip

    # ---- layers --------------------------------------------------------------------------------

    def conv(self, x: str, shape, weights: str, scale: str, bias: str, out_channels: int, kernel: int,
             stride: int, act_scale: float) -> tuple[str, list[int]]:  # fmt: skip
        """A quantized convolution as ``prepare`` presents it: int8 im2col product, float epilogue, NCHW + bias."""
        c = shape[1]
        pad = kernel // 2
        source, padded = (self.pad(x, shape, "i8", pad, "0") if pad else (x, list(shape)))
        hp, wp = padded[2], padded[3]
        ho, wo = (hp - kernel) // stride + 1, (wp - kernel) // stride + 1
        taps = []
        for i in range(kernel):
            for j in range(kernel):
                rows = self.slice(source, padded, "i8", [0, 0, i, 0], [1, c, ho, wp], [1, 1, stride, 1])
                tap = self.slice(rows, [1, c, ho, wp], "i8", [0, 0, 0, j], [1, c, ho, wo], [1, 1, 1, stride])
                nhwc, nshape = self.transpose(tap, [1, c, ho, wo], "i8", [0, 2, 3, 1])
                taps.append(self.reshape(nhwc, nshape, "i8", [ho * wo, c]))
        k = kernel * kernel * c
        if len(taps) == 1:
            lhs = taps[0]
        else:
            lhs = self.fresh()
            types = ", ".join(_t([ho * wo, c], "i8") for _ in taps)
            self.emit(f"{lhs} = tensor.concat dim(1) {', '.join(taps)} : ({types}) -> {_t([ho * wo, k], 'i8')}")
        ohwi, oshape = self.transpose(weights, [out_channels, c, kernel, kernel], "i8", [0, 2, 3, 1])
        flat = self.reshape(ohwi, oshape, "i8", [out_channels, k])
        rhs, _ = self.transpose(flat, [out_channels, k], "i8", [1, 0])
        acc = self.matmul(lhs, rhs, ho * wo, k, out_channels)
        real = self.dequantize(acc, ho * wo, out_channels, act_scale, scale)
        nhwc = self.reshape(real, [ho * wo, out_channels], "f32", [1, ho, wo, out_channels])
        nchw, nshape = self.transpose(nhwc, [1, ho, wo, out_channels], "f32", [0, 3, 1, 2])
        return self.bias(nchw, nshape, bias), nshape

    def maxpool(self, x: str, shape) -> tuple[str, list[int]]:
        """3x3 stride-2 max pool with padding 1, on ``f32`` padded with -inf (``max_pool2d``)."""
        source, padded = self.pad(x, shape, "f32", 1, "0xFF800000")
        ho, wo = (padded[2] - 3) // 2 + 1, (padded[3] - 3) // 2 + 1
        out = [shape[0], shape[1], ho, wo]
        init = self.splat("0xFF800000", "f32", out)
        window = self.empty([3, 3], "f32")
        name = self.generic(
            [(source, padded, "f32"), (window, [3, 3], "f32")], (out, "f32"),
            ["(d0, d1, d2, d3, d4, d5) -> (d0, d1, ((d2 * 2) + d4), ((d3 * 2) + d5))",
             "(d0, d1, d2, d3, d4, d5) -> (d4, d5)", "(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)"],
            ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"],
            lambda a: [f"%nan = arith.cmpf uno, {a[0]}, {a[0]} : f32", f"%gt = arith.cmpf ogt, {a[0]}, {a[2]} : f32",
                       "%take = arith.ori %nan, %gt : i1", f"%m = arith.select %take, {a[0]}, {a[2]} : f32",
                       "linalg.yield %m : f32"],
            init=init,
        )  # fmt: skip
        return name, out

    def avgpool(self, x: str, shape) -> tuple[str, list[int]]:
        """Global average pool (``mean`` over H and W): ``linalg.reduce`` of a sum, then divide by H*W."""
        n, c, h, w = shape
        init, total = self.splat("0.000000e+00", "f32", [n, c]), self.fresh()
        self.emit(f"""{total} = linalg.reduce ins({x}:{_t(shape, 'f32')}) outs({init}:{_t([n, c], 'f32')}) \
dimensions = [2, 3]
  (%in: f32, %acc: f32) {{
    %sum = arith.addf %in, %acc : f32
    linalg.yield %sum : f32
  }}""")  # fmt: skip
        count = self.splat(_f32(h * w), "f32", [n, c])
        mean = self.elementwise([(total, [n, c], "f32"), (count, [n, c], "f32")], [n, c], "f32",
                                lambda a: [f"%q = arith.divf {a[0]}, {a[1]} : f32", "linalg.yield %q : f32"])
        return mean, [n, c]


@dataclass(frozen=True)
class Arg:
    name: str
    shape: tuple[int, ...]
    element: str


def module(args: list[Arg], body: Writer, results: list[tuple[str, list[int], str]]) -> str:
    """``func.func @forward`` with ``args`` and ``results`` ((value, shape, element)), around ``body``."""
    params = ", ".join(f"%{a.name}: {_t(a.shape, a.element)}" for a in args)
    types = [_t(s, e) for _, s, e in results]
    rtype = types[0] if len(types) == 1 else f"({', '.join(types)})"
    ret = f"    func.return {', '.join(v for v, _, _ in results)} : {', '.join(types)}"
    return "module {\n  func.func @forward(" + params + f") -> {rtype} {{\n" + "\n".join(body.lines) + \
        f"\n{ret}\n  }}\n}}\n"  # fmt: skip


def _pattern(rng, observations, default):
    if observations:
        selected, = rng.choices(observations, weights=[row["count"] for row in observations])
        return selected["pattern"]
    return rng.choice(default)


def _spatial(rng: random.Random, max_dim: int) -> tuple[int, int]:
    """An output size ``(Ho, Wo)`` with at most ``max_dim`` positions, square more often than not."""
    side = max(1, math.isqrt(max_dim))
    ho = rng.randint(1, side)
    wo = ho if rng.random() < 0.5 else rng.randint(1, max(1, max_dim // ho))
    return ho, wo


def _input_size(rng: random.Random, out: int, kernel: int, stride: int) -> int:
    """An input extent that a ``kernel`` with padding ``kernel // 2`` and ``stride`` maps to ``out``."""
    return (out - 1) * stride + kernel - 2 * (kernel // 2) + rng.randint(0, stride - 1)


def _act_scale(rms: float, k: int) -> float:
    """The activation scale that brings an int8 product of reduction ``k`` to unit variance (with unit
    weight scales): 1 / (rms of the activations * rms of uniform int8 weights * sqrt(k))."""
    return 1.0 / (rms * UNIFORM_RMS * math.sqrt(k))


# ---- the families ------------------------------------------------------------------------------------


def conv_program(shape: dict) -> str:
    c, f, kernel, stride, h, w = (shape[k] for k in ("c", "f", "kernel", "stride", "h", "w"))
    args = [Arg("input", (1, c, h, w), "i8"), Arg("weights", (f, c, kernel, kernel), "i8"),
            Arg("scale", (f,), "f32"), Arg("bias", (f,), "f32")]  # fmt: skip
    body = Writer()
    value, out = body.conv("%input", [1, c, h, w], "%weights", "%scale", "%bias", f, kernel, stride,
                           _act_scale(UNIFORM_RMS, kernel * kernel * c))  # fmt: skip
    q = body.quantize(body.relu(value, out), out, 1 / QUANT)
    return module(args, body, [(q, out, "i8")])


def draw_conv(rng: random.Random, max_dim: int, observations=()) -> dict:
    kernel, stride = _pattern(rng, observations, [(k, s) for k in (1, 3, 5) for s in (1, 2)])
    ho, wo = _spatial(rng, max_dim)
    return {"c": rng.randint(1, max(1, max_dim // (kernel * kernel))), "f": rng.randint(1, max_dim),
            "kernel": kernel, "stride": stride, "h": _input_size(rng, ho, kernel, stride),
            "w": _input_size(rng, wo, kernel, stride)}  # fmt: skip


def residual_program(shape: dict) -> str:
    cm, f, ho, wo = shape["cm"], shape["f"], shape["ho"], shape["wo"]
    out = [1, f, ho, wo]
    args = [Arg("input", (1, cm, ho, wo), "i8"), Arg("weights", (f, cm, 1, 1), "i8"),
            Arg("scale", (f,), "f32"), Arg("bias", (f,), "f32")]  # fmt: skip
    body = Writer()
    main, _ = body.conv("%input", [1, cm, ho, wo], "%weights", "%scale", "%bias", f, 1, 1,
                        _act_scale(UNIFORM_RMS, cm))  # fmt: skip
    if shape["shortcut"] == "identity":
        args.append(Arg("shortcut", tuple(out), "f32"))
        skip = "%shortcut"
    else:
        cin, h, w, stride = shape["cin"], shape["h"], shape["w"], shape["stride"]
        args += [Arg("block_input", (1, cin, h, w), "i8"), Arg("projection", (f, cin, 1, 1), "i8"),
                 Arg("projection_scale", (f,), "f32"), Arg("projection_bias", (f,), "f32")]  # fmt: skip
        skip, _ = body.conv("%block_input", [1, cin, h, w], "%projection", "%projection_scale", "%projection_bias",
                            f, 1, stride, _act_scale(UNIFORM_RMS, cin))  # fmt: skip
    total = body.relu(body.add(main, skip, out), out)
    q = body.quantize(total, out, 1 / QUANT)
    return module(args, body, [(total, out, "f32"), (q, out, "i8")])


def draw_residual(rng: random.Random, max_dim: int, observations=()) -> dict:
    kind, stride = _pattern(rng, observations, [("identity", 1), ("projection", 1), ("projection", 2)])
    ho, wo = _spatial(rng, max_dim)
    shape = {"cm": rng.randint(1, max_dim), "f": rng.randint(1, max_dim), "ho": ho, "wo": wo, "shortcut": kind}
    if kind == "projection":
        shape |= {"cin": rng.randint(1, max_dim), "stride": stride, "h": _input_size(rng, ho, 1, stride),
                  "w": _input_size(rng, wo, 1, stride)}  # fmt: skip
    return shape


def pool_program(shape: dict) -> str:
    c, h, w = shape["c"], shape["h"], shape["w"]
    body = Writer()
    pooled, out = (body.maxpool if shape["pool"] == "max" else body.avgpool)("%input", [1, c, h, w])
    q = body.quantize(pooled, out, 1 / QUANT)
    return module([Arg("input", (1, c, h, w), "f32")], body, [(q, out, "i8")])


def draw_pool(rng: random.Random, max_dim: int, observations=()) -> dict:
    kind, = _pattern(rng, observations, [("max",), ("avg",)])
    ho, wo = _spatial(rng, max_dim)
    if kind == "max":  # 3x3, stride 2, padding 1
        h, w = _input_size(rng, ho, 3, 2), _input_size(rng, wo, 3, 2)
    else:
        h, w = ho, wo
    return {"pool": kind, "c": rng.randint(1, max_dim), "h": h, "w": w}


def fc_program(shape: dict) -> str:
    c, n = shape["c"], shape["n"]
    args = [Arg("features", (1, c), "f32"), Arg("weights", (n, c), "i8"), Arg("scale", (n,), "f32"),
            Arg("bias", (n,), "f32")]  # fmt: skip
    body = Writer()
    q = body.quantize("%features", [1, c], 1 / QUANT)
    rhs, _ = body.transpose("%weights", [n, c], "i8", [1, 0])
    acc = body.matmul(q, rhs, 1, c, n)
    real = body.dequantize(acc, 1, n, _act_scale(QUANTIZED_RMS, c), "%scale")
    return module(args, body, [(body.bias(real, [1, n], "%bias"), [1, n], "f32")])


def draw_fc(rng: random.Random, max_dim: int, observations=()) -> dict:
    return {"c": rng.randint(1, max_dim), "n": rng.randint(1, max_dim)}


def bottleneck(body: Writer, x: str, shape, cm: int, f: int, stride: int, projection: bool,
               prefix: str = "") -> tuple[str, list[int], list[Arg]]:  # fmt: skip
    """A bottleneck block on the ``f32`` tensor ``x`` (NCHW ``shape``): its output, shape and the arguments it reads.

    Quantize ``x``; 1x1 to ``cm`` channels, 3x3 at ``stride``, 1x1 to ``f``, each with its epilogue,
    ReLU and quantization except the last; add the shortcut (``x`` itself, or a 1x1 projection of the
    quantized ``x`` at ``stride``); ReLU. Arguments are named ``<prefix><layer>_{weights,scale,bias}``.
    """
    cin = shape[1]
    args = []
    for name, (o, i, k) in (("reduce", (cm, cin, 1)), ("spatial", (cm, cm, 3)), ("expand", (f, cm, 1)),
                            *((("projection", (f, cin, 1)),) if projection else ())):  # fmt: skip
        args += [Arg(f"{prefix}{name}_weights", (o, i, k, k), "i8"), Arg(f"{prefix}{name}_scale", (o,), "f32"),
                 Arg(f"{prefix}{name}_bias", (o,), "f32")]  # fmt: skip

    def layer(value, at, name, out_channels, kernel, step, k):
        return body.conv(value, at, f"%{prefix}{name}_weights", f"%{prefix}{name}_scale", f"%{prefix}{name}_bias",
                         out_channels, kernel, step, _act_scale(QUANTIZED_RMS, k))  # fmt: skip

    q = body.quantize(x, shape, 1 / QUANT)
    a, sa = layer(q, shape, "reduce", cm, 1, 1, cin)
    a = body.quantize(body.relu(a, sa), sa, 1 / QUANT)
    b, sb = layer(a, sa, "spatial", cm, 3, stride, 9 * cm)
    b = body.quantize(body.relu(b, sb), sb, 1 / QUANT)
    main, out = layer(b, sb, "expand", f, 1, 1, cm)
    skip = layer(q, shape, "projection", f, 1, stride, cin)[0] if projection else x
    return body.relu(body.add(main, skip, out), out), out, args


def block_program(shape: dict) -> str:
    cin, cm, f, h, w, stride = (shape[k] for k in ("cin", "cm", "f", "h", "w", "stride"))
    body = Writer()
    total, out, args = bottleneck(body, "%input", [1, cin, h, w], cm, f, stride, shape["shortcut"] == "projection")
    return module([Arg("input", (1, cin, h, w), "f32"), *args], body, [(total, out, "f32")])


def draw_block(rng: random.Random, max_dim: int, observations=()) -> dict:
    kind, stride = _pattern(rng, observations, [("identity", 1), ("projection", 1), ("projection", 2)])
    cm = rng.randint(1, max(1, max_dim // 4))
    f = 4 * cm  # the bottleneck's expansion
    ho, wo = _spatial(rng, max_dim // stride**2 or 1)
    h, w = _input_size(rng, ho, 3, stride), _input_size(rng, wo, 3, stride)
    cin = f if kind == "identity" else rng.randint(1, max_dim)
    return {"cin": cin, "cm": cm, "f": f, "h": h, "w": w, "stride": stride, "shortcut": kind}


@dataclass(frozen=True)
class Family:
    """A program family: draws a shape (``draw(rng, max_dim)``) and writes its program (``program(shape)``)."""

    draw: Callable[..., dict]
    program: Callable[[dict], str]


FAMILIES = {
    "conv": Family(draw_conv, conv_program),
    "residual": Family(draw_residual, residual_program),
    "pool": Family(draw_pool, pool_program),
    "fc": Family(draw_fc, fc_program),
    "block": Family(draw_block, block_program),
}


def tag(shape: dict) -> str:
    """A short, filename-safe label of a drawn shape, for program names."""
    return "x".join(str(v)[0] if isinstance(v, str) else str(v) for v in shape.values())


def draw(kind: str, rng: random.Random, max_dim: int, observations=()) -> tuple[dict, str]:
    """One program of family ``kind``: its shape, and its text in MLIR's generic form.

    The generic form is how a prepared model reaches a compiler (``prepare`` prints it), and parsing
    it builds no implicit regions: xDSL's custom parser for ``linalg.transpose`` builds its body
    through a process-wide builder, which threads grading programs in parallel must not share.
    """
    from merlin.compiler.frontend import ir

    family = FAMILIES[kind]
    shape = family.draw(rng, max_dim, observations)
    return shape, ir.print_generic(ir.parse(family.program(shape)))


def workload_witnesses(profile, root):
    """One size-bounded prepared-form test for each distinct observed geometry."""
    from merlin.common.digest import canonical_sha256

    if profile.get("integer_template_mappings") == []:
        return
    rng = random.Random(0)
    digest = canonical_sha256(profile)
    for kind, rows in sorted(profile["patterns"].items()):
        for i, row in enumerate(rows):
            folder = root / kind / str(i)
            folder.mkdir(parents=True)
            shape, text = draw(kind, rng, 8, [row])
            (folder / "program.mlir").write_text(text)
            yield folder, {"kind": "workload_family", "family": kind, "shape": shape,
                           "pattern": row["pattern"], "observed_count": row["count"], "profile_sha256": digest}


__all__ = ["FAMILIES", "Arg", "Family", "Writer", "bottleneck", "draw", "module", "tag"]
