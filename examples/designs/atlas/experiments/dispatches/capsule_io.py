"""Full-index Atlas functional experiment. Each physical tensor has its own tile-aligned slot."""

import json
import os
from pathlib import Path

import numpy as np

from merlin.testgen.quantization.floating import _golden, floating_witness, ordered_inputs
from merlin.verification.design_reference import ordered_fp8
from merlin.contracts.numerics.recipes import ordered_matrix_recipe
from merlin.testgen.workload.products import PRODUCT_FORMS, product_pairs


def corpus():
    return Path(os.environ["ATLAS_CAPSULE_CORPUS"]).resolve()


def programs():
    return json.loads((corpus() / "index.json").read_text())["programs"]


def samples(case, design, seed=None):
    folder = corpus() / case["directory"]
    origin = case["origin"]
    kind = origin["kind"]
    if kind == "virtual_tile":
        if seed is None:
            args = [
                np.fromfile(folder / f, np.uint8).reshape(32, 32) for f in ("a0.bin", "a1.bin", "weight.bin")
            ]
        else:
            recipe = ordered_matrix_recipe(design, origin["mapping"])
            a, rhs = ordered_inputs((32, 32, 32), recipe, seed)
            b, _ = ordered_inputs((32, 32, 32), recipe, seed + 1)
            args = [a.view(np.uint8), b.view(np.uint8), rhs.T.view(np.uint8)]
        outputs = [
            np.concatenate((ordered_fp8(args[0], args[2].T)[16:], ordered_fp8(args[1], args[2].T)[:16]))
        ]
        if seed is None:
            assert (outputs[0].view(np.uint32) >> 16).astype("<u2").tobytes() == (
                folder / "output.bin"
            ).read_bytes()
        return args, outputs, set()
    with np.load(folder / "tensors.npz", allow_pickle=False) as z:
        if kind == "torchao_float":
            args = [z[k].copy() for k in ("lhs", "rhs")]
            if seed is None:
                outputs = [z[k].copy() for k in ("lhs_fp8", "rhs_fp8", "result_bf16")]
            else:
                rng = np.random.default_rng(seed)
                args = [rng.permutation(x.flatten()).reshape(x.shape) for x in args]
                outputs = _golden(args, json.loads((folder / "recipe.json").read_text()))
            return args, outputs, set()
        args = [z[f"arg{i}"].copy() for i in range(sum(k.startswith("arg") for k in z.files))]
        outs = [z[f"out{i}"].copy() for i in range(sum(k.startswith("out") for k in z.files))]
    form = origin["form"]
    right = set()
    if form.startswith("ordered"):
        f = form.removeprefix("ordered_")
        right = {b for _, b in product_pairs(f, len(outs))} if f in PRODUCT_FORMS else {1}
    if seed is not None:
        shape = (*args[0].shape[-2:], args[1].shape[-1]) if right else args[0].shape
        _, args, outs = floating_witness(design, origin["mapping"], form, shape, seed)
        outs = list(outs) if isinstance(outs, (list, tuple)) else [outs]
    return args, outs, right


def wire(a, output=False):
    a = np.asarray(a)
    if output and a.dtype == np.float32:
        bits = a.view(np.uint32)
        if np.any(bits & 65535):
            raise ValueError("return cannot be widened exactly from BF16")
        return (bits >> 16).astype("<u2")
    if a.dtype.name == "bfloat16":
        return a.view(np.uint16)
    return a


def tiles(a, transpose=False):
    if transpose:
        a = a.swapaxes(-1, -2)
    if a.ndim == 1:
        a = np.broadcast_to(a, (32, len(a)))
    prefix = a.shape[:-2]
    m, n = a.shape[-2:]
    mt, nt = (m + 31) // 32, (n + 31) // 32
    padded = np.zeros((*prefix, 32 * mt, 32 * nt), a.dtype)
    padded[..., :m, :n] = a
    blocks = padded.reshape(-1, mt, 32, nt, 32).transpose(0, 1, 3, 2, 4)
    if a.dtype == np.uint16:
        blocks = blocks.reshape(-1, 32, 2, 16).transpose(0, 2, 1, 3)
    return blocks.tobytes()


def unpack(buf, expected):
    shape = expected.shape
    m, n = shape[-2:]
    mt, nt = (m + 31) // 32, (n + 31) // 32
    raw = np.frombuffer(buf, expected.dtype)
    if expected.dtype == np.uint16:
        raw = raw.reshape(-1, 2, 32, 16).transpose(0, 2, 1, 3).copy()
    return (
        raw.reshape(-1, mt, nt, 32, 32)
        .transpose(0, 1, 3, 2, 4)
        .reshape(*shape[:-2], mt * 32, nt * 32)[..., :m, :n]
    )


def layout(args, outs, right):
    def entry(a, index, base, transpose):
        return dict(
            address=base + index * 0x10000, shape=list(a.shape), dtype=a.dtype.name, transpose=transpose
        )

    return dict(
        abi="atlas.capsules.tiled",
        inputs=[entry(wire(a), i, 0x90000000, i in right) for i, a in enumerate(args)],
        outputs=[entry(wire(a, True), i, 0x90100000, False) for i, a in enumerate(outs)],
    )
