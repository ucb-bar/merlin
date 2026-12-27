"""Register independent PyTorch tile references for capture and replay."""

from functools import cache
from pathlib import Path


KINDS = {"signed_i8_i32", "ordered_fp8_bf16", "anchored_fp8_bf16",
         "mxq_mxfp8", "mxq_mxfp4", "mxq_mxfp6_lut"}


def reference_module(kind):
    """Only the built-in arithmetic models are executable, even for an imported capture."""
    import sys

    return sys.modules[__name__] if kind in KINDS else None


def reference_source(kind):
    if kind not in KINDS:
        raise ValueError(f"unknown CPU tile reference {kind!r}")
    return Path(__file__)


def register_tile(recipe, reference):
    import torch

    kind = reference["kind"]
    if kind not in KINDS:
        raise ValueError(f"unknown CPU tile reference {kind!r}")
    shape = tuple(reference["output_shape"])
    if kind == "signed_i8_i32":
        return bind_reference(recipe, reference, signed_i8_i32_tile, tile_result(shape, torch.int32))
    if kind == "ordered_fp8_bf16":
        evaluate = ordered_fp8_tile
    elif kind == "anchored_fp8_bf16":
        evaluate = anchored_fp8_tile
    else:
        lanes = tuple(map(tuple, reference["lanes"]))
        evaluate = (mx_fp8_tile(lanes) if kind == "mxq_mxfp8" else
                    mx_packed_tile(lanes, kind, depth=reference.get("depth", 2 * len(lanes)), shape=shape))
    return bind_reference(recipe, reference, evaluate, tile_result(shape, torch.bfloat16))


def bind_reference(recipe, reference, implementation, abstract):
    from m2m.contract_tile import register_implementation

    identity = (reference["unit"], recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
    register_implementation(*identity, implementation, fake=abstract)
    return identity


def signed_i8_i32_tile(lhs, rhs, seed=None):
    """Evaluate the exact raw dot in CPU Torch with a widened intermediate."""
    import torch

    if seed is not None:
        raise ValueError("the selected tile does not take a seed")
    return (lhs.to(torch.int64) @ rhs.to(torch.int64)).to(torch.int32)


@cache
def tile_result(shape, dtype):
    def abstract(lhs, rhs, seed=None):
        return lhs.new_empty(shape, dtype=dtype)

    return abstract


def ordered_fp8_tile(lhs, rhs, seed=None):
    """One BF16 rounding after each exact FP8 product addition."""
    import torch

    a, b = lhs.float(), rhs.float()
    total = lhs.new_zeros((len(a), len(b)), dtype=torch.bfloat16) if seed is None else seed
    for x, y in zip(a.T, b.T, strict=True):
        total = (total.float() + x[:, None] * y).bfloat16()
    return total


def anchored_fp8_tile(lhs, rhs, seed=None):
    """Independent vector calculation in powers of two, including the rounded seed."""
    import torch

    a, b = lhs.double(), rhs.double()
    products = a[:, None, :] * b[None, :, :]
    if seed is not None:
        products = torch.cat((products, seed.double().unsqueeze(-1)), dim=-1)
    magnitudes = products.abs().amax(-1)
    headroom = (a.shape[1] + 1).bit_length() + 1
    shift = torch.frexp(magnitudes).exponent - 1 + headroom - 31
    aligned = torch.trunc(torch.ldexp(products, -shift.unsqueeze(-1)))
    total = aligned.sum(-1).to(torch.int32).double()
    return torch.ldexp(total, shift).bfloat16()


@cache
def mx_fp8_tile(lanes):
    def evaluate(lhs, rhs, seed=None):
        import torch

        if seed is not None:
            raise ValueError("the selected tile does not take a seed")
        a, b = (x.contiguous().view(torch.float8_e4m3fn).float() for x in (lhs[:, :-1], rhs[:-1]))
        return _mx_block(a, b, lhs[:, -1:], rhs[-1:, :], lanes)
    return evaluate


def _mx_block(a, b, sa, sb, lanes):
    """Compose the independent MXQuant arithmetic from its public primitives."""
    import torch
    from mxq import arith, matmul
    from mxq.element_quant import float_em

    def product(a, b):
        value = arith.flush_product(arith.truncate_significand(a * b, 3), -16)
        return value.clamp(-448, 448)

    def rounded(value, e, m):
        result = float_em.quantize(value, e, m, rounding_mode="rne", grid="ieee")
        return torch.where(result == 0, 0., result)

    def add(a, b, e, m):
        return arith.exact_add(rounded(a, e, m), rounded(b, e, m), e, m)

    arithmetic = matmul.Arithmetic("truncated_product", product, add, lambda x, y: add(x, y, 8, 7))
    left, right = (torch.exp2(x.view(torch.uint8).float() - 127) for x in (sa, sb))
    return matmul.systolic(a.T.contiguous(), left.T.contiguous(), b, right, arithmetic, lanes,
                           size=len(lanes), block_size=2 * len(lanes)).bfloat16()


@cache
def mx_packed_tile(lanes, kind, *, depth, shape):
    """Unpack paired nibbles and optional little-endian codebooks from each scale plane."""
    import torch
    from m2m.ir.float_storage import decode

    lut = kind == "mxq_mxfp6_lut"
    groups, tail = divmod(depth, 2 * len(lanes))
    if kind not in {"mxq_mxfp4", "mxq_mxfp6_lut"} or tail or not groups:
        raise ValueError("unsupported packed MX numerical profile")

    def unpack(value, extent, axis):
        pairs = extent // 2
        size = pairs * depth
        end = size + groups * extent
        if extent % 2 or value.shape != (1, end + (pairs * 12 if lut else 0)) or value.dtype != torch.int8:
            raise ValueError("packed operand differs from the declared interface")
        data = value.view(torch.uint8).flatten()
        matrix = data[:size].reshape((pairs, depth) if axis == 1 else (depth, pairs))
        codes = torch.stack((matrix & 15, matrix >> 4), dim=2-axis).flatten(1-axis, 2-axis)
        if lut:
            words = data[end:].long().reshape(pairs, 12)
            offsets = torch.arange(16) * 6
            padded = torch.nn.functional.pad(words, (0, 1))
            bits = padded[:, offsets // 8] | (padded[:, offsets // 8 + 1] << 8)
            books = (bits >> (offsets % 8)) & 63
            pair = (torch.arange(extent) // 2).unsqueeze(axis)
            codes = books[pair, codes.long()]
        scales = data[size:end].reshape(groups, extent).movedim(0, axis)
        return decode(codes.to(torch.int8), "f6E3M2FN" if lut else "f4E2M1FN"), scales

    def evaluate(lhs, rhs, seed=None):
        if seed is not None:
            raise ValueError("the selected tile does not take a seed")
        a, sa = unpack(lhs, shape[0], 1)
        b, sb = unpack(rhs, shape[1], 0)
        return _mx_block(a, b, sa, sb, lanes)
    return evaluate
