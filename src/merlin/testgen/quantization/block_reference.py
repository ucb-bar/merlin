"""Independent OCP-grid quantization and packing with MXQuant.

Adapted from upstream merlin_operands.py (Apache-2.0). See NOTICE for source and revision.
"""

def quantize(value, fmt, *, axis, block_size, rounding_mode, scale_floor):
    from mxq import block, scale_factor
    from mxq.element_quant import float_em
    from mxq.element_quant.formats import get

    fields = get(fmt)
    return block.compose(
        value, axis=axis, block_size=block_size,
        scale=lambda peak: scale_factor.mxquant(peak, scale_floor),
        elem=lambda x: float_em.quantize(x, fields.e, fields.m, rounding_mode=rounding_mode, grid="ocp"),
    )


def dequantize(*args, **options):
    from mxq.block import dequantize
    return dequantize(*args, **options)


def e8m0_codes(factors, *, bias, nonfinite):
    import torch

    fractions, exponents = torch.frexp(factors)
    scale = exponents - 1 + bias
    if not torch.all((fractions == 0.5) & (scale >= 0) & (scale < nonfinite)):
        raise ValueError("MXQuant must produce representable finite E8M0 scales")
    return scale.to(torch.uint8)


def _quantize(value, fmt, axis, scale):
    codes, factors = quantize(
        value, fmt, axis=axis, block_size=scale["elements"], rounding_mode="rne",
        scale_floor=scale["minimum_absmax"],
    )
    return codes, e8m0_codes(factors, bias=scale["bias"], nonfinite=scale["nonfinite_code"])


def _check_shape(signature, inputs):
    if tuple(tuple(value.shape) for value in inputs) != tuple(signature.shapes[:2]):
        raise ValueError("packed operands differ from the declared interface signature")


def encode_fp8(signature, scale, lhs, rhs):
    """Return the two input tensors for an unshifted, single-block MXFP8 tile."""
    import torch

    m, n, k = signature.mnk
    if lhs.shape != (m, k) or rhs.shape != (k, n):
        raise ValueError("logical operands differ from the declared MXFP8 tile dimensions")
    if scale["elements"] != k or scale["exponent_shift"] != 0:
        raise ValueError("MXFP8 tile encoding requires one unshifted E8M0 scale block")

    def encode(value, axis):
        codes, factors = _quantize(value, "MXFP8_E4M3", axis, scale)
        bits = codes.to(torch.float8_e4m3fn).view(torch.int8)
        return torch.cat((bits, factors.view(torch.int8)), dim=axis)

    inputs = encode(lhs, 1), encode(rhs, 0)
    _check_shape(signature, inputs)
    return inputs


def _fp4_indices(values):
    import torch

    levels = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], dtype=values.dtype)
    magnitude = values.abs().contiguous()
    offsets = torch.searchsorted(levels, magnitude)
    if (offsets == len(levels)).any() or not torch.equal(levels[offsets], magnitude):
        raise ValueError("MXFP4 quantizer emitted a value outside the E2M1 grid")
    return (offsets + 8 * torch.signbit(values)).to(torch.uint8)


def _fp6_indices(values, depth, book):
    import torch
    from mxq import lut

    if (book is None or book.group_size != 2 or book.entries != 16 or book.entry_bits != 6
            or book.activation_fit != "group" or book.weight_fit != "group"):
        raise ValueError("the paired FP6 reference needs one 16-entry table per pair")
    fmt = "MXFP6_E3M2"
    table = lut.tables(values[:depth], fmt, group=1, max_iters=book.max_iterations)
    padded = depth < values.shape[0]
    if padded:
        missing_zero = ~table.eq(0).any(dim=1)
        rows = table[missing_zero]
        if rows.numel():
            closest = rows.abs().argmin(dim=1, keepdim=True)
            table[missing_zero] = rows.scatter(1, closest, 0.).sort(dim=1).values
    indices = lut.pick(values, table, group=1).to(torch.uint8)
    if padded and torch.count_nonzero(table[torch.arange(values.shape[1]) // 2, indices[depth:].long()]):
        raise ValueError("FP6 LUT padding must decode to exact zero")
    books = lut.encode(table, fmt).tolist()
    packed = b"".join(sum((code & 63) << (i * 6) for i, code in enumerate(book)).to_bytes(12, "little")
                      for book in books)
    return indices, packed


def encode_packed(signature, scale, lhs, rhs):
    """Pack MXFP4 or MXFP6 LUT and return the input tensors and scale shapes.

    The declared physical K determines how much zero padding to add to the
    logical reduction. Bytes occur in nibble, E8M0 scale, then optional LUT order.
    """
    import torch
    from torch.nn.functional import pad

    m, n, k = signature.mnk
    depth = lhs.shape[1] if lhs.ndim == 2 else 0
    if lhs.shape != (m, depth) or rhs.shape != (depth, n) or not 0 < depth <= k:
        raise ValueError("logical operands do not fit the declared packed tile")
    if scale["exponent_shift"] != 0 or k % scale["elements"]:
        raise ValueError("packed tile K must hold whole unshifted E8M0 scale blocks")
    fmt = {"fp4": "MXFP4", "fp6_lut": "MXFP6_E3M2"}[signature.packed_format]
    a, sa = _quantize(pad(lhs, (0, k - depth)), fmt, 1, scale)
    b, sb = _quantize(pad(rhs, (0, 0, 0, k - depth)), fmt, 0, scale)
    sa, sb = sa.T.contiguous(), sb.contiguous()
    if fmt == "MXFP4":
        a, b = _fp4_indices(a), _fp4_indices(b)
        tables = b"", b""
    else:
        a, at = _fp6_indices(a.T, depth, signature.codebook)
        a = a.T
        b, bt = _fp6_indices(b, depth, signature.codebook)
        tables = at, bt
    a_bytes = (a[::2] | (a[1::2] << 4)).numpy().tobytes()
    b_bytes = (b[:, ::2] | (b[:, 1::2] << 4)).numpy().tobytes()
    inputs = tuple(
        torch.frombuffer(bytearray(payload + scales.numpy().tobytes() + lut), dtype=torch.int8).unsqueeze(0)
        for payload, scales, lut in zip((a_bytes, b_bytes), (sa, sb), tables, strict=True)
    )
    _check_shape(signature, inputs)
    return inputs, (tuple(sa.shape), tuple(sb.shape))
