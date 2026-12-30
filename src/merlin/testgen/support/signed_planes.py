"""Sample a signed contraction through a floating tile with exact host recombination."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from merlin.common.digest import canonical_sha256
from merlin.contracts import Design
from merlin.contracts.dialects.virtual import (
    evaluate_virtual_tile,
    virtual_tile_signatures,
)
from merlin.contracts.numerics.blocks import PackedLayout
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.contracts.numerics.identity import product_contract
from merlin.contracts.views import Record

from .mixed import _pack_pairs
from .windows import WindowProduct

Signed = NDArray[np.int8]


def _digits(x: Signed) -> Iterator[tuple[int, Signed]]:
    """Signed magnitude keeps the alphabet {-1,0,+1}, including the high bit of -128."""
    magnitude = np.abs(x.astype(np.int16))
    for bit in range(8):
        scale = 1 << bit
        if np.any(magnitude & scale):
            yield scale, np.where(magnitude & scale, np.sign(x), 0).astype(np.int8)


class SignedPlanes:
    """Check every physical tile, including padded lanes, against integer arithmetic."""

    def __init__(self, design: Design, mapping: str):
        self.design, self.mapping = design, mapping
        sig = virtual_tile_signatures(design).get(mapping)
        if sig is None or sig.result != "bf16" or max(sig.mnk) > 128:
            raise ValueError("expected a bounded executable BF16 product")
        self.sig = sig
        contract = product_contract(design, mapping, sig)
        self.fmt = BinaryFloat.from_record(contract["formats"]["operand"])
        self.policy = contract["policy"]
        self.identity = canonical_sha256(contract)
        self.receipts: list[tuple[str, ...]] = []
        self.planes: Counter[tuple[int, int]] = Counter()

    def _pack(self, values: Signed, *, left: bool) -> bytes:
        rows, k = values.shape
        sig, fmt = self.sig, self.fmt
        if fmt.bits > 8 or not 0 < fmt.bias < (1 << fmt.exponent_bits) - 1:
            raise ValueError("no byte encoding of signed units")
        one = fmt.bias << fmt.fraction_bits
        alphabet = (0, one, one | (1 << (fmt.bits - 1)))
        tables = b""
        if book := sig.codebook:
            if book.entries < 3 or max(alphabet) >= 1 << book.entry_bits or rows % book.group_size:
                raise ValueError("codebook cannot hold the signed digits")
            table = sum(code << (index * book.entry_bits) for index, code in enumerate(alphabet))
            tables = table.to_bytes(book.table_bytes, "little") * (rows // book.group_size)
            alphabet = (0, 1, 2)
        codes = np.array(alphabet, dtype=np.uint8)[np.where(values < 0, 2, values)]
        if not sig.lane_precision:
            return (codes if left or sig.transposed else codes.T).tobytes()
        bias = self.design.numerics["policy"]["operand_scale"]["bias"]
        scales = np.full((rows, k // (2 * len(sig.lane_precision))), bias, dtype=np.uint8)
        if not sig.packed_format:
            data = np.concatenate((codes, scales), axis=1)
            return (data if left else data.T).tobytes()
        layout = PackedLayout(activation=self.policy["activation_pairs"], weight=self.policy["weight_pairs"])
        return _pack_pairs(layout, codes, scales, tables, left=left)

    def dot(self, x: Signed, y: Signed) -> NDArray[np.int32]:
        if x.dtype != np.int8 or y.dtype != np.int8 or x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[0]:
            raise ValueError("expected signed byte matrices with a common depth")
        if x.shape[1] * 128**2 + 128 > np.iinfo(np.int32).max:
            raise ValueError("integer recombination may overflow")
        m, n, k = self.sig.mnk
        result = np.zeros((x.shape[0], y.shape[1]), dtype=np.int32)
        for i in range(0, len(x), m):
            for j in range(0, y.shape[1], n):
                block = result[i:i+m, j:j+n]
                for h in range(0, len(y), k):
                    a = np.zeros((m, k), dtype=np.int8)
                    b = np.zeros((n, k), dtype=np.int8)
                    a[:len(block), :len(y)-h] = x[i:i+m, h:h+k]
                    b[:block.shape[1], :len(y)-h] = y[h:h+k, j:j+n].T
                    for u, lhs in _digits(a):
                        for v, rhs in _digits(b):
                            args: tuple[bytes, ...] = (self._pack(lhs, left=True), self._pack(rhs, left=False))
                            if self.sig.seeded:
                                args += (bytes(m * n * 2),)
                            data = evaluate_virtual_tile(self.design, self.mapping, *args)
                            raw = np.frombuffer(data, dtype="<u2").astype("<u4")
                            values = (raw << 16).view("<f4").reshape(m, n)
                            if not np.array_equal(values, lhs.astype(np.int32) @ rhs.T):
                                raise ValueError("signed digit product differs from the virtual tile")
                            block += values[:len(block), :block.shape[1]].astype(np.int32) * (u * v)
                            self.planes[u, v] += 1
                            self.receipts.append((str(u), str(v), *(sha256(buf).hexdigest() for buf in (*args, data))))
        if not np.array_equal(result, x.astype(np.int32) @ y):
            raise ValueError("signed plane recombination mismatch")
        return result

    def window(self, geometry: WindowProduct, *args: Signed) -> tuple[list[NDArray[np.int32]], Record]:
        self.receipts.clear()
        self.planes.clear()
        if any(a.dtype != np.int8 for a in args):
            raise ValueError("expected signed byte window inputs")
        outputs = geometry.evaluate(self.design, self.mapping, *args, dot=self.dot)
        if not self.receipts:
            raise ValueError("no nonzero digit products exercised")
        return outputs, {
            "scope": "sampled_signed_digits", "host": ["gather", "digit_split", "recombine", "bias"],
            "tiles": len(self.receipts), "semantics_sha256": self.identity, "device_executed": False,
            "tiles_sha256": canonical_sha256(self.receipts),
            "plane_pairs": [{"lhs_weight": u, "rhs_weight": v, "count": n}
                            for (u, v), n in sorted(self.planes.items())],
        }


def sample_window(design: Design, mapping: str, window: WindowProduct,
                  bias: bool) -> tuple[list[Signed], list[NDArray[np.int32]], Record]:
    """Compare window indexing with an independent, rank-specific PyTorch convolution."""
    import torch

    rng = np.random.default_rng(42)
    shapes = [window.image, window.weights]
    if bias:
        shapes.append((window.weights[0],))
    # Exercise both the low bit and the sign-magnitude edge in each operand.
    # Every physical tile still consumes only zero and signed units.
    samples = np.array([-128, -1, 0, 1], dtype=np.int8)
    arrays = [rng.choice(samples, size=shape) for shape in shapes]
    outputs, receipt = SignedPlanes(design, mapping).window(window, *arrays)
    reference = (torch.conv1d, torch.conv2d, torch.conv3d)[len(window.stride) - 1]
    tensors = [torch.from_numpy(a).double() for a in arrays]
    actual = reference(tensors[0], tensors[1], tensors[2] if bias else None,
                       stride=window.stride, dilation=window.dilation, padding=window.padding, groups=window.groups)
    if not np.array_equal(outputs[0], actual.numpy()):
        raise ValueError("virtual output differs from the independent spatial convolution")
    receipt["reference"] = "torch_float64_convolution"
    receipt["output_sha256"] = sha256(outputs[0].tobytes()).hexdigest()
    return arrays, outputs, receipt
