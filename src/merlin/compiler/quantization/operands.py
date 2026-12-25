"""Between the FP32 tensors of a program and the operand buffers of a device tile, as PyTorch modules.

Everything here is made of PyTorch operations that model2MLIR lowers, so the conversion of a captured program runs on the
host and only the tiles run on the device. The design says what a tile looks like:

===============  ==========================================  ==================================================
operand format   first operand ``[M, K]``                    second operand ``[K, N]``
===============  ==========================================  ==================================================
FP8 with block   ``[M, K + 1]`` bytes, the last column has   ``[K + 1, N]`` bytes, the last row has the scales
scales           the scale of each row
FP4 with block   one buffer: codes of rows ``2i`` (low four  one buffer: codes of columns ``2i`` and ``2i + 1`` in
scales           bits) and ``2i + 1`` in a byte, row pair    a byte, one ``K`` after another, then the scales
                 after row pair, then the scales
FP6 with a       as FP4, but the four bits are an index into a codebook of 16 numbers. The codebooks follow the
codebook         scales, 12 bytes for each pair of rows or columns
FP8 without      ``[M, K]`` numbers of ``f8E4M3FN``          the same, ``[N, K]`` if the tile takes it transposed
scales
===============  ==========================================  ==================================================

Every tile returns BF16, which converts to FP32 exactly.
"""

import torch

from merlin.contracts.block_scales import OPERANDS, scale_rule
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.contracts.numerics.data_format import DataFormat, E8M0
from merlin.contracts.numerics.recipes import e4m3_operand_bounds

# The numbers of a codebook that nobody has fitted: steps of 1/4, like the elements between 1 and 2, where the largest
# one of a block is.
CODEBOOK = tuple(i / 4 for i in range(-7, 9))


def _nibbles(codes):
    """Two four-bit codes per byte, along the last axis."""
    low = codes.int() & 15
    return (low[..., ::2] + 16 * low[..., 1::2]).to(torch.int8)


class BlockScaledOperands(torch.nn.Module):
    """The two operand buffers of a tile whose elements share one scale per block of ``K``.

    The rule for the scales is the one that the application view of the design picks for the format. ``codebooks`` has the 16
    numbers of the first and the second operand, for a format that stores indices.
    """

    def __init__(self, design, mapping, codebooks=(CODEBOOK, CODEBOOK)):
        super().__init__()
        self.signature = virtual_tile_signatures(design)[mapping]
        name = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]["operand"]
        element = DataFormat.from_record(name, design.numerics["formats"][name]).element
        self.element, self.packed = element.mlir, bool(self.signature.packed_format)
        policy = design.numerics["policy"]
        self.block = policy["scale_block"]
        # The device adds the exponents of two scales. A block of zeros gets a scale far from the end of their range.
        least = policy["operand_scale"]["minimum_absmax"]
        self.rules = [{**rule, "smallest_peak": max(rule["smallest_peak"], least)}
                      for rule in (scale_rule(design, name, operand) for operand in OPERANDS)]
        self.indexed = self.signature.packed_format == "fp6_lut"
        if self.indexed:
            for operand, numbers, extent in zip(OPERANDS, codebooks, self.signature.mnk):
                codes = [element.encode(number) for number in numbers]
                if len(codes) != 16 or [element.decode(code) for code in codes] != list(numbers):
                    raise ValueError(f"a codebook has 16 numbers of {self.element}")
                nearest = [min(range(16), key=lambda i: abs(numbers[i] - element.decode(code)))
                           for code in range(1 << element.bits)]
                book = sum(code << 6 * i for i, code in enumerate(codes)).to_bytes(12, "little")
                self.register_buffer(f"{operand}_index", torch.tensor(nearest, dtype=torch.int8))
                self.register_buffer(f"{operand}_book", torch.tensor(list(book) * (extent // 2), dtype=torch.uint8)
                                     .view(torch.int8))

    def _encode(self, value, which, axis):
        from m2m.ir.block_scaled import block_encode

        codes, scales = block_encode(value, self.element, axis, self.block, **self.rules[which])
        if self.indexed:
            codes = getattr(self, f"{OPERANDS[which]}_index")[codes.long() & 63]
        return codes, scales

    def first(self, value):
        codes, scales = self._encode(value, 0, 1)
        if not self.packed:
            return torch.cat((codes, scales), 1)
        return self._buffer(_nibbles(codes.T).T, scales.T, 0)

    def second(self, value):
        codes, scales = self._encode(value, 1, 0)
        if not self.packed:
            return torch.cat((codes, scales), 0)
        return self._buffer(_nibbles(codes), scales, 1)

    def _buffer(self, codes, scales, which):
        parts = [codes.contiguous().flatten(), scales.contiguous().flatten()]
        if self.indexed:
            parts.append(getattr(self, f"{OPERANDS[which]}_book"))
        return torch.cat(parts).unsqueeze(0)


class ScaledOperands(torch.nn.Module):
    """The operands of a tile whose format has no scales, FP8 of E4M3.

    The host gives each row of the first operand and each column of the second one a power of two that makes the largest
    element fit, and multiplies the results by them. A device that adds up its products as for a block-scaled format has no
    room for the largest numbers of FP8, so the power follows the scale rule of that format. A device that admits only some
    exponents takes no small numbers without a leading one, so they become zero.
    """

    def __init__(self, design, mapping):
        super().__init__()
        self.signature = signature = virtual_tile_signatures(design)[mapping]
        if signature.element != "f8E4M3FN" or signature.result != "bf16":
            raise ValueError(f"{design.name}.{mapping} does not multiply FP8 into BF16")
        self.first_normal = self.zero = 0
        if signature.unit_scales:
            name = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]["operand"]
            self.rules = [scale_rule(design, name, operand) for operand in OPERANDS]
        else:
            low, high = signature.operand_exponents or (1, 15)
            self.rules = [{"mode": "rceil", "max_pos": e4m3_operand_bounds(low, high)["max_magnitude"]}] * 2
            self.first_normal = low << 3
            self.zero = 128 if signature.operand_exponents else 0       # the sign bit, if there is a negative zero

    def forward(self, value, axis):
        """The numbers of the format and the FP32 factor of each row (axis 1, the first operand) or column (axis 0, the
        second). The block is the whole axis."""
        from m2m.ir.block_scaled import SCALE, block_encode
        from m2m.ir.float_storage import decode

        codes, scales = block_encode(value, self.signature.element, axis, value.shape[axis],
                                     **{**self.rules[1 - axis], "smallest_peak": 2.0**-60})
        if self.first_normal:
            codes = torch.where((codes.int() & 127) < self.first_normal, codes.int() & self.zero, codes.int()).to(torch.int8)
        return codes, decode(scales, SCALE)


class TiledProduct(torch.nn.Module):
    """``A[M, K] @ B[K, N]`` of FP32 matrices with tiles of a design: converted on the host, multiplied on the device.

    The operands are filled up with zeros to whole tiles. The host adds the BF16 results of the tiles along ``K`` in FP32,
    unless a tile can start from the result of the tile before.
    """

    def __init__(self, design, mapping, **options):
        from merlin.compiler.interface.tiles import reference_recipe

        super().__init__()
        self.signature = virtual_tile_signatures(design)[mapping]
        self.recipe = reference_recipe(design, mapping)
        self.identity = (design.name, mapping, design.sha256, self.recipe["contract_sha256"])
        self.operands = (BlockScaledOperands if self.signature.block_scaled else ScaledOperands)(design, mapping, **options)

    def forward(self, lhs, rhs):
        (m, k), n, (tm, tn, tk) = lhs.shape, rhs.shape[1], self.signature.mnk
        pad = torch.nn.functional.pad
        lhs, rhs = lhs.float(), rhs.float()
        if self.signature.block_scaled:
            lhs, rhs = pad(lhs, (0, -k % tk, 0, -m % tm)), pad(rhs, (0, -n % tn, 0, -k % tk))
            first = [[self.operands.first(part) for part in row.split(tk, 1)] for row in lhs.split(tm, 0)]
            second = [[self.operands.second(part) for part in column.split(tk, 0)] for column in rhs.split(tn, 1)]
            return self._products(first, second)[:m, :n]
        (a, row), (b, column) = self.operands(lhs, 1), self.operands(rhs, 0)
        a, b = pad(a, (0, -k % tk, 0, -m % tm)), pad(b, (0, -n % tn, 0, -k % tk))
        first = [[self._typed(part) for part in row.split(tk, 1)] for row in a.split(tm, 0)]
        second = [[self._typed(part.T if self.signature.transposed else part) for part in column.split(tk, 0)]
                  for column in b.split(tn, 1)]
        # The factors first: a result times one of them can leave the range of FP32 when the number itself does not.
        return self._products(first, second)[:m, :n] * (row * column)

    @staticmethod
    def _typed(codes):
        return codes.contiguous().view(torch.float8_e4m3fn)

    def _products(self, first, second):
        from m2m.contract_tile import tile

        def product(rows, columns):
            total = None
            for a, b in zip(rows, columns, strict=True):
                if self.signature.seeded:
                    total = tile(a, b, *self.identity, total)
                else:
                    part = tile(a, b, *self.identity).float()
                    total = part if total is None else total + part
            return total.float()

        return torch.cat([torch.cat([product(rows, columns) for columns in second], 1) for rows in first], 0)


def register_reference(design, mapping):
    """Let PyTorch run the tiles of a mapping, with the numbers of the design's own reference."""
    import numpy as np
    from m2m.contract_tile import register_implementation

    from merlin.compiler.interface.tiles import reference_recipe

    shape = virtual_tile_signatures(design)[mapping].shapes[2]

    def words(value):
        return value.contiguous().view(torch.uint8).numpy().tobytes()

    def evaluate(lhs, rhs, seed=None):
        result = evaluate_virtual_tile(design, mapping, *map(words, (lhs, rhs, *([] if seed is None else [seed]))))
        return torch.from_numpy(np.frombuffer(result, np.int16).copy()).view(torch.bfloat16).reshape(shape)

    def fake(lhs, rhs, seed=None):
        return lhs.new_empty(shape, dtype=torch.bfloat16)

    register_implementation(design.name, mapping, design.sha256, reference_recipe(design, mapping)["contract_sha256"],
                            evaluate, fake=fake)
