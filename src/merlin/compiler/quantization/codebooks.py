"""Fit paired operand codebooks from unpadded samples and pack little-endian indices."""

import numpy as np


def _fit(values, grid, entries, *, iterations, tail):
    """Weighted Lloyd iterations, with ties resolved toward the smaller value."""
    levels, counts = np.unique(values.astype(np.float64), return_counts=True)
    centers = levels
    if len(levels) > entries:
        quantiles = (2 * np.arange(entries) + 1) * counts.sum()
        centers = np.unique(levels[np.searchsorted(counts.cumsum() * (2 * entries), quantiles)])
        for _ in range(iterations):
            labels = np.abs(levels[:, None] - centers).argmin(1)
            weights = np.bincount(labels, counts, minlength=len(centers))
            sums = np.bincount(labels, levels * counts, minlength=len(centers))
            updated = np.unique(np.divide(sums, weights, out=centers.copy(), where=weights != 0))
            if centers.shape == updated.shape and np.allclose(updated, centers):
                break
            centers = updated
    used = set(grid[np.abs(centers[:, None] - grid).argmin(1)])
    extra = sorted(set(grid) - used, key=lambda value: (abs(value), value))
    table = np.array(sorted(used.union(extra[:entries - len(used)])))
    if tail and 0 not in table:
        table[np.abs(table).argmin()] = 0
        table.sort()
    return table


class PairedCodebooks:
    """Host encoder for a paired-row, paired-column tile with an index stream and a scale plane."""

    def __init__(self, design, mapping, signature, scale, block):
        import torch
        from m2m.ir.float_storage import decode

        policy = design.reduction_policy(mapping)
        binding = design.software["mappings"][mapping]
        reduction = design.numerics["reductions"][binding["reduction"]]
        operand = design.numerics["formats"][reduction["operand"]]
        self.book = signature.codebook
        if self.book is None or self.book.record() != policy.get("tile_codebook"):
            raise ValueError("codebook binding differs from the selected tile")
        self.bits = operand["bits"]
        self.element = block.element_types(design)[operand["name"]]
        self.signature = signature
        self.scale = scale
        self.block = block.BlockScaledOperand
        if (policy.get("layout") != "codes_then_e8m0_then_codebook" or policy.get("activation_pairs") != "rows"
                or policy.get("weight_pairs") != "columns" or not 1 <= self.bits <= 8
                or self.book.group_size != 2 or 2 * self.book.index_bits != 8 or self.book.entry_bits != self.bits
                or self.book.activation_fit != "group" or self.book.weight_fit != "group"
                or policy.get("codebook_bytes_per_pair", 0) != self.book.table_bytes
                or scale["exponent_shift"] or scale["codec"] != "E8M0"):
            raise ValueError("expected paired nibble indices with unshifted scales and 16-entry codebooks")
        raw = torch.arange(1 << self.bits).to(torch.int8)
        grid = np.unique(decode(raw, self.element).numpy()).astype(np.float64)
        grid[grid == 0] = 0.0
        # An unshifted scale normalizes the block maximum into [1, 2). Retain both endpoints.
        self.grid = grid[np.abs(grid) <= 2]
        if len(self.grid) < self.book.entries or 0 not in self.grid:
            raise ValueError("insufficient distinct normalized codebook entries")

    def _pack(self, value, axis):
        import torch
        from m2m.ir.float_storage import decode, encode

        depth = value.shape[axis]
        k = self.signature.mnk[-1]
        padding = (0, k - depth) if axis else (0, 0, 0, k - depth)
        codes, scales = self.block(self.element, axis=axis, scale=self.scale)(torch.nn.functional.pad(value, padding))
        samples = decode(codes, self.element).movedim(axis, 0).numpy().reshape(k, -1, self.book.group_size)
        tables = np.stack([_fit(group[:depth], self.grid, self.book.entries,
                                iterations=self.book.max_iterations, tail=depth < k)
                           for group in samples.transpose(1, 0, 2)])
        indices = np.abs(samples[..., None] - tables[:, None, :]).argmin(-1).astype(np.uint8)
        nibbles = indices[..., 0] | (indices[..., 1] << self.book.index_bits)
        payload = (nibbles.T if axis else nibbles).tobytes()
        factors = scales.movedim(axis, 0).numpy().tobytes()
        words = encode(torch.from_numpy(tables).float(), self.element).numpy().astype(np.uint8)
        bits = np.unpackbits(words[..., None], axis=-1, bitorder="little")[..., :self.bits]
        data = payload + factors + np.packbits(bits, bitorder="little").tobytes()
        return torch.frombuffer(bytearray(data), dtype=torch.int8).unsqueeze(0)

    def __call__(self, lhs, rhs):
        m, n, k = self.signature.mnk
        depth = lhs.shape[1] if lhs.ndim == 2 else 0
        if (lhs.shape != (m, depth) or rhs.shape != (depth, n) or not 0 < depth <= k
                or m % 2 or n % 2 or k % self.scale["elements"]):
            raise ValueError("logical operands do not fit the paired tile")
        result = self._pack(lhs, 1), self._pack(rhs, 0)
        if tuple(x.shape for x in result) != self.signature.shapes[:2]:
            raise ValueError("codebook payload differs from the declared ABI")
        return result
