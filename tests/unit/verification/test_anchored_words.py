"""The array form of the anchored tile returns the words of the scalar form and refuses what it refuses."""

import numpy as np
import pytest

from merlin.contracts.numerics.anchored import anchored_tile
from merlin.verification.tile import anchored_words

CODES = np.array([c for c in range(256) if c == 0 or c >> 3 & 15 and c & 127 != 127], np.uint8)
SEEDS = np.array([w for w in range(65536) if w == 0 or 1 <= w >> 7 & 255 <= 254], "<u2")


def words(a, b, seed=None):
    """Words of both forms, which must be equal."""
    shape = {"m": len(a), "n": len(b), "k": a.shape[1]}
    data = [a.astype(np.uint8).tobytes(), b.astype(np.uint8).tobytes()]
    data += [] if seed is None else [seed.astype("<u2").tobytes()]
    actual = anchored_words(*data, **shape)
    assert actual == anchored_tile(*data, **shape)
    return np.frombuffer(actual, "<u2")


@pytest.mark.parametrize("k", [1, 32, 64])
def test_random_tiles_keep_every_word(k):
    rng, seen = np.random.default_rng(k), set()
    for density in (.03, .1, .5, 1):  # sparse rows reach short sums, cancellation, and ties
        for low, high in ((1, 15), (1, 3), (13, 15), (6, 9)):
            field = CODES >> 3 & 15
            codes = np.append(CODES[(field >= low) & (field <= high)], 0)
            a, b = (np.where(rng.random((32, k)) < density, rng.choice(codes, (32, k)), 0) for _ in range(2))
            near = rng.integers(100, 145, (32, 32)) << 7 | rng.integers(0, 128, (32, 32))
            near |= rng.integers(0, 2, (32, 32)) << 15
            for seed in (None, rng.choice(SEEDS, (32, 32)), near):
                seen.update(words(a, b, seed).tolist())
    assert 0 in seen and len(seen) > 5000


def test_every_pair_of_codes_and_every_seed():
    words(CODES[:, None], CODES[:, None])
    seeds = np.resize(SEEDS, (255, 256))
    for code in (0, 0x08, 0x38, 0x7e, 0xfe):
        words(np.full((255, 1), code), np.full((256, 1), 0x7e), seeds)


def test_sums_of_one_to_eight_bits_are_normalized():
    # Two large products cancel, so only the aligned bits of a small one remain.
    # With K=31 the seed is the 32nd term and takes one more bit of headroom.
    a, b = np.zeros((len(CODES), 31), int), np.zeros((64, 31), int)
    a[:, 0], a[:, 1], a[:, 2] = 0x7e, 0xfe, CODES
    b[:, 0], b[:, 1], b[:, 2] = 0x7e, 0x7e, range(8, 72)
    result = words(a, b)
    anchor = 17 + 7  # the two large products carry, and 32 terms have 7 bits of headroom
    lengths = (result[result != 0] >> 7 & 255).astype(int) - 127 - anchor + 31 + 1
    assert set(range(1, 9)) <= set(lengths.tolist())


def test_the_largest_and_smallest_sums_keep_their_words():
    # Every term at its largest magnitude, then a lone seed at each end of the exponent range.
    for k in (1, 3, 31, 32, 255):
        for code, seed in ((0x7e, 0x487f), (0xfe, 0xc87f), (0x7e, 0x7f7f), (0x7e, 0xff7f), (0x08, 0x0080)):
            words(np.full((2, k), code), np.full((2, k), 0x7e), np.full((2, 2), seed))
    ends = np.array([[0x0080, 0x8080], [0x7f7f, 0xff7f]])
    assert (words(np.zeros((2, 32), int), np.zeros((2, 32), int), ends) == ends.ravel()).all()


def refused(data, reason):
    for form in (anchored_tile, anchored_words):
        with pytest.raises(ValueError, match=reason):
            form(*data, m=2, n=2, k=2)


def test_every_code_and_seed_outside_the_domain_is_refused_by_both():
    zeros = bytes(4)
    refused((zeros, zeros, b""), "expected an optional BF16 seed tile|cannot reshape array")
    for code in set(range(256)) - set(CODES.tolist()):  # negative zero, subnormals, and NaN
        refused((zeros, bytes([0, 0, 0, code])), "finite normal FP8 or positive zero")
        refused((bytes([0, 0, 0, code]), zeros), "finite normal FP8 or positive zero")
    for word in set(range(65536)) - set(SEEDS.tolist()):  # negative zero, subnormals, infinities, and NaN
        refused((zeros, zeros, bytes(6) + word.to_bytes(2, "little")), "seed expects finite normal BF16")
