"""Integer reference for an FP8 dot with a shared exponent and optional BF16 seed."""


def _fp8(code):
    if code == 0:
        return 0, 0
    exponent, fraction = (code >> 3) & 15, code & 7
    if exponent == 0 or exponent == 15 and fraction == 7:
        raise ValueError("anchored dot expects finite normal FP8 or positive zero")
    return (-(8 + fraction) if code & 128 else 8 + fraction), exponent - 7


def _bf16(code):
    if code == 0:
        return 0, 0
    exponent = (code >> 7) & 255
    if not 1 <= exponent <= 254:
        raise ValueError("anchored dot seed expects finite normal BF16 or positive zero")
    magnitude = 128 + (code & 127)
    return (-magnitude if code & 32768 else magnitude), exponent - 127


def _align(significand, distance):
    return (-1 if significand < 0 else 1) * (abs(significand) >> distance)


def _dot(left, right, seed, headroom):
    terms = []
    for (a, ae), (b, be) in zip(left, right, strict=True):
        if a and b:
            product = a * b
            carry = abs(product) >= 128
            terms.append((product if carry else product << 1, ae + be + carry))
    initial, exponent = _bf16(seed)
    if initial:
        terms.append((initial, exponent))
    if not terms:
        return 0
    anchor = max(exponent for _, exponent in terms) + headroom
    total = sum(_align(significand << 24, anchor - exponent) for significand, exponent in terms)
    total = (total + 2**31) % 2**32 - 2**31
    if total == 0:
        return 0
    magnitude = abs(total)
    lead = magnitude.bit_length() - 1
    shift = max(0, lead - 7)
    if shift:
        rounded, remainder = divmod(magnitude, 1 << shift)
        midpoint = 1 << (shift - 1)
        rounded += remainder > midpoint or (remainder == midpoint and rounded % 2 == 1)
    else:
        rounded = magnitude << (7 - lead)
    if rounded == 256:
        lead += 1
        rounded = 128
    exponent = lead + anchor - 31 + 127
    sign = (total < 0) << 15
    if exponent <= 0:
        return 0
    if exponent >= 255:
        return sign | 0x7f7f
    return sign | (exponent << 7) | (rounded & 127)


def anchored_tile(activation, weight, *seeds, m, n, k):
    """Evaluate each tile cell using the chosen aligned, wrapping integer recurrence."""
    if (len(activation), len(weight)) != (m * k, n * k):
        raise ValueError("operand byte counts differ from the anchored dot mapping")
    if len(seeds) > 1 or seeds and len(seeds[0]) != 2 * m * n:
        raise ValueError("expected an optional BF16 seed tile")
    a, b = (list(map(_fp8, data)) for data in (activation, weight))
    headroom = (k + 1).bit_length() + 1
    seed = seeds[0] if seeds else bytes(2 * m * n)
    words = []
    for i in range(m):
        row = a[i * k:(i + 1) * k]
        for j in range(n):
            offset = 2 * (i * n + j)
            prior = int.from_bytes(seed[offset:offset + 2], "little")
            words.append(_dot(row, b[j * k:(j + 1) * k], prior, headroom).to_bytes(2, "little"))
    return b"".join(words)
