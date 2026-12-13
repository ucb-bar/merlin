"""Operand relationships for composing complete matrix products independently of arithmetic."""

PRODUCT_FORMS = ("independent", "shared_lhs", "shared_rhs")


def product_pairs(form, count):
    """Argument indices for a sequence of complete, independently observable products."""
    if form == "shared_lhs":
        return [(0, i + 1) for i in range(count)]
    if form == "shared_rhs":
        return [(0 if i == 0 else i + 1, 1) for i in range(count)]
    if form == "independent":
        return [(2 * i, 2 * i + 1) for i in range(count)]
    raise ValueError(f"unknown operand relationship {form}")


def products(dot, form, operands):
    if len(operands) < 2 or (form == "independent" and len(operands) % 2):
        raise ValueError(f"invalid operand count for {form}: {len(operands)}")
    count = len(operands) // 2 if form == "independent" else len(operands) - 1
    return tuple(dot(operands[left], operands[right]) for left, right in product_pairs(form, count))


def product_inputs(form, count, first, draw):
    """Draw each distinct argument once, in the same order as the captured function signature."""
    args = list(first)
    for i, pair in enumerate(product_pairs(form, count)[1:], start=1):
        for side, arg in enumerate(pair):
            if arg == len(args):
                args.append(draw(i, side))
    return tuple(args)
