"""Prove scalar integer identities by collecting polynomial coefficients modulo the result width."""

from functools import lru_cache


def _tree(expr):
    return tuple(_tree(child) if isinstance(child, (tuple, list)) else child for child in expr)


class _OutsideRing(Exception):
    """This bounded normalizer has no proof for the expression."""


@lru_cache(maxsize=256)
def _coefficients(tree, bits):
    mask = (1 << bits) - 1

    def collect(expr):
        op, *args = expr
        if op == "arg":
            return {(args[0],): 1}
        if op == "const":
            coefficient = args[0] & mask
            return {(): coefficient} if coefficient else {}
        if op == "andi":
            # The low w bits survive AND with any mask whose low w bits are all ones.
            lhs, rhs = args
            for literal, other in ((lhs, rhs), (rhs, lhs)):
                if literal[0] == "const" and literal[1] & mask == mask:
                    return collect(other)
        if op not in ("addi", "subi", "muli"):
            raise _OutsideRing
        left, right = map(collect, args)
        if op == "muli":
            result = {}
            for left_vars, left_coeff in left.items():
                for right_vars, right_coeff in right.items():
                    if len(left_vars) + len(right_vars) > 16:
                        raise _OutsideRing
                    key = tuple(sorted(left_vars + right_vars))
                    result[key] = (result.get(key, 0) + left_coeff * right_coeff) & mask
        else:
            result = dict(left)
            for key, c in right.items():
                result[key] = (result.get(key, 0) + (c if op == "addi" else -c)) & mask
        if len(result) > 64:
            raise _OutsideRing
        return {key: value for key, value in result.items() if value}

    try:
        return tuple(sorted(collect(tree).items()))
    except _OutsideRing:
        return None


def prove_equation(function, expected):
    """Return the common normal form if equality holds for every assignment of the ports."""
    bits = function["result"][0]
    left = _coefficients(_tree(function["expression"]), bits)
    if left is None or left != _coefficients(_tree(expected), bits):
        return None
    return {
        "modulus": 1 << bits,
        "coefficients": [{"variables": list(variables), "coefficient": coefficient}
                         for variables, coefficient in left],
    }
