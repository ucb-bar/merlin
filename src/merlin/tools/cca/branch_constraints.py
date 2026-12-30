"""Bounded symbolic comparison of scalar values across exact register copies."""

from .riscv import sext

# Each relation is (signed order, unsigned order). Different orderings are
# possible when the two values have different sign bits.
_RELATIONS = frozenset(((0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1)))
_PREDICATES = {
    "beq": lambda signed, unsigned: signed == 0,
    "bne": lambda signed, unsigned: signed != 0,
    "blt": lambda signed, unsigned: signed < 0,
    "bge": lambda signed, unsigned: signed >= 0,
    "bltu": lambda signed, unsigned: unsigned < 0,
    "bgeu": lambda signed, unsigned: unsigned >= 0,
}
_TAKEN = {name: frozenset(pair for pair in _RELATIONS if predicate(*pair))
          for name, predicate in _PREDICATES.items()}


def _constant_relations(constant, bits):
    """Order pairs for a concrete left operand and an unconstrained right operand."""
    sign_bit = 1 << (bits - 1)
    mask = (sign_bit << 1) - 1
    signed_left = sext(constant, bits)
    # Each order is constant between the sign boundary and the comparison
    # point. Include both edges of the bit range and both sides of each cut.
    points = (0, sign_bit - 1, sign_bit, mask, constant - 1, constant, constant + 1)
    pairs = set()
    for right in points:
        if 0 <= right <= mask:
            signed_right = sext(right, bits)
            pairs.add(((signed_left > signed_right) - (signed_left < signed_right),
                       (constant > right) - (constant < right)))
    return pairs


class BranchConstraints:
    """Refine predicates of a value pair across comparisons and exact copies.

    Other writes and unrelated pairs start independently. This may
    leave infeasible paths, but never rules them out based on shared write
    provenance, arithmetic guesses, or results of unobserved device commands.
    """

    def __init__(self):
        self._relations = {}

    def split(self, state, branch):
        def value(reg):
            concrete = state.regs[reg]
            return (0, concrete) if concrete is not None else (1, state.reg_identities[reg])

        left, right = value(branch.rs1), value(branch.rs2)
        key = tuple(sorted((left, right)))
        possible = self._relations.get(key)
        if possible is None:
            if left == right:
                possible = {(0, 0)}
            elif key[0][0] == 0:
                possible = _constant_relations(key[0][1], state.machine.xlen)
            else:
                possible = _RELATIONS
        taken = _TAKEN[branch.name]
        if key[0] != left:
            taken = {(-signed, -unsigned) for signed, unsigned in taken}
        return key, possible - taken, possible & taken

    def assume(self, key, relations):
        self._relations[key] = relations
