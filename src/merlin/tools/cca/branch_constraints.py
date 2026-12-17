"""Bounded symbolic comparison of unchanged scalar register values."""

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


class BranchConstraints:
    """Refine predicates of a value pair with a fresh identity after each write.

    Unrelated pairs and newly written values start independently. This may
    leave infeasible paths, but never rules them out based on shared write
    provenance, arithmetic guesses, or results of unobserved device commands.
    """

    def __init__(self):
        self._relations = {}

    def split(self, state, branch):
        def value(reg):
            concrete = state.regs[reg]
            return (0, concrete) if concrete is not None else (1, reg, state.reg_versions[reg])

        left, right = value(branch.rs1), value(branch.rs2)
        key = tuple(sorted((left, right)))
        possible = self._relations.get(key, _RELATIONS if left != right else {(0, 0)})
        taken = _TAKEN[branch.name]
        if key[0] != left:
            taken = {(-signed, -unsigned) for signed, unsigned in taken}
        return key, possible - taken, possible & taken

    def assume(self, key, relations):
        self._relations[key] = relations
