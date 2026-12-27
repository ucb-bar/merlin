"""Scalar arithmetic, numerical equivalence, format inference and accumulator exits."""


def numerical_contract(target, *, formats, functions, reductions, policy, unresolved,
                       readouts=None, elementwise=None, regression=None):
    """Serialize the numerical view shared by scalar and externally evaluated reductions."""
    record = dict(schema="merlin.design.nums", target=target, formats=formats, functions=functions,
                  reductions=reductions, policy=policy, unresolved=list(unresolved))
    for key, value in (("readouts", readouts), ("elementwise", elementwise), ("regression", regression)):
        if value is not None:
            record[key] = value
    return record
