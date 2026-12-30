"""Logical work of placed integer contractions, independent of the command schedule."""

import math
from collections import Counter


def static_contractions(sites):
    """Count one visit to each canonical integer placement site, including zero taps.

    Matrix products use their input dimensions. A whole convolution has
    one reduction over C, KH and KW per output element. Never infer its
    spatial extent from the padded image or from a selected device plan.
    """
    work = Counter()
    for site in sites:
        if site.get("kind") != "integer":
            continue
        dims = site.get("shape")
        if not isinstance(dims, (tuple, list)) or not all(type(d) is int and d > 0 for d in dims):
            return {}
        if len(dims) == 8:
            output = site.get("output_shape")
            if (not isinstance(output, list) or len(output) != 4
                    or not all(type(d) is int and d > 0 for d in output)
                    or output[:2] != [dims[0], dims[4]] or dims[1] != dims[5]):
                return {}
            work[site["placed"]] += math.prod(output) * math.prod(dims[5:])
            continue
        if len(dims) not in (4, 6):
            return {}
        split = len(dims) // 2
        lhs, rhs = dims[:split], dims[split:]
        if lhs[:-2] != rhs[:-2] or lhs[-1] != rhs[-2]:
            return {}
        work[site["placed"]] += math.prod(lhs) * rhs[-1]
    return dict(work)
