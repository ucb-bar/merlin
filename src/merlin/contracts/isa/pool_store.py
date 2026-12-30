"""Derive host rows from the ISA's square-window pool result and its configuration."""

from .operands import pool_inputs


def _guard(tests, resolve, config=None):
    def term(expr):
        if type(expr) is int:
            return str(expr)
        if expr[0] == "this" and config is not None:
            return resolve(["last", config, expr[1]])
        if expr[0] in ("this", "last"):
            return resolve(expr)
        if expr[0] in ("==", "!=", "<=", "<", ">=", ">"):
            return f"({term(expr[1])} {expr[0]} {term(expr[2])})"
        raise ValueError(f"unsupported pooling predicate {expr}")

    return " and ".join(f"({term(t)})" if truth else f"not ({term(t)})" for t, truth in tests) or "1"


def required(tests, resolve):
    """Preserve predicates common to every readout, including full-width and pooled writes."""
    first, *others = tests
    common = [term for term in first if all(term in case for case in others)]
    return _guard(common, resolve)


def complete(recipe, cases, linked, resolve):
    """Complete a single guarded ordinary-store region. Keep full controller models intact."""
    pooled = [c for c in cases if c["op"] == "pool"]
    if not pooled or len(recipe["regions"]) != 1:
        return recipe
    ordinary, = recipe["regions"]
    if not (plain := ordinary.get("when")) or len(pooled) != 1:
        raise ValueError("ambiguous ordinary and pooling store modes")
    case, = pooled
    reads, padding = pool_inputs(case["reads"])
    source, *_, size, step, height, width, rows, columns, line, bank = reads
    output, = case["writes"]
    if (output["memory"] != "host" or not output["format"] or output["transposed"]
            or source["transposed"] or type(bank) is not int or bank < 1
            or step[0] != "last" or len(step) != 3):
        raise ValueError("expected a configured pool with a known bank and output format")
    config = step[1]
    form, = [f for forms in linked.values() for f in forms if f["name"] == config]
    allowed = [_guard(c["when"], resolve, config) for c in form["cases"] if c["op"] == "config"]
    if not allowed or form.get("bank"):
        raise ValueError("pooling requires a single unbanked configuration")
    settings = " or ".join(f"({test})" for test in allowed)
    when = f"({_guard(case['when'], resolve)}) and ({settings})"
    count, stride, h, w, y, x, pitch = map(resolve, (size, step, height, width, rows, columns, line))
    start, channels = map(resolve, (source["at"], source["columns"]))

    # Same geometric requirements as verification.command_stream.Windows. Ambiguous,
    # empty, wrapped and out-of-bank requests cannot establish a bounded footprint.
    def fits(extent, outputs, before):
        last = f"({outputs} - 1) * {stride}"
        if before is None:
            return f"{last} + {count} <= {extent}"
        pad = resolve(before)
        return f"{pad} >= 0 and {pad} < {count} and {last} - {pad} < {extent}"

    top, left = padding or (None, None)
    host_stride = resolve(output["stride"])
    valid = (f"{channels} > 0 and {count} > 0 and {stride} > 0 and {y} > 0 and {x} > 0 and "
             f"{h} > 0 and {w} > 0 and {fits(h, y, top)} and {fits(w, x, left)} and "
             f"({y} * {x} == 1 or {host_stride} >= {channels} * element_bytes) and "
             f"({y} == 1 or {pitch} >= {x}) and {start} % {bank} + {h} * {w} <= {bank}")
    region = dict(name="pooled pixels", when=when, requires=valid, address=resolve(output["at"]),
                  element_bytes=[dict(format=output["format"])], row_bytes=f"{channels} * element_bytes",
                  rows=x, row_stride=host_stride, repeat=[[y, f"{pitch} * {host_stride}"]])
    supported = f"(({plain}) != 0) != (({when}) != 0)"
    return dict(recipe, regions=[ordinary, region], requires=f"({recipe.get('requires', '1')}) and ({supported})")
