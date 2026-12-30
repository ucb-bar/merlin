"""Reconcile accepted commands with sampled queue occupancy and modeled completions."""

from collections import Counter
from itertools import pairwise

from merlin.common.digest import canonical_sha256


def reconcile(samples, ports, events, credits, *, prefix=()):
    """Single output, one enqueue per queued command, at most one credit per port and tick.

    Infer the queue from its conservation equation. No assumption about an individual
    operation's completion time or FIFO position follows from a credit.
    """
    if not ports or len(set(ports)) != len(ports) or not events:
        raise ValueError("need distinct observed queues and a nonempty command trace")
    returned = {}
    for item in credits:
        key = item["tick"], item["port"]
        if key in returned or item["port"] not in ports:
            raise ValueError("duplicate or unknown completion")
        returned[key] = item["occupancy"]
    issued, simultaneous, blocked, bypassed = 0, 0, 0, 0
    routes, counts, order = {}, Counter(), []
    current = None
    first = True
    for previous, current in pairwise(samples):
        t, _, _, valid, ready, _, *levels = previous
        if (len(levels) != len(ports) or len(current) != len(previous)
                or current[0] != t + 1 or min(*levels, *current[6:]) < 0
                or valid not in (0, 1) or ready not in (0, 1) or (first and any(levels))):
            raise ValueError("invalid or missing queue samples")
        first = False
        simultaneous += sum(x > 0 for x in levels) > 1
        blocked += valid and not ready
        arrivals = []
        for port, before, after in zip(ports, levels, current[6:], strict=True):
            credit = returned.pop((t, port), None)
            if credit is not None and (credit != before or not before):
                raise ValueError("completion from empty or inconsistent queue")
            delta = after - before + int(credit is not None)
            if delta not in (0, 1):
                raise ValueError("impossible queue occupancy change")
            if delta:
                arrivals.append(port)
        if valid and ready and not arrivals and issued == bypassed and issued < min(len(prefix), len(events)):
            # A controller can pass through earlier host settings. Require the
            # original payload and a zero occupancy delta, even under stalls.
            source, event = prefix[issued], events[issued]
            values = {key: field["value"] for key, field in source["operands"].items()}
            if (t != event["tick"] or event["role"] != "config" or source["name"] != event["command"]
                    or source["form"] != event["form"] or values != event["operands"]):
                raise ValueError("unaccounted controller passthrough")
            order.append((t, None, event["command"], event["form"]))
            issued += 1
            bypassed += 1
            continue
        if len(arrivals) != valid * ready:
            raise ValueError("queue arrival disagrees with output handshake")
        if not arrivals:
            continue
        if issued >= len(events) or events[issued]["tick"] != t:
            raise ValueError("accepted output missing from command trace")
        event = events[issued]
        key = (event["command"], event.get("form"))
        port, = arrivals
        if routes.setdefault(key, port) != port:
            raise ValueError("form has no unique observed issue queue")
        counts[port] += 1
        order.append((t, port, *key))
        issued += 1
    if (current is None or any(current[6:]) or any(current[i] for i in (1, 3, 5)) or returned
            or issued != len(events) or len(credits) + bypassed != issued):
        raise ValueError("missing issues, completions or final drain")
    return dict(issues=issued, passthrough=bypassed, completions=len(credits), queues=dict(counts), overlapping_queue_ticks=simultaneous,
                output_blocked_ticks=blocked, interleaving_sha256=canonical_sha256(order),
                routes=[dict(command=k, form=f, port=p) for (k, f), p in routes.items()],
                scope="observed issue and queue balance under modeled service", timing="unmeasured")
