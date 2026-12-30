"""Compare legal covers in one time domain with host-visible dispatch boundaries."""

from collections import Counter
from heapq import heappop, heappush
from itertools import product, zip_longest
from math import isfinite, prod

from xdsl.dialects import arith
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.traits import is_side_effect_free

from . import HOST, PlacementError


class Unpriced(ValueError):
    """A missing cost cannot be treated as free work."""


def validate(platform):
    """Rates are supplied by the platform, never inferred from a workload name."""
    if (not isinstance(platform, dict) or not {"units", "parallel", "links"} <= platform.keys()
            or platform.keys() - {"units", "parallel", "links", "max_plans"}
            or type(platform["parallel"]) is not bool):
        raise PlacementError("platform requires units, links, parallel and optionally max_plans")
    limit = platform.get("max_plans", 256)
    if type(limit) is not int or not 1 <= limit <= 4096:
        raise PlacementError("platform max_plans must be in [1,4096]")
    units, links = platform["units"], platform["links"]
    if not isinstance(units, dict) or HOST not in units or not isinstance(links, dict) or links.keys() != units.keys() - {HOST}:
        raise PlacementError("expected a host and one host link per accelerator")
    for group, fields in [(units, {"macs_per_ns", "elements_per_ns", "bytes_per_ns", "launch_ns"}),
                          (links, {"resource", "bytes_per_ns", "latency_ns"})]:
        for name, rates in group.items():
            allowed = fields | ({"fp32_macs_per_ns"} if group is units else set())
            if (not isinstance(name, str) or not name or not isinstance(rates, dict)
                    or not fields <= rates.keys() <= allowed):
                raise PlacementError(f"platform {name!r} requires {sorted(fields)}")
            for key, value in rates.items():
                if key == "resource":
                    if not isinstance(value, str) or not value:
                        raise PlacementError("link resource must name a physical contention group")
                elif (type(value) not in (float, int) or not isfinite(value) or value < 0
                      or value == 0 and key.endswith("_per_ns")):
                    raise PlacementError(f"invalid platform rate {name}.{key}")


def _bytes(value):
    t = value.type
    width = getattr(getattr(t, "element_type", None), "bitwidth", None)
    if not isinstance(t, TensorType) or not t.has_static_shape() or not isinstance(width, int) or width <= 0:
        raise Unpriced("unknown tensor payload")
    return (prod(t.get_shape()) * width + 7) // 8


def _boundary(ops, row):
    """Reuse the outliner's operands, including the original image for a direct window."""
    from merlin.compiler.interface.materialize import contraction_boundary
    from merlin.compiler.discovery.convolution_window import match, whole_window

    if "elementwise" in row["signature"].get("parameters", {}):
        from merlin.compiler.discovery.elementwise import dependencies

        root = ops[row["ops"][-1]]
        sources, members, _ = dependencies(root)
        if members != {ops[i] for i in row["ops"]}:
            raise Unpriced("inconsistent elementwise boundary")
        return tuple(sources), tuple(root.results)
    if "work" not in row:
        raise Unpriced("no work model for this site")
    if row["unit"] == HOST:
        op = ops[row["ops"][0]]
        return tuple(op.inputs), tuple(op.results)
    if "full_tile_macs" not in row["work"]:
        raise Unpriced("missing mapping tile")
    products, outputs, members = contraction_boundary(ops, row["region"])
    if "direct_convolution" in row["region"]["parameters"]:
        op = members[0]
        window = whole_window(op) or match(*op.inputs, op.results[0])
        if window is None:
            raise Unpriced("unresolved window inputs")
        products[0][:2] = window.image, window.weights
    return tuple(dict.fromkeys(v for p in products for v in p[:3] if v is not None)), tuple(outputs)


def _host_inputs(op, block):
    """Retain SSA captures in nested scalar regions, including tensor.extract."""
    if op.name in ("tensor.empty", "arith.constant"):
        return ()
    if op.name in ("tensor.collapse_shape", "tensor.expand_shape"):
        return (op.src,)
    if op.name == "tensor.splat":
        return tuple(op.operands)
    if op.name in ("tensor.concat", "tensor.insert_slice", "tensor.extract_slice", "linalg.reduce"):
        if any(not isinstance(v.type, TensorType) for v in op.operands):
            raise Unpriced(f"dynamic operand in {op.name}")
        explicit = tuple(op.operands)
    elif op.name in ("linalg.generic", "linalg.transpose"):
        explicit = tuple(op.inputs)
        if any(v.uses for v in tuple(op.body.block.args)[len(op.inputs):]):
            explicit = tuple(op.operands)
    else:
        raise Unpriced(f"unmodeled host operation {op.name}")
    captured = (v for child in op.walk() if child is not op for v in child.operands
                if v.owner is block or getattr(v.owner, "parent", None) is block)
    return tuple(dict.fromkeys((*explicit, *captured)))


def _scalar_steps(block):
    """Count arithmetic per iteration, expanding only statically bounded loops."""
    constants = {}
    steps = 0
    for op in block.ops:
        if op.name == "arith.constant":
            value = getattr(op.value.value, "data", None) if hasattr(op.value, "value") else None
            if type(value) is int:
                constants[op.results[0]] = value
        elif op.name == "scf.for":
            bounds = [constants.get(v) for v in (op.lb, op.ub, op.step)]
            if None in bounds or bounds[2] <= 0:
                raise Unpriced("unresolved scalar loop trip count")
            lo, hi, stride = bounds
            steps += max(0, (hi - lo + stride - 1) // stride) * _scalar_steps(op.body.block)
        elif op.regions:
            raise Unpriced(f"unmodeled nested operation {op.name}")
        elif op.name.startswith(("arith.", "math.")):
            if op.name == "arith.addi" and all(v in constants for v in op.operands):
                constants[op.results[0]] = sum(constants[v] for v in op.operands)
            steps += 1
        elif op.name not in ("linalg.index", "tensor.extract", "linalg.yield", "scf.yield"):
            raise Unpriced(f"unmodeled scalar operation {op.name}")
    return steps


def _pure(op):
    # xDSL's ExtSIOp lacks the memory-effect trait. A tensor-only map
    # containing a signed extension still has no external writes.
    if is_side_effect_free(op):
        return True
    return (isinstance(op, GenericOp)
            and all(isinstance(v.type, TensorType) for v in op.operands)
            and all(isinstance(inner, arith.ExtSIOp) or is_side_effect_free(inner)
                    for inner in op.body.block.ops))


def _live_graph(ops, selected):
    """Slice back from all returns, removing source packing bypassed by a direct window."""
    if not ops or ops[-1].name != "func.return":
        raise Unpriced("expected a straight-line tensor function")
    covered = {i for row in selected for i in row["ops"]}
    anchors = {}
    for row in selected:
        if row["unit"] == HOST and "work" not in row:
            # An unfused host chain retains all its original SSA operations.
            covered.difference_update(row["ops"])
            continue
        early = row["signature"].get("insert_before_first")
        anchors[(min if early else max)(row["ops"])] = row
    live = set(ops[-1].operands)
    nodes = []
    for i in range(len(ops) - 2, -1, -1):
        op = ops[i]
        if i in anchors:
            row = anchors[i]
            inputs, outputs = _boundary(ops, row)
        elif i in covered:
            continue
        else:
            if not _pure(op):
                raise Unpriced(f"unmodeled effect at {op.name}")
            if live.isdisjoint(op.results):
                continue
            row = None
            outputs = tuple(op.results)
            inputs = _host_inputs(op, ops[0].parent_block())
        live.difference_update(outputs)
        live.update(inputs)
        nodes.append((i, row, inputs, outputs))
    if live.difference(ops[0].parent_block().args):
        raise Unpriced("missing producer at a dispatch boundary")
    return reversed(nodes)


def _schedule(tasks):
    """Schedule released tasks in FIFO order per resource, including both directions of each link."""
    consumers = [[] for _ in tasks]
    remaining = []
    queue = []
    for i, task in enumerate(tasks):
        deps = task["depends_on"]
        remaining.append(len(deps))
        for j in deps:
            consumers[j].append(i)
        if not deps:
            heappush(queue, (0, i))
    last = {}
    while queue:
        release, i = heappop(queue)
        task = tasks[i]
        resource = task["resource"]
        prior = last.get(resource)
        start = release if prior is None else max(release, tasks[prior]["end_ns"])
        end = start + task.pop("duration_ns")
        if not isfinite(end):
            raise Unpriced("non-finite duration")
        task.update(start_ns=start, end_ns=end, prior_on_resource=prior)
        last[resource] = i
        for j in consumers[i]:
            remaining[j] -= 1
            if not remaining[j]:
                ready = max(tasks[k]["end_ns"] for k in tasks[j]["depends_on"])
                heappush(queue, (ready, j))
    critical = []
    if tasks:
        i = max(range(len(tasks)), key=lambda j: tasks[j]["end_ns"])
        while i is not None:
            critical.append(i)
            parents = tasks[i]["depends_on"].copy()
            if (prior := tasks[i]["prior_on_resource"]) is not None:
                parents.append(prior)
            i = max(parents, key=lambda j: tasks[j]["end_ns"], default=None)
    elapsed = tasks[critical[0]]["end_ns"] if critical else 0
    return {"estimated_ns": elapsed, "critical_path": critical[::-1], "events": tasks}


def estimate(ops, selected, platform):
    """Schedule by readiness on each engine and shared link.

    All dispatches transfer to and from host memory. No implicit residency.
    Parallel mode models independent queues, never permission to issue asynchronously.
    """
    events, ready = [], {}
    host = platform["units"][HOST]
    serial = not platform["parallel"]

    def event(kind, resource, duration, predecessors, **facts):
        waits = set(predecessors)
        if serial and events:
            waits.add(len(events) - 1)
        index = len(events)
        events.append(dict(kind=kind, resource=resource, duration_ns=duration,
                           depends_on=sorted(waits), **facts))
        return [index]

    for i, row, inputs, outputs in _live_graph(ops, selected):
        deps = [j for v in inputs for j in ready.get(v, ())]
        if row is None and ops[i].name in ("tensor.empty", "arith.constant", "tensor.collapse_shape", "tensor.expand_shape"):
            for value in outputs:
                ready[value] = deps
            continue
        unit = row["unit"] if row else HOST
        rates = platform["units"].get(unit)
        if rates is None:
            raise Unpriced(f"missing rates for {unit}")
        read = sum(_bytes(v) for v in inputs if isinstance(v.type, TensorType))
        write = sum(map(_bytes, outputs))
        elements = sum(prod(v.type.get_shape()) for v in outputs)
        work = row.get("work", {}) if row else {}
        macs = work.get("full_tile_macs", work.get("useful_macs", 0))
        operations = 0 if work else elements
        if row is None and isinstance(ops[i], GenericOp):
            try:
                ranges = ops[i].get_static_loop_ranges()
            except (ValueError, NotImplementedError) as exc:
                raise Unpriced("unresolved host iteration domain") from exc
            if len(ranges) != len(ops[i].iterator_types) or any(d < 0 for d in ranges):
                raise Unpriced("dynamic host iteration domain")
            operations = prod(ranges) * _scalar_steps(ops[i].body.block)
        if row is None and ops[i].name == "linalg.reduce":
            operations = prod(inputs[0].type.get_shape()) * _scalar_steps(ops[i].regions[0].block)
        if unit != HOST:
            params = row["signature"]["parameters"]
            if "elementwise" in params:
                window = params["elementwise"].get("window", {})
                operations = elements * prod(window.get("kernel", ()))
            else:
                operations = elements * sum(k in params for k in ("relu", "scale", "bias_argument"))
            packed = sum(row["signature"].get("concat_bytes", {}).values())
            if packed:
                deps = event("pack", HOST, 2 * packed / host["bytes_per_ns"], deps, bytes=2 * packed)
            link = platform["links"][unit]
            channel = "link:" + link["resource"]
            deps = event("launch", HOST, rates["launch_ns"], deps, unit=unit)
            deps = event("input", channel, link["latency_ns"] + read / link["bytes_per_ns"], deps, bytes=read)
        rate = rates["macs_per_ns"]
        if row and str(outputs[0].type.element_type) == "f32":
            rate = rates.get("fp32_macs_per_ns")
            if not rate:
                raise Unpriced("missing FP32 MAC rate")
        compute = macs / rate + operations / rates["elements_per_ns"]
        memory = (read + write) / rates["bytes_per_ns"]
        duration = max(compute, memory) + (rates["launch_ns"] if unit == HOST else 0)
        done = event("compute", unit, duration, deps, op=i, compute_ns=compute, memory_ns=memory,
                     sites=row["sites"] if row else [], **work)
        if unit != HOST:
            done = event("output", channel, link["latency_ns"] + write / link["bytes_per_ns"], done, bytes=write)
        for value in outputs:
            ready[value] = done
    return _schedule(events)


def propose(ops, by_id, components, platform):
    """Sweep all components before spending the budget on deeper local choices."""
    menus = [c["options"] for c in components]
    base = tuple(c["baseline"] for c in components)

    incumbent = base

    def candidates():
        yield base
        # Keep improvements only after repricing the entire graph. This allows
        # independent wins to compose even when the full product is enormous.
        changes = [[k for k in menu if k != old] for menu, old in zip(menus, base, strict=True)]
        for sweep in zip_longest(*changes):
            for i, option in enumerate(sweep):
                if option is not None:
                    yield (*incumbent[:i], option, *incumbent[i + 1:])
        yield from product(*menus)

    seen, refused = set(), Counter()
    limit = platform.get("max_plans", 256)
    report = dict(schema="merlin.placement_timeline.v1", parallel=platform["parallel"],
                  complete=all(c["complete_for_candidates"] for c in components))
    best = None
    for options in candidates():
        if options in seen:
            continue
        if len(seen) >= limit:
            report["complete"] = False
            break
        seen.add(options)
        ids = [key for menu, choice in zip(menus, options, strict=True) for key in menu[choice]]
        try:
            schedule = estimate(ops, [by_id[key] for key in ids], platform)
        except Unpriced as exc:
            refused[str(exc)] += 1
            if options == base:
                break
            continue
        if options == base:
            report["baseline"] = schedule
        if best is None or schedule["estimated_ns"] < best:
            incumbent = options
            best = schedule["estimated_ns"]
            report["best"] = schedule
            report["proposal"] = ids
    report.update(evaluated=len(seen), unpriced=dict(refused))
    if refused:
        report["complete"] = False
    return report
