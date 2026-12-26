"""Size floating point timing probes from checked hardware or captured dataflow."""

from collections import Counter, defaultdict
from math import prod
from pathlib import Path

from merlin.api import load_bundle, prepare
from merlin.common.digest import sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.schedule.derive import from_design, load_facts
from merlin.contracts.dialects.virtual import virtual_tile_signatures


def _origin(value):
    """Ignore reshapes which leave the logical element order unchanged."""
    while getattr(value.owner, "name", None) in ("tensor.collapse_shape", "tensor.expand_shape"):
        value = value.owner.operands[0]
    return value


def _products(program):
    """Track equal activations and the nearest product feeding each batched LHS."""
    block = ir.entry_function(program.module).body.block
    ancestors, products, shared = {}, {}, defaultdict(list)
    for i, op in enumerate(block.ops):
        if not (ir.fp32_matmul(op) or ir.fp32_batched_matmul(op)):
            sources = set().union(*(ancestors.get(v, ()) for step in op.walk() for v in step.operands))
            ancestors.update(dict.fromkeys(op.results, sources))
            continue
        left, right = op.inputs
        *batch, m, k = left.type.get_shape()
        n = right.type.get_shape()[-1]
        row = {"operation": i, "shape_mkn": (m, k, n), "batch": prod(batch), "batched": bool(batch)}
        if batch:
            parents = ancestors.get(left, ())
            if len(parents) == 1:
                parent = products[next(iter(parents))]
                if (parent["batched"] and parent["batch"] == row["batch"]
                        and parent["shape_mkn"][::2] == (m, k)
                        and parent["operation"] not in ancestors.get(right, ())):
                    row["parent"] = parent["operation"]
        else:
            shared[_origin(left), row["shape_mkn"]].append((i, _origin(right)))
        products[i] = row
        ancestors[op.results[0]] = {i}
    for group in shared.values():
        for i, weight in group:
            partners = [j for j, rhs in group if rhs is not weight]
            if partners:
                products[i]["shared_lhs"] = partners
    return products


# Adapted from refactor/incremental-migration@c85824473, testgen/workload/study_panel.py.
def _cover(candidates, obligations):
    """Deterministic cost-weighted greedy cover with an auditable missing set."""
    missing = set(obligations)
    selected = []
    while missing:
        choices = [(key, missing.intersection(row["covers"])) for key, row in candidates.items()]
        choices = [(key, covered) for key, covered in choices if covered]
        if not choices:
            break
        key, covered = min(choices, key=lambda item: (
            -len(item[1]) / candidates[item[0]]["cost"], -len(item[1]), item[0]
        ))
        selected.append(key)
        missing.difference_update(covered)
    counts = Counter(item for key in selected for item in candidates[key]["covers"])
    for key in reversed(selected.copy()):
        labels = candidates[key]["covers"]
        if all(counts[item] > 1 for item in labels):
            selected.remove(key)
            counts.subtract(labels)
    return {"selected": selected, "uncovered": sorted(missing)}


def window_indices(size, step, *, complete=False, reuse=False):
    """Keep the tail when sampling a pair of adjacent output tiles."""
    count = (size + step - 1) // step
    if complete:
        return range(count)
    width = min(count, 2 if reuse else 1)
    start = count - width if size % step else 0
    return range(start, start + width)


def _window_cost(shapes, tile, *, complete, reuse_rows=False, reuse_columns=False):
    """Count the actual tile work and storage, charging shared inputs only once."""
    tm, tk, tn = tile
    cost, footprints = 0, []
    for i, (m, k, n) in enumerate(shapes):
        rows = len(window_indices(m, tm, complete=complete, reuse=reuse_rows))
        cols = len(window_indices(n, tn, complete=complete, reuse=reuse_columns))
        depth = (k + tk - 1) // tk
        cost += rows * cols * depth
        lhs = rows * tm * depth * tk if complete or i == 0 else 0
        footprints.append(lhs + cols * tn * depth * tk + 2 * rows * cols * tm * tn)
    return cost, max(footprints) if complete else sum(footprints)


def window_macs(windows):
    """Count unpadded multiply-accumulates, once per distinct output window."""
    return sum((row["rows"][1] - row["rows"][0]) * (row["columns"][1] - row["columns"][0]) * row["logical_k"]
               for row in windows)


def _candidates(programs, tile, capacity):
    """Collapse repeated occurrences before choosing representatives. Keep both sides of a host cut."""
    candidates = {}
    for phase, program, repeats in programs:
        products = _products(program)
        grouped = defaultdict(list)
        for i, row in products.items():
            grouped[row["shape_mkn"], row["batch"], row["batched"]].append(i)
        for (shape, batch, batched), sites in grouped.items():
            m, k, n = shape
            pm, pk, pn = ((x + t - 1) // t * t for x, t in zip(shape, tile, strict=True))
            # Complete resident inputs and a BF16 output. The timed window may be smaller.
            footprint = pk * (pm + pn) + 2 * pm * pn
            key = f"{phase}:" + (f"{batch}x" if batched else "") + f"{m}x{k}x{n}"
            index = max(sites, key=lambda i: ("parent" in products[i], "shared_lhs" in products[i]))
            row = products[index]
            selection = [index]
            if "parent" in row:
                selection.insert(0, row["parent"])
            elif "shared_lhs" in row:
                selection.append(row["shared_lhs"][0])
            shapes = [products[i]["shape_mkn"] for i in selection]
            tails = [a for a, x, t in zip("mkn", shape, tile, strict=True) if x % t]
            # Sibling products already share their left operand. For a single dense
            # product, expose the same reuse across columns if both outputs fit.
            reuse_rows = not tails and len(selection) == 1 and m > tile[0]
            reuse_columns = not batched and len(selection) == 1 and n > tile[2]
            cost, peak = _window_cost(shapes, tile, complete="parent" in row,
                                      reuse_rows=reuse_rows, reuse_columns=reuse_columns)
            # Leave room for a BF16 scale per output. Extra columns must not
            # force a host readout that the original sample could avoid.
            scale_bytes = 2 * tile[0] * tile[2]
            outputs = (2 if reuse_rows else 1) * (2 if reuse_columns else 1)
            if reuse_columns and peak + outputs * scale_bytes > capacity:
                reuse_columns = False
                cost, peak = _window_cost(shapes, tile, complete=False, reuse_rows=reuse_rows)
            if reuse_rows and not reuse_columns and peak + 2 * scale_bytes > capacity:
                reuse_rows = False
                cost, peak = _window_cost(shapes, tile, complete=False)
            candidates[key] = {
                "phase": phase, "program": program.name, "shape_mkn": shape, "batch": batch, "batched": batched,
                "application_sites": sites, "application_occurrences": len(sites) * repeats,
                "source_operations": selection, "shared_lhs": "shared_lhs" in row,
                "host_boundary": "parent" in row,
                "source_shapes_mkn": shapes, "tails": tails, "reuse_rows": reuse_rows, "reuse_columns": reuse_columns,
                "window_bytes": peak, "window_fits": peak <= capacity,
                "padded_storage_bytes": footprint, "fits": footprint <= capacity,
                "macs": prod(shape) * len(sites) * batch * repeats,
                "cost": cost,
            }
    return candidates


def _select(candidates):
    """Prioritize recurring work. A one-off large reduction need not be on the hot path."""
    requirements = []
    for row in candidates.values():
        row["covers"] = []
    dense = {k: v for k, v in candidates.items() if not v["batched"]}
    recurring = {k: v for k, v in dense.items() if v["application_occurrences"] > 1} or dense

    def require(label, pool, eligible, rank):
        choices = [key for key, row in pool.items() if eligible(row)]
        if not choices:
            return
        requirements.append(label)
        choices = [key for key in choices if pool[key]["window_fits"]]
        if choices:
            best = max(rank(pool[key]) for key in choices)
            for key in choices:
                if rank(pool[key]) == best:
                    pool[key]["covers"].append(label)

    for phase in sorted({v["phase"] for v in dense.values()}):
        require(f"{phase}:dense", dense, lambda r, phase=phase: r["phase"] == phase, lambda r: r["macs"])
    require("shared-lhs", recurring, lambda r: r["shared_lhs"], lambda r: ("k" in r["tails"], r["macs"]))
    require("long-reduction", recurring, lambda r: True, lambda r: (r["shape_mkn"][1], r["macs"]))
    require("column-tail", recurring, lambda r: "n" in r["tails"], lambda r: (r["shape_mkn"][1], r["macs"]))
    require("batched-chain", candidates, lambda r: r["host_boundary"],
            lambda r: ("k" in r["tails"], r["shape_mkn"][1], r["macs"]))
    if not any(row["host_boundary"] for row in candidates.values()):
        require("batched", candidates, lambda r: r["batched"], lambda r: r["macs"])
    if not requirements:
        raise ValueError("no eligible FP32 products in the declared capture")
    cover = _cover(candidates, requirements)
    if cover["uncovered"]:
        raise ValueError(f"no feasible timing panel for {cover['uncovered']}")
    return sorted(requirements), cover


def timing_geometry(design, facts_path, mapping, *, commands=None):
    """Bind the arithmetic and storage of a timing study to one checked machine."""
    facts_path = Path(facts_path)
    facts_path = facts_path / "facts.json" if facts_path.is_dir() else facts_path
    facts = load_facts(facts_path)
    if facts.design != design.name:
        raise ValueError("RTL facts do not match the selected design")
    machine = from_design(design, facts, commands)
    signature = virtual_tile_signatures(design).get(mapping)
    if not signature or (signature.element, signature.result) != ("f8E4M3FN", "bf16") or not signature.seeded:
        raise ValueError("full-depth performance probes require a seeded FP8 to BF16 mapping")
    record = design.software["mappings"][mapping]
    memory = machine.memory(record["operand_storage"])
    if memory.nbytes is None or record["result_storage"] != memory.name:
        raise ValueError("expected a shared operand and result memory of known capacity")
    m, n, k = signature.mnk
    return {
        "schema": "merlin.tile_study.v1", "target": design.name, "design_sha256": design.sha256,
        "mapping": mapping, "tile_mkn": (m, k, n), "storage_bytes": memory.nbytes,
        "facts_sha256": sha256_file(facts_path), "machine_sha256": machine.digest(),
    }


def synthetic_cases(geometry, shapes, *, distinct_grids=True):
    """Check complete FP8 matrices, including padding. Distinct tails can yield identical tile programs."""
    tile = geometry["tile_mkn"]
    grids, cases = set(), {}
    for name, shape in shapes.items():
        if len(shape) != 3 or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError(f"{name} requires positive M, K and N")
        grid = tuple((d + t - 1) // t for d, t in zip(shape, tile, strict=True))
        if distinct_grids and grid in grids:
            raise ValueError(f"{name} repeats a padded tile grid")
        grids.add(grid)
        cost, size = _window_cost([shape], tile, complete=True)
        if size > geometry["storage_bytes"]:
            raise ValueError(f"{name} exceeds the verified storage capacity")
        cases[name] = {"shape_mkn": shape, "grid_mkn": grid, "cost": cost, "padded_storage_bytes": size}
    return cases


def plan(design, facts_path, bundle, mapping, *, commands=None):
    """Select actual application shapes. The mapping is an explicit precision decision."""
    geometry = timing_geometry(design, facts_path, mapping, commands=commands)
    bundle = load_bundle(bundle)
    apps = [app for app in design.application["workloads"] if app.get("capture") == bundle.workload]
    if len(apps) != 1 or bundle.format != "fp32":
        raise ValueError("expected one declared FP32 application")
    app = apps[0]
    phases = app["phases"]
    if [app.get("capture_phases", {}).get(p, p) for p in phases] != [p.name for p in bundle.programs]:
        raise ValueError("bundle programs differ from phases bound by app.py")
    prepared = prepare(bundle)
    candidates = _candidates([(phase, program, app.get("repeats", {}).get(phase, 1))
                              for phase, program in zip(phases, prepared, strict=True)],
                             geometry["tile_mkn"], geometry["storage_bytes"])
    requirements, cover = _select(candidates)
    panel = {
        **geometry,
        "application": app["id"], "workload": bundle.manifest["workload"],
        "source_product_macs": sum(row["macs"] for row in candidates.values()),
        "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
        "performance_obligations": requirements, "performance_cover": cover, "performance_candidates": candidates,
    }
    return panel, bundle, prepared


def _bridge(program, start, stop):
    """Capture the computation and external inputs between two batched products."""
    import numpy as np

    from merlin.compiler.frontend.residuals import dependency_slice
    from merlin.verification import reference

    ops = list(ir.entry_function(program.module).body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    source = ops[start].results[0]
    output = ops[stop].inputs[0]
    members = dependency_slice(output.owner, start + 1, position)
    inputs = {}
    scores = None

    def record(index, results, env):
        nonlocal scores
        if index == start:
            scores = results[0]
        if index == stop and not np.array_equal(replay(scores[0]), env[id(output)][0]):
            raise ValueError("replay differs from the captured input")
        if index in members:
            for step in ops[index].walk():
                for operand in step.operands:
                    if id(operand) in env and position.get(id(operand.owner), -1) < start:
                        inputs[id(operand)] = env[id(operand)]

    def replay(head):
        live = scores.copy()
        live[0] = head
        frame = {**inputs, id(source): live}
        for i in members:
            results = reference.evaluate_op(ops[i], frame)
            frame.update((id(v), x) for v, x in zip(ops[i].results, results, strict=True))
        return frame[id(output)][0]

    return record, replay, inputs.values()


def _occurrences(row, products):
    """Keep the selected topology and geometry when a sampled window is padding."""
    for i in row["application_sites"]:
        if row["host_boundary"]:
            parent = products[i].get("parent")
            if parent is not None and tuple(row["source_shapes_mkn"][0]) == products[parent]["shape_mkn"]:
                yield [parent, i]
        elif row["shared_lhs"]:
            for j in products[i].get("shared_lhs", ()):
                if i < j:
                    yield [i, j]
        else:
            yield [i]


def _source_products(target, args, kwargs):
    """Express a source operation's inputs in the logical matrix order of the importer."""
    import torch
    from torch.fx.operator_schemas import normalize_function

    aten = torch.ops.aten
    if target == aten.linear.default:
        return [(args[0], args[1].T)]
    if target in (aten.mm.default, aten.bmm.default, aten.matmul.default, aten.linalg_matmul.default):
        return [args[:2]]
    if target in (aten.addmm.default, aten.baddbmm.default):
        return [args[1:3]]
    if target in (aten.conv1d.default, aten.conv2d.default, aten.convolution.default):
        params = normalize_function(target, args, kwargs, normalize_to_only_use_kwargs=True).kwargs
        x, weight, groups = params["input"], params["weight"], params["groups"]
        if weight.ndim in (3, 4) and not params.get("transposed"):
            options = {k: params[k] for k in ("dilation", "padding", "stride")}
            if x.ndim < weight.ndim:
                x = x.unsqueeze(0)
            if weight.ndim == 3:
                x, weight = x.unsqueeze(-2), weight.unsqueeze(-2)
                options = {k: (0 if k == "padding" else 1, *v) for k, v in options.items()}
            else:
                options = {k: v * 2 if len(v) == 1 else v for k, v in options.items()}
            # im2col folds the batch into N after the channels and kernel axes.
            columns = torch.nn.functional.unfold(x, weight.shape[-2:], **options)
            a, b = weight.flatten(1), columns.transpose(0, 1).flatten(1)
            if groups > 1:
                a, b = (v.unflatten(0, (groups, -1)) for v in (a, b))
            return [(a, b)]
    if target == aten.scaled_dot_product_attention.default:
        # The exported op hides the two contractions. Use Torch's math decomposition
        # to expose the probability input separately from the MLIR host replay.
        params = normalize_function(target, args, kwargs, normalize_to_only_use_kwargs=True).kwargs
        q, k, v = params["query"], params["key"], params["value"]
        mask = params["attn_mask"]
        if mask is not None and mask.dtype == torch.bool:
            params["attn_mask"] = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, -torch.inf)
        _, probabilities = aten._scaled_dot_product_attention_math.default(**params)
        return [(q, k.transpose(-1, -2)), (probabilities, v)]
    raise ValueError(f"unsupported PyTorch product source {target}")


def _sample(pair, info, site):
    """The timing probe calibrates a whole matrix or the first complete head."""
    import numpy as np

    m, k, n = info["shape_mkn"]
    a, b = (x.detach().numpy() for x in pair)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[:, None]
    if info["batched"]:
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        if prod(batch) != info["batch"]:
            raise ValueError(f"{site}: expected {info['batch']} heads")
        # Head zero uses the first plane of both operands, including broadcast axes.
        a, b = (x[(0,) * (x.ndim - 2)] for x in (a, b))
    else:
        # Torch may fold a batch into the rows of either operand. A folded
        # right batch uses (AB)^T = B^T A^T before restoring the output view.
        if b.ndim > 2 and (a.ndim == 2 or prod(b.shape[:-2]) > 1):
            a, b = b.swapaxes(-1, -2), a.swapaxes(-1, -2)
        a, b = (x.reshape(-1, x.shape[-1]) for x in (a, b))
    if (a.shape, b.shape) != ((m, k), (k, n)) or not all(
        x.dtype == np.float32 and np.isfinite(x).all() for x in (a, b)
    ):
        raise ValueError(f"{site}: expected finite FP32 product {m}x{k}x{n}")
    return a, b


def _source_samples(program, phase, source, data, live):
    """Retain only viable windows from the original PyTorch sites, before lowering."""
    from merlin.compiler.quantization.dataflow import attention_products
    from merlin.testgen.quantization.authored import check_source

    products = _products(program)
    groups = [list(_occurrences(row, products)) for row in phase]
    wanted = {i for choices in groups for group in choices for i in group}
    sites = defaultdict(list)
    for i, op in enumerate(ir.entry_function(program.module).body.block.ops):
        if i in products:
            names = op.attributes.get("prov.original_sites")
            if names and len(names) == 1:
                sites["site", names.data[0].data].append(i)
            elif not names and "prov.fqn" in op.attributes:
                # Older m2m captures recorded the originating module only.
                sites["module", op.attributes["prov.fqn"].data].append(i)

    pending, samples, origins, roles, peaks = {}, {}, {}, {}, {}
    stored = set()
    heads = None
    seen = set()

    def observe(node, args, kwargs):
        nonlocal wanted, heads
        indices = sites.get(("site", node.name))
        if not indices and str(node.target) in ("aten.linear.default", "aten.scaled_dot_product_attention.default"):
            paths = [path for path, _ in node.meta.get("nn_module_stack", {}).values() if path]
            if paths:
                indices = sites.get(("module", max(paths, key=lambda p: p.count("."))))
        if not indices:
            return
        if not seen.isdisjoint(indices):
            raise ValueError(f"{source.name}: ambiguous PyTorch product at {node.name}")
        if wanted.isdisjoint(indices):
            return
        seen.update(indices)
        if heads is None:
            heads = attention_products(node.graph)
        pairs = _source_products(node.target, args, kwargs)
        for part, (index, pair) in enumerate(zip(indices, pairs, strict=True)):
            role = heads.get(node)
            if str(node.target) == "aten.scaled_dot_product_attention.default":
                role = ("qk", "pv")[part]
            elif str(node.target) in ("aten.conv1d.default", "aten.conv2d.default", "aten.convolution.default"):
                role = "conv"
                # A stride can omit the largest input from the im2col matrix.
                peaks[index] = float(args[0].abs().amax())
            # An RHS is not necessarily a parameter. In attention both sides
            # change at inference time. Admit only directly stored tensors.
            position = 2 if str(node.target) in ("aten.addmm.default", "aten.baddbmm.default") else 1
            if (role not in ("qk", "pv") and len(node.args) > position
                    and getattr(node.args[position], "op", None) == "get_attr"):
                stored.add(index)
            for row, choices in zip(phase, groups, strict=True):
                if not any(index in group for group in choices):
                    continue
                a, b = _sample(pair, products[index], node.name)
                origins[index] = node.name
                roles[index] = role
                if live(a, b, role=role, input_peak=peaks.get(index),
                        complete=row["host_boundary"], reuse_rows=row["reuse_rows"], reuse_columns=row["reuse_columns"]):
                    pending[index] = (a.copy(), b.copy())
                else:
                    choices[:] = [group for group in choices if index not in group]
                for group in choices:
                    if all(i in pending for i in group):
                        row["source_operations"] = group
                        row["pytorch_sites"] = [origins[i] for i in group]
                        row["product_roles"] = [roles[i] for i in group]
                        row["stored_weights"] = [i in stored for i in group]
                        if any(i in peaks for i in group):
                            row["input_peaks"] = [peaks.get(i) for i in group]
                        samples.update((i, pending[i]) for i in group)
                        choices.clear()
                        break
                wanted = {i for pool in groups for group in pool for i in group}
                for i in pending.keys() - wanted:
                    del pending[i]

    check_source(source, data, observe=observe if phase else None)
    for row in phase:
        if not all(i in samples for i in row["source_operations"]):
            raise ValueError(f"{source.name}: no live PyTorch input window for {row['shape_mkn']}")
    return samples


def live_products(panel, bundle, prepared, *, live):
    """Use the saved source operands and independently check the corresponding MLIR dataflow."""
    import numpy as np

    from merlin.verification import reference
    from merlin.verification.numerical import FloatPolicy, compare, load_program

    if sha256_file(bundle.path / "bundle.json") != panel["bundle_sha256"]:
        raise ValueError("a timing panel must use its original capture")
    cases = panel["performance_candidates"]
    selected = panel["performance_cover"]["selected"]
    operands, bridges, checks = {}, {}, {}
    for program in prepared:
        name = program.name
        phase = [cases[key] for key in selected if cases[key]["program"] == name]
        data = load_program(bundle.path, name, io_only=True)
        samples = _source_samples(program, phase, bundle.program(name), data, live)
        records = []
        for key in selected:
            case = cases[key]
            if name == case["program"] and case["host_boundary"]:
                record, replay, inputs = _bridge(program, *case["source_operations"])
                bridges[key] = replay, inputs
                records.append(record)

        def observe(op, index, results, env, *, records=records, samples=samples, name=name):
            for record in records:
                record(index, results, env)
            if index in samples:
                for value, expected in zip(op.inputs, samples[index], strict=True):
                    actual = np.asarray(env[id(value)])
                    if actual.ndim == 3:
                        actual = actual[0]
                    if not np.array_equal(actual, expected) and not compare(actual, expected, FloatPolicy())["ok"]:
                        raise ValueError(f"{name}: product {index} input differs from PyTorch")
                operands[name, index] = samples[index]

        outputs = reference.evaluate(program.module, data.arguments, substitute=observe)
        checks[name] = [compare(a, b, FloatPolicy()) for a, b in zip(outputs, data.goldens, strict=True)]
        if not all(row["ok"] for row in checks[name]):
            raise ValueError(f"{name} failed independent replay against its source capture")
    return operands, bridges, checks
