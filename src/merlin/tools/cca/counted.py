"""Inspect a checked counted matrix schedule before code generation.

Ordinals here index SCF command instances, never binary instructions. Layout
and coverage are in the argument's logical coordinates. No physical PC,
register value, latency or completion is invented for a planned command.
"""

from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.compiler.schedule.commands.ir import Loop, concretize, instances
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.contracts import load_design
from merlin.tools.cca.effects import _merge
from merlin.tools.cca.products import Products, compare
from merlin.tools.cca.lifting import load_target
from merlin.compiler.lower.checks import check_schedules
from merlin.compiler.target.systolic.dense.products import resolve


def _project(schedule, design, limit, *, bank_rows=None):
    from .read_traffic import ReadTraffic, shared_rule
    from .schedule import band_sequence
    from .inverse import traversal

    machine = resolve(design)
    rule = shared_rule(design.software["transfers"])
    traffic = ReadTraffic(rule) if rule else None
    trace = Products()
    owners, sums = {}, {}
    positions, points = {}, []
    edges, names = Counter(), Counter()
    views, examples = defaultdict(set), []
    bands, weight_requests = [], []
    transfers = defaultdict(Counter)
    same_band = partial = 0

    def static(body):
        return sum(static(op.body) if isinstance(op, Loop) else 1 for op in body)

    weight = result = None
    first = None

    def connect(region, producers, use, start, size):
        sources = sorted({producers[i] for i in range(start, start + size)})
        edges[region] += len(sources)
        if len(examples) < 16:
            examples.append(
                {"storage": region, "rows": [start, start + size], "producers": sources, "consumer": use}
            )

    for index, (call, env) in enumerate(instances(schedule)):
        if index >= limit:
            raise ValueError("counted schedule exceeds the event bound")
        name = call.instr
        op = concretize(call, env)
        names[name] += 1
        if "host" in op:
            pointer = op["host"]
            tensor = schedule.tensor(pointer.tensor)
            stride = tensor.nbytes // tensor.shape[0]
            width = op["cols"] * (stride // tensor.shape[1])
            transfers[tensor.name]["requests"] += 1
            transfers[tensor.name]["footprint_bytes"] += width * op["rows"]
            for i in range(op["rows"]):
                lo = pointer.offset + i * stride
                views[tensor.name].add((lo, lo + width))
                if traffic and tensor.access == "read":
                    traffic.add(tensor.name, lo, width, prefix=first is None)
        if name in ("lhs_load", "weight_load"):
            trace.load(index)
            lanes = machine.tile[1 if name == "lhs_load" else 2]
            if name == "weight_load" and bank_rows:
                partial += int(op["rows"] != machine.tile[1] or op["cols"] % lanes != 0)
                latest_weight = index
                weight_requests.append((pointer.tensor, pointer.offset, op["rows"], op["cols"], op["step"]))
                bands.append(tuple(sorted({band for offset in range(0, op["cols"], lanes)
                                           for band in range((op["row"] + offset) // bank_rows,
                                                             (op["row"] + offset + op["rows"] - 1) // bank_rows + 1)})))
            for offset in range(0, op["cols"], lanes):
                start = op["row"] + offset
                owners.update(dict.fromkeys(range(start, start + op["rows"]), index))
                row, column = divmod(pointer.offset, stride)
                for r in range(op["rows"]):
                    positions[start + r] = (row + r, column + offset)
        elif name in ("preload", "preload_resident"):
            result = op
            if name == "preload":
                weight = index
                weight_row = op["weight_row"]
                producer = owners[weight_row]
                # Count a possible conflict only if a different load has intervened.
                if bank_rows and producer != latest_weight and weight_row // bank_rows in bands[-1]:
                    same_band += 1
                rhs = positions[weight_row]
                connect("rhs", owners, index, op["weight_row"], op["weight_rows"])
        elif name in ("compute", "compute_resident"):
            if first is None:
                first = {
                    "ordinal": index,
                    "indices": dict(env),
                    "loads": names["lhs_load"] + names["weight_load"],
                    "known_bytes": sum(row["footprint_bytes"] for row in transfers.values()),
                }
            connect("lhs", owners, index, op["input_row"], op["rows"])
            i, reduction = positions[op["input_row"]]
            if reduction != rhs[0]:
                raise ValueError("projected operand reduction indices disagree")
            points.append((i, reduction, rhs[1]))
            edges["array_weights"] += 1
            if len(examples) < 16:
                examples.append({"storage": "array_weights", "producers": [weight], "consumer": index})
            row = result["accumulator_row"]
            trace.product(points[-1], (op["rows"], op["cols"], result["cols"]),
                          owners[op["input_row"]], producer, resident=name == "compute_resident",
                          accumulate=result["accumulate"],
                          storage=[machine.operands, op["input_row"], weight_row, machine.sums, row])
            if result["accumulate"]:
                connect("partial_sum", sums, index, row, op["rows"])
            sums.update(dict.fromkeys(range(row, row + op["rows"]), index))
        elif name in ("store", "store_scaled"):
            connect("readout", sums, index, op["accumulator_row"], op["rows"])
        else:
            raise ValueError(f"unsupported counted operation {name}")
    for tensor, spans in views.items():
        transfers[tensor]["access"] = schedule.tensor(tensor).access
        union = _merge(spans)
        transfers[tensor]["unique_ranges_sha256"] = canonical_sha256(union)
        transfers[tensor]["unique_bytes"] = sum(hi - lo for lo, hi in union)
    return {
        **({"weight_staging": {"rows_per_band": bank_rows, "requests": len(bands),
                                "same_band_preloads": same_band, "partial_transfers": partial,
                                "static_commands": static(schedule.body),
                                "request_order": canonical_sha256(weight_requests),
                                "band_sequence": band_sequence(bands)}} if bands else {}),
        "rows_touched": {"operand_rows": len(owners), "accumulator_rows": len(sums)},
        "ordered_ir_sha256": canonical_sha256(schedule.text()),
        "commands": dict(names),
        "products": trace.summary(),
        "product_order": traversal(points, ["m", "k", "n"]),
        "by_tensor": dict(transfers),
        **({"read_traffic": traffic.describe()} if traffic else {}),
        "first_compute": first,
        "dependencies": {"counts": dict(edges), "examples": examples},
    }


def inspect(
    *, commands, target, facts, entry, max_events=100_000, expert_catalog=None, expert_id=None, emitted=None
):
    from .api import _catalog_expert

    if (expert_catalog is None) != (expert_id is None):
        raise ValueError("supply both expert catalog and ID")
    binding = load_target(Path(target), Path(facts))
    if not binding.spec or not binding.effect_identity:
        raise ValueError("schedule inspection requires a pinned target binding")
    design = load_design(Path(binding.spec["path"]))
    data = Path(commands).read_bytes()
    text = data.decode()
    checks = check_schedules(None, text, design)
    if entry not in checks or design.sha256 != binding.spec["sha256"]:
        raise ValueError("checked schedule must contain the named device on this design")
    schedule = read_schedules(text)[entry]
    contract = {
        "operation": "matmul",
        "readout": checks[entry].get("readout", "full"),
        "tensors": [
            {"name": t.name, "shape": list(t.shape), "access": t.access, "dtype": t.dtype} for t in schedule.args
        ],
    }
    identity = {"spec_sha256": design.sha256, **binding.effect_identity}
    from merlin.compiler.target.systolic.dense.weight_staging import geometry

    layout = geometry(design)
    plan = _project(schedule, design, max_events, bank_rows=layout[1] if layout else None)
    result = {
        "schema": "merlin.cca_counted.v1",
        "scope": "checked_command_ir",
        "routine": entry,
        "commands_sha256": sha256_bytes(data),
        "target": identity,
        "contract": contract,
        "schedule": plan,
    }
    if emitted is not None:
        from . import api, inverse

        lift = api.load(Path(emitted))
        compiler = lift.get("compiler", {})
        if (
            compiler.get("commands_sha256") != result["commands_sha256"]
            or compiler.get("routine") != entry
            or compiler.get("contract") != contract
            or compiler.get("binary_sha256") != lift["program"]["sha256"]
            or identity
            != {
                "spec_sha256": (lift["target"].get("spec") or {}).get("sha256"),
                **lift["target"].get("effect_identity", {}),
            }
        ):
            raise ValueError("emitted lift does not bind this command schedule, target and workload")
        status = lift["status"]
        if (
            status["reason"] != "returned from the entry"
            or status.get("truncated")
            or status.get("assumptions")
            or status["commands"] != len(lift["events"])
            or len(lift["events"]) > max_events
            or status.get("external_calls")
            or status.get("skipped_calls")
        ):
            raise ValueError("incomplete emitted invocation")
        spatial = inverse.products(lift, contract, {"complete": True, "basis": "scalar_interpretation"})
        if not spatial or spatial.get("status") != "complete_tile_coordinates":
            raise ValueError(f"emitted product order unresolved: {spatial}")
        if spatial["order"]["order_sha256"] != plan["product_order"]["order_sha256"]:
            raise ValueError("emitted product order differs from checked command schedule")
        agreement = compare(plan["products"], spatial.get("products"))
        if agreement["status"] != "matched":
            raise ValueError(f"emitted product dependencies or placement differ from schedule: {agreement}")
        result["emitted"] = {
            "agreement": agreement,
            "binary_sha256": compiler["binary_sha256"],
            "same_product_order": True,
            "spatial": spatial,
        }
    if expert_catalog:
        expert, row, digest = _catalog_expert(Path(expert_catalog), expert_id)
        if (
            expert["target"] != identity
            or not expert["path"]["complete"]
            or expert["path"].get("assumptions")
            or expert.get("schedule", {}).get("coverage", {}).get("unknown_operands") != 0
            or expert["schedule"]["coverage"].get("unsupported_commands", 0)
            or expert["path"].get("basis") != "scalar_interpretation"
            or contract != (expert.get("compiler", {}).get("contract") or expert.get("catalog_contract"))
        ):
            raise ValueError("schedule comparison needs the same workload and target on a complete expert path")
        deltas = {}
        for tensor in schedule.args:
            view = expert["effect_profile"]["host_footprints"][tensor.access]
            a, b = plan["by_tensor"][tensor.name], view["by_buffer"].get(tensor.name, {})
            if (
                view["unresolved_requests"]
                or view["unattributed_bytes"]
                or b.get("unique_ranges_sha256") != a["unique_ranges_sha256"]
            ):
                raise ValueError(f"expert coverage differs or is unresolved for {tensor.name}")
            deltas[tensor.name] = {key: a[key] - b[key] for key in ("requests", "footprint_bytes")}
        spatial = expert.get("schedule", {}).get("spatial", {})
        order = spatial.get("order", {})
        result["expert"] = {
            "id": expert_id,
            "agreement": compare(plan["products"], spatial.get("products")),
            "same_product_order": (
                order["order_sha256"] == plan["product_order"]["order_sha256"] if "order_sha256" in order else None
            ),
            "catalog_sha256": digest,
            "analysis_sha256": row["analysis_sha256"],
            "plan_minus_expert": deltas,
            "barriers": len(expert["barriers"]),
            "observed_dependencies": expert.get("schedule", {}).get("local_dependencies"),
        }
        # Equal whole-call volumes can mask a long burst before any compute is issued.
        # Compare requests and bytes, never an IR ordinal with a binary event number.
        first = expert.get("schedule", {}).get("first_compute")
        metrics = ("loads", "known_bytes")
        if (plan["first_compute"] and first
                and all(type(first.get(key)) is int and first[key] >= 0 for key in metrics)
                and expert["schedule"].get("coverage", {}).get("unknown_operands") == 0):
            result["expert"]["before_first_compute"] = {
                "scope": "issue_order",
                "expert": {key: first[key] for key in metrics},
                "plan_minus_expert": {key: plan["first_compute"][key] - first[key] for key in metrics},
            }
    return result
