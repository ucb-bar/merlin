"""Check selected Atlas tiles and dispatches with strict Penguin and optional AtlasCore replay."""

import argparse
import json
import math
import os
from collections import Counter
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.common.digest import (
    canonical_sha256,
    is_sha256,
    sha256_bytes,
    sha256_file,
    write_pretty_json,
)
from merlin.compiler.frontend import ir
from merlin.compiler.interface import DISPATCH, MATMUL, verify
from merlin.compiler.interface.tiles import REUSE, TILE
from merlin.compiler.placement.experiment import TrialUnavailable
from merlin.contracts.numerics.recipes import bf16_vector_recipes
from merlin.oot import engines
from merlin.oot.engines import declarations
from merlin.oot.grading import image_panel
from merlin.oot.grading.run import baseline_repo
from merlin.runtime.graph import link_calls
from merlin.verification import reference

if __package__:
    from . import grade
    from . import speed as timing
else:
    import grade
    import speed as timing

ROOT = Path(__file__).resolve().parents[1]
ABI = "atlas.oot.tile-abi.v1"
SEEDED = "mxu1_matmul"


def check_pushes(module, design, events):
    """In this two-tile experiment each product must use its selected dynamic push."""
    verify(module, [design])
    block = ir.entry_function(module).body.block
    tiles = [op for op in block.ops if ir.op_name(op) == TILE]
    if (len(tiles) != 2 or len(block.args) != 3 or len(block.ops) != 3
            or any(op.attributes["mapping"].data != grade.MAPPING or
                   tuple(op.operands) != (block.args[i], block.args[2]) for i, op in enumerate(tiles))
            or tuple(block.last_op.operands) != tuple(op.results[0] for op in tiles)):
        raise ValueError("expected two ordered MXU0 results sharing one weight")
    retain = bool(module.attributes.get(REUSE))
    stages = design.software["mappings"][grade.MAPPING]["stages"]
    roles = {stage["instruction"]: stage["role"] for stage in stages}
    slots, pushes, consumed = {}, [], []
    for event in events:
        role = roles.get(event["name"])
        if role == "load_weights":
            slot = event["fields"]["weight_slot"]
            slots[slot] = event["seq"]
            pushes.append(event["seq"])
        elif role == "first_product":
            slot = event["fields"]["weight_slot"]
            if slot not in slots:
                raise ValueError("MXU0 product has no weight push")
            consumed.append(slots[slot])
        elif role == "next_product":
            raise ValueError("unexpected continuation in two independent MXU0 products")
    count = 1 if retain else 2
    if len(consumed) != 2 or len(pushes) != count or set(consumed) != set(pushes):
        raise ValueError(f"expected two products consuming {count} distinct push(es), got {pushes=} {consumed=}")
    return {"logical_tiles": len(tiles), "weight_pushes": len(pushes), "consumed_pushes": consumed}


def _attention(block, depths, events):
    """Check the live score-to-probability edge, without prescribing a schedule."""
    from xdsl.ir import BlockArgument

    from merlin.compiler.frontend.residuals import dependency_slice

    scores = depths.keys() - set(block.last_op.operands)
    panels = {op.operands[0] for op in block.ops
              if ir.op_name(op) == TILE and not isinstance(op.operands[0], BlockArgument)}
    position = {id(op): i for i, op in enumerate(block.ops)}
    sources = {position[id(x.owner)] for x in scores}
    rows = Counter(frozenset(sources.intersection(dependency_slice(p.owner, 0, position))) for p in panels)
    if (not scores or any(ir.op_name(x.owner) != DISPATCH for x in depths)
            or any(len(group) != count for group, count in rows.items())
            or len(panels) != len(scores) or set().union(*rows) != sources):
        raise ValueError("expected scaled QK readouts and live PV inputs")
    issued = Counter(event["name"] for event in events)
    for name in ("VMIN_BF16", "VSUB_BF16", "VEXP", "VREDSUM_ROW_BF16"):
        if issued[name] < len(scores):
            raise ValueError(f"missing device softmax work: {name}")
    # A pointwise maximum can combine key panels before the row reduction.
    if (issued["VREDMAX_ROW_BF16"] < len(rows) or issued["VRECIP_BF16"] < len(rows)
            or issued["VMAX_BF16"] + issued["VREDMAX_ROW_BF16"] < len(panels)
            or issued["VADD_BF16"] < len(panels) - len(rows)):
        raise ValueError("missing row maximum, sum or reciprocal")
    if issued["VMATPUSH_ABF16_MXU0"] != issued["VMATPOP_FP8_MXU0"]:
        raise ValueError("unpaired MXU0 FP8 conversion")
    if issued["VFP8PACK"] + issued["VMATPOP_FP8_MXU0"] < len(panels):
        raise ValueError("expected reciprocal normalization and device FP8 conversion before PV")
    return scores


def check_chains(module, design, events):
    """Match rounded SSA edges to dynamic accumulator lifetimes, allowing independent interleaving."""
    verify(module, [design])
    block = ir.entry_function(module).body.block
    tiles = [op for op in block.ops if ir.op_name(op) == TILE]
    depths = {}
    for op in tiles:
        if op.attributes["mapping"].data != SEEDED:
            raise ValueError("expected a uniform seeded tile program")
        depth = 1
        if len(op.operands) == 3:
            seed = op.operands[2]
            if seed not in depths or not seed.has_one_use():
                raise ValueError("expected a linear chain of rounded BF16 partials")
            depth += depths.pop(seed)
        depths[op.results[0]] = depth
    # A selected scale consumes the final rounded readout, never a live seed.
    scales = [op for op in block.ops if ir.op_name(op) == DISPATCH]
    for op in scales:
        body = list(op.regions[0].block.ops)
        source = op.operands[0]
        if (op.attributes["mapping"].data != SEEDED or len(body) != 2
                or [x.data for x in body[0].attributes["epilogue"]] != ["scale"]
                or source not in depths or not source.has_one_use() or ir.op_name(source.owner) != TILE):
            raise ValueError("expected a single column scale after the last K panel")
        depths[op.results[0]] = depths.pop(source)
    vectors = bf16_vector_recipes(design, SEEDED)
    instructions = {lane["instruction"] for lane in vectors.values()}
    edges = module.attributes.get(REUSE, ())
    # The two-tile control has exactly one unselected handoff. It has to
    # traverse the BF16 register pair before the accumulating instruction.
    reload = len(tiles) == 2 and len(depths) == 1 and not edges
    softmax = module.attributes.get("prov.softmax")
    scores = set()
    if softmax is not None:
        if softmax.data != "bf16_tree32_q12":
            raise ValueError("unknown attention contract")
        scores = _attention(block, depths, events)
    if (not depths or len(block.last_op.operands) != len(depths) - len(scores)
            or set(block.last_op.operands) != depths.keys() - scores
            or len(edges) + int(reload) != len(tiles) - len(depths)
            or any(edge.data["kind"].data != "retain_rounded_partial" for edge in edges)):
        raise ValueError("unexpected rounded partial selection")
    roles = {stage["instruction"]: stage["role"] for stage in design.software["mappings"][SEEDED]["stages"]}
    slots, live, completed = set(), {}, []
    scaled = 0
    pair = None
    for event in events:
        name = event["name"]
        if scores and name in ("VSUB_BF16", "VADD_BF16", "VMATPUSH_ABF16_MXU0", "VMATPOP_FP8_MXU0"):
            continue
        if name in instructions:
            if name != vectors["scale"]["instruction"] or not completed or scaled >= len(completed) + len(scores):
                raise ValueError("expected a selected scale after a completed readout")
            scaled += 1
            continue
        if not name.startswith("VMAT"):
            continue
        fields = event["fields"]
        role = roles.get(name)
        if role == "load_weights":
            slots.add(fields["weight_slot"])
            continue
        bank = fields.get("accumulator")
        if reload and role == "readout" and live.get(bank) == 1 and pair is None:
            pair = fields["destination"]
            del live[bank]
        elif reload and role == "load_seed" and pair is not None and fields["source"] == pair and bank not in live:
            live[bank] = 1
            pair, reload = None, False
        elif role == "readout" and bank in live:
            completed.append(live.pop(bank))
        elif role in ("first_product", "next_product") and fields["weight_slot"] in slots:
            if pair is not None or (role == "next_product") != (bank in live):
                raise ValueError("product resets a live partial or continues an empty accumulator")
            live[bank] = live.get(bank, 0) + 1
        else:
            raise ValueError(f"unexpected {name} or missing weight/accumulator")
    if reload or live or sorted(completed) != sorted(depths.values()):
        raise ValueError("issued K chains differ from selected rounded continuations")
    if scaled != len(scales) + len(scores):
        raise ValueError("missing a selected scale after the final K panel")
    return {"logical_tiles": len(tiles), "chains": completed, "retained_partials": len(edges),
            "scaled_readouts": len(scales), **({"softmax_panels": len(scores)} if scores else {})}


def dma_wait_cycles(trace):
    """Penguin counts blocked issue, including any preceding delay. Do not add this to DELAY."""
    now, total = 0, 0
    waits, started = set(), {}
    with trace.open() as stream:
        for line in stream:
            kind, *fields = line.rstrip().split("\t")
            if kind == "C=":
                now = int(fields[0])
            elif kind == "C":
                now += int(fields[0])
            elif kind == "L" and ": dma.wait " in fields[2]:
                waits.add(fields[0])
            elif kind in ("S", "E") and fields[-1] == "wait" and fields[0] in waits:
                if kind == "S":
                    started[fields[0]] = now
                elif fields[0] in started:
                    total += now - started.pop(fields[0])
                else:
                    raise ValueError("unmatched DMA wait in trace")
    if started:
        raise ValueError("incomplete DMA wait trace")
    return total


def frame(arguments, goldens, abi, signature, design, mapping=grade.MAPPING):
    """Place ordered arguments and poisoned results between two guarded lines."""
    m, n, k = design.software["mappings"][mapping]["tile"]
    line = design.software["configuration"]["vmem_line_bytes"]
    stride = max(k * max(m, n), 2 * m * n)
    start = grade.A_BASE - line
    memory = bytearray([0x5A]) * ((len(arguments) + len(goldens)) * stride + 2 * line)
    expected = memory.copy()
    for group, values, types, offset in (("inputs", arguments, signature.inputs, 0),
                                          ("outputs", goldens, signature.outputs, len(arguments))):
        for i, (data, tensor, slot) in enumerate(zip(values, types, abi[group], strict=True)):
            address = grade.A_BASE + (offset + i) * stride
            if group == "inputs" and len(tensor.get_shape()) == 1:
                from merlin.testgen.quantization.floating import bias_planes

                shape, element, dtype, layout = (n,), "bf16", "bf16", "bf16_column_broadcast"
                stored = bias_planes(np.frombuffer(data, "<u2"), m, n // 2).tobytes()
            elif group == "inputs" and str(tensor.element_type) == "f8E4M3FN":
                shape, element, dtype, layout = tensor.get_shape(), "f8E4M3FN", "fp8_e4m3fn", "row_major"
                if shape not in ((m, k), (n, k)):
                    raise ValueError("unexpected FP8 tile shape")
                stored = data
            else:
                shape, element, dtype, layout = (m, n), "bf16", "bf16", "bf16_column_halves"
                stored = np.frombuffer(data, "<u2").reshape(m, 2, n // 2).transpose(1, 0, 2).tobytes()
            if (tensor.get_shape() != shape or str(tensor.element_type) != element
                    or slot != {"index": i, "address": address, "bytes": len(stored), "dtype": dtype, "layout": layout}):
                raise ValueError(f"wrong {group} layout at index {i}")
            window = slice(address - start, address - start + len(stored))
            expected[window] = stored
            # 0xffff is a BF16 NaN. No byte of the initial frame may depend on the golden.
            memory[window] = stored if group == "inputs" else b"\xff" * len(stored)
    return start, memory, expected


def check(image, arguments, goldens, destination, *, runner, runner_sha256, interlocked, timeout,
          design, signature, interface):
    mapping = image.record["mapping"]
    if interlocked or mapping not in (grade.MAPPING, SEEDED) or image.abi.get("schema") != ABI:
        raise ValueError("expected the strict Atlas tile ABI")
    destination.mkdir()
    events = grade.issued_events(design, image.code, destination)
    module = ir.parse(interface.read_text())
    block = ir.entry_function(module).body.block
    if mapping == SEEDED:
        evidence = check_chains(module, design, events)
    elif ir.op_name(block.first_op) == DISPATCH:
        stages = []
        for op in list(block.ops)[:-1]:
            body = list(op.regions[0].block.ops)
            if ir.op_name(body[0]) == MATMUL:
                stages.append("product")
            stages.extend(item.data for item in body[-2].attributes["epilogue"])
        bindings = bf16_vector_recipes(design, grade.MAPPING)
        names = [event["name"] for event in events]
        vector = {lane["instruction"] for lane in bindings.values()}
        issued = [name for name in names if name in vector or name.startswith(("VMATMUL", "VMATPOP"))]
        roles = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}
        expected = [roles["first_product"], roles["readout"]] if stages[0] == "product" else []
        expected.extend(bindings[stage]["instruction"] for stage in stages if stage != "product")
        if issued != expected:
            raise ValueError(f"expected ordered operations {expected}, got {issued}")
        evidence = {"stages": stages, "image_sha256": sha256_bytes(image.code)}
    else:
        evidence = check_pushes(module, design, events)
    start, memory, expected = frame(arguments, goldens, image.abi, signature, design, mapping)
    profile = grade.transfers(design, events, start, start + len(memory), track_reads=True,
                              outputs=image.abi["outputs"])
    binary = destination / "program.bin"
    binary.write_bytes(image.code)
    (destination / "initial.bin").write_bytes(memory)
    (destination / "expected.bin").write_bytes(expected)
    option = declarations.option(ROOT / "sims", "penguin-functional")
    if option.locate("simulator").resolve() != runner or declarations.sha256(runner) != runner_sha256:
        raise ValueError("image panel requires its pinned Penguin runner")
    engine = grade.penguin_frame(option, start, len(memory), trace=True)
    declarations.check(engine, None)
    outcome = engines.Outcome(mapping, "matmul", {}, False)
    with engine.hold():
        engine.execute(None, [engines.Job(binary, destination, design.name, outcome)], timeout_s=timeout)
    if not outcome.passed:
        if "timeout_s" in outcome.profile:
            raise TrialUnavailable(outcome.detail)
        raise ValueError(outcome.detail)
    model = outcome.profile["simulator"]
    needs_mxu = "logical_tiles" in evidence or "product" in evidence.get("stages", ())
    unit = "Matrix1" if mapping == SEEDED else "Matrix0"
    if model["halt"] != "ecall" or (needs_mxu and model["utilization"].get(unit, 0) <= 0):
        raise ValueError(f"expected {unit} execution through ECALL")
    # This driver starts a fresh process per image. Only a deterministic, pinned
    # device clock with the same guarded input can supply exact time bounds.
    if "stages" in evidence and option.run.get("deterministic_cycles") is True:
        dma = model.get("dma", [])
        if dma and all(sum(d["bytes"] for d in dma if d["op"] == op and d["mem"] == "dram") == profile[key]
                       for op, key in (("load", "dma_read_bytes"), ("store", "dma_write_bytes"))):
            evidence["context_sha256"] = canonical_sha256([runner_sha256, option.run, "fresh-process"])
            evidence["trial_sha256"] = canonical_sha256([engine.option.run["args"], image.compile_sha256,
                                                         sha256_bytes(memory), dma])
    # Replay the same guarded frame. Keep this correctness gate separate from the Penguin score.
    for option in declarations.level(ROOT / "sims", "cycle-accurate").options:
        if option.name != "atlas-core":
            continue
        rtl = engines.build(option)
        evidence["rtl_build"] = declarations.check(rtl, None)
        replay = engines.Outcome(mapping, "matmul", {}, False)
        with rtl.hold():
            rtl.execute(None, [engines.Job(binary, destination, design.name, replay)], timeout_s=timeout)
        if not replay.passed or not replay.cycles:
            raise ValueError(f"AtlasCore replay failed: {replay.detail}")
        profile["rtl_cycles"] = replay.cycles
    # Count dynamic products, excluding weight pushes, conversions and readouts.
    binding = design.software["mappings"][mapping]
    products = {s["instruction"] for s in binding["stages"] if s["role"] in ("first_product", "next_product")}
    issued = sum(event["name"] in products for event in events)
    profile.update(logical_dispatches=sum(ir.op_name(op) in (TILE, DISPATCH) for op in block.ops),
                   issued_macs=issued * math.prod(binding["tile"]),
                   instructions=model["instructions"], launches=1,
                   dma_wait_cycles=dma_wait_cycles(destination / "trace.log"))
    result = {**evidence, "profile": profile, "utilization": model["utilization"],
              "passed": True, "summary": outcome.detail, "cycles": outcome.cycles,
              "launches": 1, "retired_instructions": model["instructions"], "compile_sha256": image.compile_sha256}
    write_pretty_json(destination / "verification.json", result)
    return result


def readbacks(image, design, destination):
    """Unpack the checked BF16 output planes in interface order."""
    data = (destination / "final.bin").read_bytes()
    base = grade.A_BASE - design.software["configuration"]["vmem_line_bytes"]
    m, n, _ = design.software["mappings"][image.record["mapping"]]["tile"]
    for slot in image.abi["outputs"]:
        words = np.frombuffer(data, "<u2", count=m * n, offset=slot["address"] - base)
        yield words.reshape(2, m, n // 2).transpose(1, 0, 2).copy().reshape(m, n)


def bind_cover(repo, design, source, data, out, runner, pin, context, protected, timeout, *,
               continuation=None, single_image=False):
    """Bind the selected dispatches and pass each physical readback to the next invocation."""
    from merlin.compiler.interface.materialize import dispatch_chain

    module = ir.parse(source.read_text())
    module.verify()
    verify(module, [design])
    block = ir.entry_function(module).body.block
    arguments = {id(v): value for v, value in zip(block.args, data.arguments, strict=True)}
    expected, = data.goldens
    calls = []
    dispatches = [op for op in block.ops if ir.op_name(op) == DISPATCH]

    def bind(chain, path):
        path.mkdir(parents=True)
        interface = path / "interface.mlir"
        operands, program = dispatch_chain(design, chain)
        interface.write_text(ir.print_generic(program))
        image, signature = image_panel.compile_image(repo, interface, design, path, context, protected, timeout)

        def invoke(values, run):
            directory, reports = run
            golden, = reference.evaluate(program, values)
            dest = directory / path.name / "execution"
            dest.parent.mkdir(parents=True, exist_ok=True)
            reports.append(check(image, [v.tobytes() for v in values], [golden.tobytes()], dest,
                                 runner=runner, runner_sha256=pin, interlocked=False, timeout=timeout,
                                 design=design, signature=signature, interface=interface))
            words, = readbacks(image, design, dest)
            return [words.view(golden.dtype)]

        return [id(v) for v in operands], [id(v) for v in chain[-1].results], invoke

    for i, op in enumerate(list(block.ops)[:-1]):
        if ir.op_name(op) == DISPATCH:
            if single_image and op is not dispatches[0]:
                continue
            reads, writes, invoke = bind(dispatches if single_image else [op], out / str(i))
        else:
            reads, writes = [id(v) for v in op.operands], [id(v) for v in op.results]

            def invoke(values, _, op=op, reads=reads):
                return reference.evaluate_op(op, dict(zip(reads, values, strict=True)))

        calls.append((i, reads, writes, invoke))
    result, = [id(v) for v in block.last_op.operands]
    graph = link_calls(calls, inputs=arguments, returns=[result])

    def run(directory):
        reports = []
        actual = graph.run(arguments.copy(), (directory, reports))[result]
        if not reports or actual.tobytes() != expected.tobytes():
            raise ValueError("linked output differs from the captured golden")
        if continuation:
            from merlin.contracts.numerics.recipes import ordered_matrix_recipe
            from merlin.testgen.quantization.floating import _quantized_bytes

            first = id(block.args[0])
            packed = _quantized_bytes(actual, ordered_matrix_recipe(design, grade.MAPPING))
            if sha256_bytes(packed.tobytes()) != continuation["input_sha256"]:
                raise ValueError("chained FP8 activation differs from the PyTorch capture")
            next_args = {**arguments, first: packed.view(arguments[first].dtype)}
            actual = graph.run(next_args, (directory / "next", reports))[result]
            if sha256_bytes(actual.tobytes()) != continuation["output_sha256"]:
                raise ValueError("chained output differs from the independent golden")
        profile = Counter()
        for report in reports:
            profile.update(report["profile"])
        summary = {"passed": True, "summary": f"all {len(reports)} image boundaries exact",
                   "logical_regions": len(dispatches), "dispatch_invocations": len(dispatches) * (2 if continuation else 1),
                   "launches": profile["launches"], "profile": dict(profile),
                   "cycles": sum(r["cycles"] for r in reports), "regions": reports}
        write_pretty_json(directory / "verification.json", summary)
        return summary

    return run


def _cover_identity(receipt):
    regions = receipt["regions"]
    if (not receipt["passed"] or len(regions) != receipt["logical_regions"] or len(regions) != receipt["launches"]
            or any(not r["passed"] or r["launches"] != 1 for r in regions)):
        return {}
    contexts = {r.get("context_sha256") for r in regions}
    images = [r.get("trial_sha256") for r in regions]
    if len(contexts) != 1 or not all(map(is_sha256, [*contexts, *images])):
        return {}
    # A constant total can hide opposite changes at two cuts.
    costs = [r["cycles"] for r in regions]
    return {"context_sha256": contexts.pop(), "trial_sha256": canonical_sha256([images, costs])}


def _qualified_costs(graph, options, choices, rows, receipts):
    """Check that repeated regions used identical images, frames and costs at every cut."""
    from merlin.compiler.placement.ordered_eqsat import extract

    bounds, costs, images = {}, {}, {}
    for option, ids in options.items():
        name, _ = choices[frozenset(ids)]
        receipt = receipts[name]
        identity = _cover_identity(receipt)
        if not identity or len(ids) != len(receipt["regions"]):
            return {}, None
        ordered = sorted(ids, key=lambda rid: max(rows[rid]["ops"]))
        for rid, region in zip(ordered, receipt["regions"], strict=True):
            if (region.get("stages") != rows[rid]["signature"]["parameters"]["stages"]
                    or type(region["cycles"]) is not int or region["cycles"] <= 0
                    or images.setdefault(rid, region["trial_sha256"]) != region["trial_sha256"]
                    or costs.setdefault(rid, region["cycles"]) != region["cycles"]):
                return {}, None
        total = sum(costs[rid] for rid in ids)
        if receipt["cycles"] != total:
            return {}, None
        bounds[option] = {**identity, "cycles": [total, total]}
    if len({b["context_sha256"] for b in bounds.values()}) != 1:
        return {}, None
    proposed = extract(graph, costs)
    winner = next((k for k, ids in options.items() if set(ids) == set(proposed or ())), None)
    if winner is None or bounds[winner]["cycles"][1] != min(b["cycles"][0] for b in bounds.values()):
        return {}, None
    return {"region_cycles": costs, "proposed": proposed}, {"proposal": winner, "bounds": bounds}


def compare_covers(design, panel, runs, output, receipts, *, exhaustive=False):
    """Remeasure qualified images in alternating order and confirm the winning cover."""
    from merlin.compiler.placement.experiment import compare_choices
    from merlin.compiler.placement.ordered_eqsat import chain_graph, paths
    from merlin.testgen.support.virtual_dispatch import ordered_covers

    root = panel.parent
    cases = json.loads(panel.read_text())["cases"]
    sources = {root / cases[name]["interface"]["path"]: name for name in runs}
    bundle, = {root / Path(cases[name]["bundle"]["path"]).parent for name in runs}
    choices = {}
    for search, plan, module in ordered_covers(design, bundle, [grade.MAPPING]):
        text = ir.print_generic(module)
        matches = [name for path, name in sources.items() if text == path.read_text()]
        if len(matches) != 1:
            raise ValueError("expected one qualified interface per replayed placement")
        name, = matches
        if plan != json.loads((root / cases[name]["plan"]["path"]).read_text()):
            raise ValueError("the tested interface differs from the replayed placement")
        choices[frozenset(search["selected"])] = name, plan
    if not choices or {name for name, _ in choices.values()} != set(runs):
        raise ValueError("incomplete set of qualified device covers")
    component, = search["components"]
    # Mixed host/device choices cannot be ranked with a device-only clock.
    options = {k: ids for k, ids in component["options"].items() if frozenset(ids) in choices}
    component = {**component, "options": options}
    rows = {r["id"]: r for r in search["alternatives"]}
    graph = chain_graph(component["sites"], search["alternatives"])
    qualified, evidence = None, {}
    if graph is not None:
        if {frozenset(path) for path in paths(graph)} != choices.keys():
            raise ValueError("ordered e-graph differs from the qualified device covers")
        (output / "dispatch-egraph.mlir").write_text(ir.print_generic(graph))
        evidence, qualified = _qualified_costs(graph, options, choices, rows, receipts)
    trials = count(1)

    def measure(ids):
        name, _ = choices[frozenset(ids)]
        trial = output / "trials" / str(next(trials))
        receipt = runs[name](trial)
        return {"cover": name, "cycles": receipt["cycles"], "launches": receipt["launches"],
                "logical_regions": receipt["logical_regions"], **_cover_identity(receipt)}

    selected, report = compare_choices([component], search["baseline"], measure, len(options) - 1, 3,
                                       alternatives=rows, priority="device_first",
                                       qualified=None if exhaustive else qualified)
    name, plan = choices[frozenset(selected)]
    write_pretty_json(output / "selected-plan.json", plan)
    write_pretty_json(output / "dispatch-search.json", {
        **report, "selected": selected, "program_key": search["program_key"], "cover": name,
        "egraph": evidence, "timed_executions": next(trials) - 1,
        "timing_scope": "device", "runner_sha256": json.loads(panel.read_text())["runner_sha256"],
    })
    return name


def compare_residency(design, root, cases, output, runner, pin, receipts, *, names, destination):
    """Compare two qualified images for one SSA edge through the shared residency search."""
    from merlin.compiler.pipeline import lower, write
    from merlin.runtime.device_image import load_image
    from merlin.verification.numerical import load_program

    trials = count(1)

    class Meter:
        budget, repeats = 1, 3

        def measure(self, bundle, program, units, text, *args, tile_reuse):
            name = names[bool(tile_reuse)]
            interface = root / cases[name]["interface"]["path"]
            if interface.read_text() != text:
                raise ValueError("residency trial differs from the qualified interface")
            folder = output / name
            image = load_image(folder / "compiled/compile.json", design, digest=receipts[name]["compile_sha256"])
            data = load_program(bundle, program, io_only=True)
            return check(image, [v.tobytes() for v in data.arguments], [v.tobytes() for v in data.goldens],
                         folder / f"trial-{next(trials)}", runner=runner, runner_sha256=pin, interlocked=False,
                         timeout=30, design=design, signature=ir.entry_function(ir.parse(text)).function_type,
                         interface=interface)

    bundle, = {root / Path(cases[name]["bundle"]["path"]).parent for name in names}
    recipe = json.loads((bundle / "recipe.json").read_text())
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    result, = lower(bundle, [design], plan, tile_recipe=recipe, dispatch_runner=Meter())
    write([result], output / destination, plan)
    return names[bool(result.dispatch_search["selected_tile_reuse"])]


def compare_launches(design, source, data, directory, runner, pin, timeout, whole, compile_group, *,
                     soc=None, resident=()):
    """Vary only image boundaries. Grade every returned panel against its original golden."""
    from merlin.compiler.schedule.program import compare_tile_plans, tile_plans

    module = ir.parse(source.read_text())
    plans = tile_plans(module, design)
    if not plans or len(plans[0]) != 1:
        return None
    full, = plans[0]
    frozen = {full.outputs: (*whole, source)}
    trials = count(1)

    def bind(group):
        path = directory / "groups" / "-".join(map(str, group.outputs))
        path.mkdir(parents=True)
        interface = path / "interface.mlir"
        interface.write_text(ir.print_generic(group.module))
        return *compile_group(interface, destination=path), interface

    def measure(plan):
        trial = directory / "trials" / str(next(trials))
        trial.mkdir(parents=True)
        reports = []
        for i, group in enumerate(plan):
            try:
                if group.outputs not in frozen:
                    frozen[group.outputs] = bind(group)
                image, signature, interface = frozen[group.outputs]
                result = check(image, [data.arguments[j].tobytes() for j in group.inputs],
                               [data.goldens[j].tobytes() for j in group.outputs], trial / str(i),
                               runner=runner, runner_sha256=pin, interlocked=False, timeout=timeout,
                               design=design, signature=signature, interface=interface)
                if not result["passed"] or result["launches"] != 1:
                    raise TrialUnavailable("expected one verified launch per image")
                reports.append(result)
            except (RuntimeError, ValueError) as exc:
                raise TrialUnavailable(f"outputs {group.outputs}: {exc}") from exc
        receipt = {"launches": len(plan), "images": [row["compile_sha256"] for row in reports]}
        for key in ("logical_dispatches", "dma_read_bytes", "dma_write_bytes"):
            receipt[key] = sum(row["profile"][key] for row in reports)
        if soc is None:
            return {**receipt, "cycles": sum(row["cycles"] for row in reports)}
        choice, tools = soc
        images = [frozen[group.outputs][0] for group in plan]
        traffic = timing.write_plan(trial, design, plan, images, resident)
        outcome = engines.Outcome(directory.name, SEEDED, {}, False)
        timing.execute(trial, choice, tools, outcome, repeated=True, timeout=1800, launches=len(images))
        return {**receipt, **traffic, **outcome.profile, "cycles": outcome.cycles}

    # Each RTL sample is a fresh SoC reset, including the confirmation pair.
    winner, search = compare_tile_plans(plans, measure, repeats=1 if soc else 3)
    if search["status"] == "no_comparable_measurement":
        if soc:
            raise ValueError("no verified pair of Shuttle launch plans")
        # Only the original image is known to have passed the panel.
        winner = plans[0]
        search["selected"] = str(len(full.outputs))
    scope = {"timing_scope": "device", "runner_sha256": pin}
    if soc:
        scope = {"timing_scope": "host+device (packed plan)", "engine_build": soc[0].engine_build,
                 "harness_source_sha256": sha256_file(timing.HOST), "penguin_sha256": pin}
    write_pretty_json(directory / "launch-search.json", {
        **search, **scope, "source_sha256": sha256_file(source),
        "groups": [{"inputs": g.inputs, "outputs": g.outputs, "compile_sha256": frozen[g.outputs][0].compile_sha256}
                   for g in winner],
    })
    return len(winner)


def confirm_gain(result, baseline):
    """Confirm the predicted gain and veto regressions on the same held-out RTL frames."""
    metrics = result["metrics"]
    gains = metrics["speedup_by_program"]
    passed = metrics["speedup"] >= 1.02 and min(gains.values()) >= 1
    detail = f"held-out speedup {metrics['speedup']:.4f}x, require 1.02x with no graph regression"
    if "scored_programs" in metrics and any("rtl_cycles" in case["profile"] for case in baseline["cases"].values()):
        def cycles(report, group):
            return sum(report["cases"][name]["profile"]["rtl_cycles"] for name in group)

        rtl = {key: cycles(baseline, group) / cycles(result, group)
               for key, group in metrics["scored_programs"].items()}
        metrics["rtl_speedup_by_program"] = rtl
        passed &= min(rtl.values()) >= 1
        detail += f", minimum AtlasCore speedup {min(rtl.values()):.4f}x (require 1.0x)"
    result["checks"].append({"name": "held-out-gain", "passed": passed, "detail": detail})
    result["summary"] += ". " + detail
    result["passed"] = result["passed"] and passed


def evaluate(repo, panel, output, *, speed=False, confirm=False, compare=False, exhaustive=False, single_image=False,
             soc=False, unpinned=False):
    runner = declarations.option(ROOT / "sims", "penguin-functional").locate("simulator")
    design = grade.load_design(ROOT / "spec")
    pin = sha256_file(runner)
    runs = {}
    launches = {}
    record = json.loads(panel.read_text())
    cases = record["cases"]
    # Standalone comparisons need the same protection as the author loop, including
    # the original cache even if this process has a different MERLIN_CACHE.
    private = json.loads((ROOT / "run.json").read_text())["codex"]["deny_read"]
    deny = tuple(ROOT / path for path in private)
    comparator = None
    if compare and soc:
        tools = timing.Tools.find(repo=ROOT)
        choice = engines.select(design.name, engine="verilator-atlas", tools=tools,
                                sims=ROOT / "sims", unpinned=unpinned)
        comparator = choice, tools

    def run(compiler, destination, baseline=None):
        def graph(name, interface, data, path, context, protected, timeout):
            runs[name] = bind_cover(compiler, design, interface, data, path, runner, pin, context, protected, timeout,
                                    continuation=cases[name].get("continuation"), single_image=single_image)
            return runs[name](path)

        def compare_images(name, interface, data, path, whole, compile_group, timeout):
            if whole[0].record["mapping"] != SEEDED or "score_group" not in cases[name] or len(data.goldens) < 2:
                return
            selected = compare_launches(design, interface, data, path, runner, pin, timeout, whole, compile_group,
                                        soc=comparator, resident=cases[name].get("resident_inputs", ()))
            if selected is not None:
                launches[name] = selected

        return image_panel.grade(compiler, panel, ROOT / "spec", Path(__file__), runner, destination,
                                 baseline=baseline, graph=graph, compare_images=compare_images if compare else None,
                                 publish=False, deny=deny)

    baseline = None
    if speed or confirm:
        seed = baseline_repo(None, True)
        if seed is None:
            raise ValueError("placed timing requires the qualified compiler in MERLIN_BASELINE")
        base = output.with_name(output.name + "-baseline")
        qualified = run(seed, base)
        if not qualified["passed"]:
            raise ValueError("the baseline compiler did not qualify on the complete panel")
        baseline = base / "verification.json"
        write_pretty_json(baseline, qualified)
        runs.clear()
    result = run(repo, output, baseline)
    metrics = result["metrics"]
    metrics.update(engine="penguin-functional", fidelity="functional", panel_sha256=result["panel_sha256"])
    # The stage runner saves metrics and discards the grader's temporary directory.
    metrics["launches_by_case"] = {name: row["launches"] for name, row in result["cases"].items() if row["passed"]}
    if "scored_programs" in metrics:
        for group in metrics["profile_by_program"].values():
            for name, profile in group.items():
                group[name] = grade.feedback(profile)
    rtl = {name: row["profile"]["rtl_cycles"] for name, row in result["cases"].items()
           if "rtl_cycles" in row.get("profile", {})}
    if rtl:
        metrics["rtl_cycles_by_case"] = rtl
    if soc and not compare:
        # A failed SoC tier must never report the functional simulator's score.
        result["metrics"] = {"panel_sha256": result["panel_sha256"], "speedup": None}
        if result["passed"]:
            try:
                timing.placed_panel(design, cases, output, result, seed=record["seed"],
                                    baseline=(base, qualified) if baseline else None,
                                    workload=panel.parent.name == "workload", unpinned=unpinned)
            except ValueError as exc:
                result["passed"] = False
                result["checks"].append({"name": "soc", "passed": False, "detail": str(exc)})
                result["summary"] += f". SoC replay failed: {exc}"
    if result["passed"] and comparator:
        if not launches:
            raise ValueError("no eligible launch comparisons on this panel")
        metrics.update(launch_timing_scope="host+device (packed plan)", launch_engine_build=comparator[0].engine_build,
                       selected_launches=launches)
    elif result["passed"] and compare:
        metrics.update(single_image=single_image, selected_launches=launches)
        for program in sorted({cases[name]["program"] for name in runs}):
            group = {name: run for name, run in runs.items() if cases[name]["program"] == program}
            dest = output if program == "ordered_bias_relu" else output / program
            dest.mkdir(exist_ok=True)
            winner = compare_covers(design, panel, group, dest, result["cases"], exhaustive=exhaustive)
            metrics.setdefault("selected_covers", {})[program] = winner
            if dest == output:
                metrics["selected_cover"] = winner
        pairs = {"weight": ("separate", "retained"), "partial": ("reload", "partial")}
        for kind, names in pairs.items():
            if names[0] in cases:
                metrics[f"selected_{kind}"] = compare_residency(
                    design, panel.parent, cases, output, runner, pin, result["cases"],
                    names=names, destination=f"{kind}s",
                )
    if result["passed"] and confirm:
        confirm_gain(result, qualified)
    write_pretty_json(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--public", action="store_true")
    split.add_argument("--qualification", action="store_true")
    split.add_argument("--heldout", dest="evaluation", action="store_const", const="heldout")
    split.add_argument("--sweep", dest="evaluation", action="store_const", const="sweep")
    split.add_argument("--workload", dest="evaluation", action="store_const", const="workload")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--soc", action="store_true", help="replay the prepared host-inclusive probes on EE290 RTL")
    parser.add_argument("--unpinned", action="store_true", help="allow a local SoC build for diagnostics only")
    parser.add_argument("--exhaustive", action="store_true", help="repeat every qualified cover comparison")
    parser.add_argument("--single-image", action="store_true", help="compare ordered covers at one launch per chain")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="compare qualified choices on frozen images")
    mode.add_argument("--speed", action="store_true", help="measure a compiler against the qualified seed")
    args = parser.parse_args()
    if args.soc and args.evaluation not in (None, "workload"):
        parser.error("--soc measures prepared performance probes or packed calls in --workload")
    if args.soc and (args.exhaustive or args.single_image):
        parser.error("--compare --soc varies only the launch boundaries of placed tile programs")
    if args.unpinned and (not args.soc or args.speed):
        parser.error("--unpinned is restricted to unscored --soc diagnostics")
    if (args.exhaustive or args.single_image) and not args.compare:
        parser.error("--exhaustive and --single-image require --compare")
    if args.compare and not args.out:
        parser.error("--compare requires --out")
    if args.evaluation and (args.compare or args.speed):
        parser.error("frozen evaluations cannot select placements or promote compilers")
    tier = args.evaluation or ("qualification" if args.qualification else "development")
    panel = ROOT / "grader" / tier / "panel.json"
    pins = json.loads((ROOT / "grader/held-out.json").read_text())
    if sha256_file(panel) != pins[tier]:
        raise ValueError("image panel differs from its prepared roster")
    repo = Path(os.environ["MERLIN_LOOP_WORKSPACE"]).resolve()
    with TemporaryDirectory(dir=ROOT / "sims") as work:
        result = evaluate(repo, panel, args.out or Path(work) / "out", speed=args.speed,
                          confirm=args.speed and args.qualification, compare=args.compare, exhaustive=args.exhaustive,
                          single_image=args.single_image, soc=args.soc, unpinned=args.unpinned)
    print(json.dumps({k: result[k] for k in ("passed", "summary", "checks", "metrics")}))


if __name__ == "__main__":
    main()
