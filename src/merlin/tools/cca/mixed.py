"""Join an RV64 lift to the checked mixed program ABI and its schedule receipts.

The rolling verifier binds the source projection to the declared row ABI.
Compile directories supply data only.
"""

import json
from dataclasses import asdict
from math import prod
from pathlib import Path

from xdsl.dialects import func

from merlin.common.digest import (
    canonical_sha256,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from merlin.compiler.frontend import ir
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.compiler.target.systolic.convolution.dense_views import pointwise_dense_view
from merlin.compiler.target.systolic.spatial.rolling_window import rolling_effects
from merlin.contracts.numerics.readout import GroupedScale, scale_bits
from merlin.library import catalog
from merlin.oot.grading.dispatch_trace import check_matrix_commands
from merlin.oot.grading.measurement import counter_scope
from merlin.oot.repository.command_level import verify_products
from merlin.oot.repository.dispatch_checks import verify_program
from merlin.oot.repository.rolling import check_schedule, placed_dispatch, require_rolling_readout, stage_file
from merlin.runtime.cli import trace_arguments
from merlin.runtime.elf import placed_call_sequence
from merlin.runtime.rolling import check_rolling_elf, checked_outcome
from merlin.runtime.toolchain import Tools
from merlin.tools.cca.compiler import bind_product, pass_profile
from merlin.tools.cca.lifting import load_elf
from merlin.tools.cca.workloads import check_contract
from merlin.compiler.lower.checks import check_schedules


def _pointers(spec):
    """Find whole-register host addresses from the ISA snapshot for the RV64 trace ABI."""
    result = {}
    for instruction, forms in spec["semantics"]["forms"].items():
        for form in forms:
            host = [port["at"] for case in form.get("cases") or ()
                    for port in (*case["reads"], *case["writes"])
                    if isinstance(port, dict) and port.get("memory") == "host"]
            fields = [(r["register"], f["name"]) for r in form.get("registers") or () for f in r["fields"]
                      if f["offset"] == 0 and f["width"] == 64 and f.get("step", 1) == 1
                      and ["this", f["name"]] in host]
            if len(fields) == 1 and all(at == ["this", fields[0][1]] for at in host):
                register, field = fields[0]
                result[instruction, form["name"]] = register, field if len(forms) == 1 else f"{form['name']}.{field}"
    return result


def _physical(lifted, names, arguments):
    """Rebase only declared host pointers. Keep PCs, words and all other register bits exact."""
    buffers = lifted["program"]["buffers"]
    bases = [(name, buffers[name]["address"], buffers[name]["bytes"], base)
             for name, base in zip(names, arguments, strict=True)]
    spec = lifted["target"]["spec"]
    pointers = _pointers(spec)
    sites_by_pc = {site["pc"]: site for site in lifted["sites"]}
    stream, sites = [], []
    for event in lifted["events"]:
        pc, tensors = event["pc"], []
        site = sites_by_pc[pc]
        word = int(site["word"], 16)
        if event["name"] == "fence":
            if word != 0x0ff0000f or event["operands"]:
                raise ValueError(f"expected a full fence at {pc:#x}")
            stream.append((pc, None, 0, 0))
        else:
            rs1, rs2 = (event["operands"][key]["value"] for key in ("rs1", "rs2"))
            if rs1 is None or rs2 is None:
                raise ValueError(f"unresolved operand at {pc:#x}")
            instruction = spec["names"].get(event["name"], event["name"])
            pointer = pointers.get((instruction, event.get("form")))
            if not pointer and site["role"] in ("load", "store"):
                raise ValueError(f"missing host pointer binding at {pc:#x}")
            if pointer:
                register, field = pointer
                address = event["fields"].get(field)
                operands = {"rs1": rs1, "rs2": rs2}
                if address is None or address != operands.get(register):
                    raise ValueError(f"unbound host address at {pc:#x}")
                if address:
                    matches = [(name, actual + address - start) for name, start, size, actual in bases
                               if start <= address < start + size]
                    if len(matches) != 1:
                        raise ValueError(f"unbound host address at {pc:#x}")
                    (tensor, operands[register]), = matches
                    tensors.append(tensor)
                    rs1, rs2 = operands["rs1"], operands["rs2"]
            stream.append((pc, word, rs1, rs2))
        sites.append({"event": event["seq"], "pc": pc, "isa_op": None, "physical_op": event["seq"],
                      "tensors": tensors})
    return stream, sites


def _match_call(lifted, contract, arguments, actual):
    names = [row["name"] for row in contract["tensors"]]
    expected, _ = _physical(lifted, names, arguments)
    if len(expected) != len(actual):
        raise ValueError("executed and lifted command counts differ")
    for index, (observed, want) in enumerate(zip(actual, expected, strict=True)):
        if observed != want:
            raise ValueError(f"executed command {index} differs from the lift at {want[0]:#x}")
    return {"abi_addresses": dict(zip(names, arguments, strict=True)), "commands": len(actual),
            "ordered_pc_word_operands_sha256": canonical_sha256(actual)}


def window_contract(dispatch, row, design):
    """Recover the source window and epilogue. This checks no physical command order."""
    mapping = design.software["mappings"].get(dispatch.mapping, {})
    if dispatch.schedule != "direct_convolution" or mapping.get("operation") != "matmul":
        raise ValueError("window route requires a convolution")
    conv, readout = dispatch.window(), dispatch.window_readout()
    window = conv.window
    batch, _, _, channels = window.input_shape
    biased = len(dispatch.call.operands) == 3
    dim = mapping["tile"][0]
    route = "oot_dispatch" if row is None else row["path"]
    rolling = route in ("rolling", "rolling_grouped")
    scaled = readout.scale is not None
    if (not conv.fits_index_width(32)
            or row is not None and (rolling != ("rolling_window" in row)
                                     or not rolling and route not in ("direct", "direct_overlap"))):
        raise ValueError("inconsistent convolution route, index width or readout")
    if rolling:
        require_rolling_readout(dispatch)
    m, k, f = batch * prod(window.output_spatial), prod(window.kernel) * channels, conv.filters
    expected = {"shape_mkn": [f, k, m] if conv.transpose_output else [m, k, f]}
    policy = "full"
    if biased:
        expected["bias_argument"] = 2
    if scaled:
        expected["scale"] = asdict(readout)["scale"]
        if readout.relu:
            expected["relu"] = True
        if isinstance(readout.scale, GroupedScale):
            if not readout.scale.fits(dim):
                raise ValueError("one store tile cannot apply multiple column scales")
            policy = {"group_columns": readout.scale.columns, "relu": readout.relu,
                      "scale_bits": [scale_bits(s) for s in readout.scale.values]}
        else:
            policy = {"scale_bits": scale_bits(readout.scale), "relu": readout.relu}
    if route == "direct":
        view = pointwise_dense_view(window, f, output_shape=(m, f))
        if view is not None and (m + dim - 1) // dim * dim < 1 << 31:
            expected["pointwise_dense_view"] = view.record()
    elif route == "direct_overlap":
        p = design.software["programming"]
        if p["hazard_policy"] != "hardware_reservation_station" or p["issue_order"] != "dependency_ready_per_queue":
            raise ValueError("direct overlap requires ordered reservation-station hazards")
    keys = {"shape_mkn", "bias_argument", "scale", "relu", "pointwise_dense_view"}
    if row is not None and canonical_sha256(expected) != canonical_sha256({k: row[k] for k in keys & row.keys()}):
        raise ValueError("convolution metadata differs from placed window or readout")

    def tensor(name, shape, dtype):
        return {"name": name, "shape": list(shape), "dtype": dtype, "access": "write" if name == "output" else "read"}

    ports = [tensor("image", window.input_shape, "i8"),
             tensor("weights", (*window.kernel, channels, conv.filters), "i8")]
    if biased:
        ports.append(tensor("bias", (conv.filters,), "i32"))
    ports.append(tensor("output", (batch, *window.output_spatial, conv.filters), "i8" if scaled else "i32"))
    contract = {"operation": "conv2d", "tensors": ports,
                "window": {key: list(getattr(window, key)) for key in ("stride", "padding", "dilation")},
                "seed": "bias" if biased else "zero", "readout": policy}
    check_contract(contract)
    return contract


def _rolling_checker(design):
    from merlin.verification import rolling

    fields = getattr(design, "software", {}).get("programming", {}).get("row_transfer")
    if not fields:
        raise ValueError("rolling replay requires programming.row_transfer in the software contract")
    return rolling, {"callable": "merlin.verification.rolling:compare_rolling_commands",
                     "sha256": sha256_file(Path(rolling.__file__)), "binding_sha256": canonical_sha256(fields)}


def _rolling(lifted, design, spec, root, source, placed, record, index, timing):
    rolling_commands, checker = _rolling_checker(design)
    dispatch, row = placed_dispatch(placed, record, index, design=design)
    receipt = row["rolling_window"]
    text = stage_file(root, receipt["artifact"]).read_text()
    plan, proof = check_schedule(dispatch, row, text)
    group = proof.get("output_rows_per_group")
    if row["path"] != ("rolling_grouped" if group is not None else "rolling"):
        raise ValueError("rolling route and verified grouping differ")
    effects = rolling_effects(text, plan, output_rows=group)
    conv = dispatch.window()
    contract = window_contract(dispatch, row, design)
    buffers = lifted["program"].get("buffers", {})
    names, bases = [], []
    for i, tensor in enumerate(contract["tensors"]):
        name = tensor["name"]
        nbytes = prod(tensor["shape"]) * (4 if tensor["dtype"] == "i32" else 1)
        if (name not in buffers or buffers[name]["register"] not in (f"a{i}", f"x{10+i}")
                or buffers[name]["bytes"] != nbytes):
            raise ValueError(f"bind a{i} to {name} with {nbytes} bytes for the rolling device ABI")
        names.append(name)
        bases.append(buffers[name]["address"])
    stream, sites = _physical(lifted, names, bases)
    checked = rolling_commands.compare_rolling_commands(design, dispatch, plan, receipt,
                                                       bases, stream, effects)
    first_fence = next(e["seq"] for e in lifted["events"] if e["name"] == "fence")
    image_loads = [r["event"] for r in sites if r["event"] < first_fence and r["tensors"] == ["image"]]
    result = {"contract": contract, "passes": [], "events": sites, "commands": checked["commands"],
              "first_transport": {"image_loads": image_loads[:8], "image_load_count": len(image_loads),
                                  "fence_event": first_fence},
              "schedule_sha256": proof["actual_ir_sha256"], "rolling_proof": proof,
              "source_indexing": {"image_permutation": conv.image_permutation,
                                  "weight_permutation": conv.weight_permutation,
                                  "transpose_output": conv.transpose_output},
              "storage": {"slots": plan.slots, "row_stride_bytes": plan.row_stride_bytes,
                          "cache_bytes": plan.required_bytes, "panel_tiles": receipt["panel_tiles"]}}
    result["physical_checker"] = checker
    if timing is not None:
        matches = []

        def match(specification, directory, operation, window, saved, arguments, events, abstract):
            verdict = rolling_commands.compare_rolling_commands(specification, operation, window, saved,
                                                               arguments, events, abstract)
            matches.append(_match_call(lifted, contract, arguments, events))
            return verdict

        replay = check_rolling_elf(lifted["program"]["path"], source, root, timing, design=spec,
                                   tools=Tools.find(), device_object="dispatches.o", check_commands=match, timeout=300)
        if replay["source_sha256"] != sha256_text(placed) or replay["schedule_sha256"] != sha256_text(text):
            raise ValueError("rolling compile changed during the replay")
        result["replay"] = {**replay, "matched_calls": matches}
    return dispatch, result


def _matrix_replay(lifted, contract, design, spec, timing, inputs, placed, source, graph, commands, bindings, selected):
    symbol = lifted["program"]["entry"]
    evidence = {}
    if inputs is None:
        entry = ir.entry_function(ir.parse_stage(graph))
        calls = [op for op in entry.walk() if isinstance(op, func.CallOp) and op.callee.root_reference.data in selected]
        if any(op.parent is not entry.body.block for op in calls):
            raise ValueError("nested command replay requires the exact harness inputs")
        expected = [op.callee.root_reference.data for op in calls]
    else:
        symbols = {dispatch.function.sym_name.data: bindings[str(i)] for i, dispatch in enumerate(placed.dispatches)
                   if bindings[str(i)] in selected}
        expected, identity = placed_call_sequence(placed, source, trace_arguments(inputs), symbols)
        evidence["reference_inputs_sha256"] = identity
    if symbol not in expected:
        raise ValueError("the selected routine does not execute for these harness inputs")

    matches = []

    def match(name, bases, events):
        if name == symbol:
            matches.append(_match_call(lifted, contract, bases, events))

    tools = Tools.find()
    elf = Path(lifted["program"]["path"]).resolve(strict=True)
    outcome, runner = checked_outcome(elf, timing, design.name, spec.parent, tools, role="mixed")
    result = check_matrix_commands(outcome, commands, design, tools, spec.parent, timeout=300,
                                   expected=expected, on_invocation=match)
    return {"schema": f"{design.name}.executed_command_schedules.v1", **result, **evidence,
            "timing_sha256": sha256_file(timing), "timing_engine": runner.engine.name,
            "timing_engine_sha256": runner.engine_build["sha256"], "cycles": outcome.cycles,
            "design_sha256": design.sha256, "commands_sha256": sha256_text(commands),
            "matched_calls": matches}


def _matrix(lifted, target, design, spec, root, source, graph, record, bindings, index, timing, inputs, max_events):
    symbol = lifted["program"]["entry"]
    text, directory, initial, passes, commands, selected, checked, placed = _checked_products(
        root, record, design, source, graph, bindings)
    schedule = read_schedules(commands)[symbol]
    machine = stage_file(directory, "isa.mlir").read_text()
    product = bind_product(lifted, target, design, schedule, machine, checked[symbol])
    before, profiles = initial, []
    for step in passes:
        after = stage_file(directory, step["ir"]).read_text()
        if sha256_text(before) != step["before_sha256"] or sha256_text(after) != step["after_sha256"]:
            raise ValueError(f"unbound command rewrite {step['pass']}")
        profiles.append(pass_profile(step["pass"], step.get("implementation", step), before, after,
                                     symbol, schedule, design, max_events))
        before = after
    result = {**product, "passes": profiles, "schedule_receipt_sha256": sha256_text(text),
              "commands_sha256": sha256_text(commands), "isa_sha256": sha256_text(machine)}
    if timing is not None:
        result["replay"] = _matrix_replay(lifted, product["contract"], design, spec, timing, inputs, placed,
                                          source, graph, commands, bindings, selected)
    return placed.dispatches[index], result


def bind_mixed(lifted, target, design, root, *, source, timing, inputs, max_events):
    """Verify a selected device symbol. Optionally replay its complete measured invocation."""
    if source is None:
        raise ValueError("Mixed binding requires the original placed MLIR via compile_input")
    if inputs is not None and timing is None:
        raise ValueError("mixed command inputs require a timing report")
    program = lifted["program"]
    if timing is not None:
        timing = Path(timing)
        timing_data = timing.read_bytes()
        measured = json.loads(timing_data)
        scope = counter_scope(measured)
        # dispatch_trace captures the first window. Do not attach another
        # occurrence's model estimate to that command stream.
        if (scope.get("occurrence") != 0 or len(measured["counter_windows"]) != 1
                or measured["counter_windows"][0].get("estimated_cycles") != measured.get("estimated_cycles")):
            raise ValueError("mixed replay requires one complete timing window with matching cycle estimates")
        if program["kind"] != "elf" or sha256_file(program["path"]) != program["sha256"]:
            raise ValueError("timed command replay requires the exact lifted ELF")
    spec = Path(target.spec["path"])
    symbol = program["entry"]
    placed = Path(source).read_bytes().decode("utf-8")
    text, record, bindings, graph, proof = _host_binding(root, placed, design)
    rows = record["dispatches"]
    if symbol not in bindings.values():
        raise ValueError("selected symbol is absent from the verified host program")
    index = list(bindings.values()).index(symbol)
    route = rows[index]["path"]
    if route == "matmul_commands":
        dispatch, result = _matrix(lifted, target, design, spec, root, placed, graph, record, bindings,
                                   index, timing, inputs, max_events)
    elif route in ("rolling", "rolling_grouped") and inputs is None:
        dispatch, result = _rolling(lifted, design, spec, root, source, placed, record, index, timing)
    else:
        raise ValueError(f"unsupported mixed route or harness inputs for {route}")
    if timing is not None:
        replay = result["replay"]
        if (replay["elf_sha256"] != program["sha256"] or replay["timing_sha256"] != sha256_bytes(timing_data)
                or replay.get("compile_sha256", sha256_text(text)) != sha256_text(text)):
            raise ValueError("ELF, timing or compile record changed during command replay")
        replay.update(counter_scope=scope, fidelity="cycle-approx",
                      engine_qualification=measured.get("engine_qualification", "unestablished"))
    return {"scope": "one_static_device_invocation", "routine": symbol, "route": route,
            "dispatch": {"index": index, "function": dispatch.function.sym_name.data, "mapping": dispatch.mapping,
                         "sites": list(dispatch.sites)},
            "compile_record_sha256": sha256_text(text), "program_schedule_sha256": proof["program_schedule_sha256"],
            "placed_sha256": sha256_text(placed), "host_graph_sha256": proof["host_graph_sha256"],
            "binary_sha256": program["sha256"], **result}


def rolling_delta(a, b):
    """Expose the verified tradeoff between grouped transport fences and live ring storage."""
    left, right = (r.get("compiler", {}) for r in (a, b))
    if (not a.get("target") or a["target"] != b.get("target")
            or not left.get("physical_checker") or left["physical_checker"] != right.get("physical_checker")
            or left.get("contract", {}).get("operation") != "conv2d" or left["contract"] != right.get("contract")
            or any(c.get("route") not in ("rolling", "rolling_grouped") or not c.get("rolling_proof")
                   or not c.get("first_transport") for c in (left, right))):
        return None

    def view(c):
        proof = c["rolling_proof"]
        return {**c["storage"], **c["first_transport"], "schedule_sha256": c["schedule_sha256"],
                "rows_per_group": proof.get("output_rows_per_group", 1),
                "staged_rows_per_panel": proof["dynamic_stage_rows"], "fences": c["commands"]["fence"],
                "compute_commands": c["commands"]["compute"]}

    candidate, expert = view(left), view(right)
    counts = [{name: n for name, n in c["commands"].items() if name != "fence"} for c in (left, right)]
    entry = catalog()["spatial.grouped_rolling_window"]
    return {"candidate": candidate, "expert": expert, "same_non_fence_counts": counts[0] == counts[1],
            "fences_removed": candidate["fences"] - expert["fences"],
            "extra_cache_bytes": expert["cache_bytes"] - candidate["cache_bytes"],
            "library_route": {key: entry[key] for key in ("id", "checker", "test", "when")},
            "requires": ["check grouped row union and capacity beside the live weight panel",
                         "replay addresses and transport and consumer completions against the emitted binary",
                         "verify exact results and compare matched full invocations before attributing speed"]}


def _host_binding(root, placed, design):
    text = stage_file(root, "mixed.json").read_text()
    record = json.loads(text)
    if (record["schema"] != f"{design.name}.mixed_native.v1" or record["abi"] != "merlin.c"
            or record["design_sha256"] != design.sha256 or record["input_sha256"] != sha256_text(placed)
            or record["artifact_sha256"] != sha256_file(stage_file(root, record["artifact"]))):
        raise ValueError("mixed compile differs from the placed MLIR, target or native artifact")
    rows = record["dispatches"]
    bindings = {str(i): row["symbol"] for i, row in enumerate(rows)}
    graph = stage_file(root, "host.graph.mlir").read_text()
    device = load_elf(stage_file(root, "all-dispatches.o" if "command_pipeline" in record else "dispatches.o"))
    definitions = {name for name, addr in device.symbols.items() if any(lo <= addr < hi for lo, hi in device.code)}
    proof = verify_program(placed, graph, bindings, device_symbols=definitions)
    proof["device_object_sha256"] = device.sha256
    if proof != json.loads(stage_file(root, record["program_schedule_lowering"]).read_text()):
        raise ValueError("mixed host schedule differs from the verified program lowering")
    return text, record, bindings, graph, proof


def _checked_products(root, record, design, source, graph, bindings):
    path = stage_file(root, record["command_pipeline"])
    text = path.read_text()
    receipt = json.loads(text)
    directory = path.parent
    initial = stage_file(directory, "input.mlir").read_text()
    if (receipt["schema"] != f"{design.name}.command_pipeline.v1" or receipt["design_sha256"] != design.sha256
            or receipt["input_sha256"] != sha256_text(initial)
            or receipt["object_sha256"] != sha256_file(stage_file(directory, "products.o"))):
        raise ValueError("mixed commands do not bind the checked input, design and product object")
    passes = receipt["passes"]
    commands = stage_file(directory, passes[-1]["ir"]).read_text() if passes else initial
    selected = {row["symbol"] for row in record["dispatches"] if row["path"] == "matmul_commands"}
    checked = check_schedules(initial, commands, design)
    if (receipt["commands_sha256"] != sha256_text(commands) or checked != receipt["routines"]
            or selected != checked.keys()):
        raise ValueError("mixed command receipt differs from the selected routines or their final schedules")
    placed = verify_products(source, graph, bindings, commands, design, report=checked)
    return text, directory, initial, passes, commands, selected, checked, placed


def compare_windows(a, b, specific, hints):
    if delta := rolling_delta(a, b):
        specific["rolling_delta"] = delta
        if (delta["same_non_fence_counts"] and delta["fences_removed"] > 0
                and delta["expert"]["rows_per_group"] > delta["candidate"]["rows_per_group"]):
            hints.append({"family": "rolling_window", "relation": "checked_grouping",
                          "candidate_loads": delta["candidate"]["image_loads"],
                          "expert_loads": delta["expert"]["image_loads"], "evidence": delta,
                          "requires": delta["requires"]})
