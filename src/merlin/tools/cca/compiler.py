"""Bind CCA effects to an OOT compiler's checked command and generated ISA stages."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_text
from merlin.compiler.lower.device_commands import WAIT, select
from merlin.compiler.schedule.commands.ir import ConcretePtr, concretize, instances
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.contracts import load_design
from merlin.contracts.isa.encoding import decode
from merlin.oot.repository.command_level import RECEIPT, SCHEMA, verify_products
from merlin.tools.cca import machine_ir
from merlin.verification.command_replay import CommandMismatch
from merlin.compiler.lower.checks import check_schedules


def _read(root, relative):
    path = (root / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{relative!r} is not a file within the compile directory")
    return path.read_text(encoding="utf-8")


def _view(text, symbol, design):
    schedule = read_schedules(text)[symbol]
    return schedule, select(schedule, design)


def _commands(schedule):
    for call, env in instances(schedule):
        yield call.instr, concretize(call, env)


def _profile(schedule, limit):
    counts, buffers, sequence = Counter(), defaultdict(Counter), []
    for name, operands in _commands(schedule):
        if len(sequence) >= limit:
            raise ValueError("counterfactual command stage exceeds the CCA event budget")
        counts[name] += 1
        for tensor in {v.tensor for v in operands.values() if isinstance(v, ConcretePtr)}:
            buffers[tensor][name] += 1
        sequence.append((name, {k: [v.tensor, v.offset] if isinstance(v, ConcretePtr) else v
                                for k, v in operands.items()}))
    return {"ordered_commands_sha256": canonical_sha256(sequence), "commands": dict(counts),
            "commands_by_buffer": {name: dict(counts) for name, counts in buffers.items()}}


def bind(lifted, target, directory, *, compile_input=None, compile_timing=None, compile_inputs=None, max_events):
    """Check one bounded device call through placed input, schedule, generated ISA and binary."""
    root = Path(directory).resolve(strict=True)
    from .ports import hooks

    service = hooks(target.spec)
    if service.bind_connected:
        connected = service.bind_connected(lifted, target, root, max_events=max_events,
                                           compile_input=compile_input, compile_timing=compile_timing,
                                           compile_inputs=compile_inputs)
        if connected is not None:
            return connected
    program, status = lifted["program"], lifted["status"]
    symbol = program["entry"]
    if (status["reason"] != "returned from the entry" or status["truncated"] or status["assumptions"]
            or status["skipped_calls"] or status["external_calls"] or not lifted["events"]
            or program["kind"] not in ("object", "elf") or not isinstance(symbol, str)):
        raise ValueError("compiler binding requires a complete, unassumed binary lift of one device symbol")
    if not target.spec or not target.effect_identity or target.machine.xlen != 64:
        raise ValueError("compiler binding requires a pinned spec/RTL binding and an RV64 pointer ABI")
    design = load_design(Path(target.spec["path"]))
    if design.sha256 != target.spec["sha256"]:
        raise ValueError("compiler design changed after the lift")
    if (root / "mixed.json").is_file():
        from subprocess import SubprocessError

        from merlin.oot.engines import ToolsMissing
        from .mixed import bind_mixed

        try:
            return bind_mixed(lifted, target, design, root, source=compile_input, timing=compile_timing,
                              inputs=compile_inputs, max_events=max_events)
        except (SubprocessError, ToolsMissing) as error:
            raise ValueError(f"mixed replay unavailable: {error}") from error
    if compile_timing is not None or compile_inputs is not None:
        raise ValueError("timed command replay requires a mixed native compile directory")
    record_text = _read(root, "compile.json")
    record = json.loads(record_text)
    stages = {stage["level"]: stage["ir"] for stage in record["stages"]}
    receipt_text = _read(root, RECEIPT)
    receipt = json.loads(receipt_text)
    if (record.get("schema") != "merlin.oot.compile" or record.get("abi") != "merlin.c"
            or receipt.get("schema") != SCHEMA or receipt.get("design_sha256") != design.sha256
            or stages.get("commands") != receipt["commands"] or "isa" not in stages):
        raise ValueError("expected a checked OOT compile with command and generated ISA stages for this design")
    command_text = _read(root, stages["commands"])
    isa_text = _read(root, stages["isa"])
    placed_text = (_read(root, "input.interface.mlir") if compile_input is None
                   else Path(compile_input).read_text(encoding="utf-8"))
    host_text = _read(root, record["host_graph"])
    if sha256_text(command_text) != receipt["commands_sha256"]:
        raise ValueError("final command stage differs from the compile receipt")
    checked = check_schedules(None, command_text, design)
    if checked != receipt["routines"] or symbol not in checked:
        raise ValueError("compiled routine or its command check differs from the receipt")
    bindings = record["program_bindings"]
    placed = verify_products(placed_text, host_text, bindings, command_text, design, report=checked)
    (dispatch_index,) = (int(index) for index, name in bindings.items() if name == symbol)
    dispatch = placed.dispatches[dispatch_index]
    schedule = read_schedules(command_text)[symbol]
    product = bind_product(lifted, target, design, schedule, isa_text, checked[symbol], dispatch=dispatch)

    provenance_path = root / "pass-provenance.json"
    provenance_text = _read(root, provenance_path.name) if provenance_path.exists() else None
    reported = {}
    if provenance_text is not None:
        provenance = json.loads(provenance_text)
        if (provenance["schema"] != "merlin.oot.pass_provenance" or provenance["target"] != design.name
                or provenance["input_sha256"] != sha256_text(placed_text)):
            raise ValueError("pass provenance differs from the OOT compile input or design")
        reported = {row["pass"]: row for row in provenance["target_reported"] if row["after"] == "commands"}
        if not reported.keys() <= record.get("pass_ir", {}).keys():
            raise ValueError("a recorded command pass has no before/after IR")
    passes = []
    previous = None
    for name in record["passes"]:
        stage = record.get("pass_ir", {}).get(name)
        if stage is None or provenance_text is not None and name not in reported:
            continue
        before, after = (_read(root, stage[side]) for side in ("before", "after"))
        if previous is not None and previous != before:
            raise ValueError(f"recorded command stages are discontinuous before {name}")
        passes.append(pass_profile(name, reported.get(name, {}), before, after, symbol, schedule, design, max_events))
        previous = after
    if previous is not None and previous != command_text:
        raise ValueError("recorded pass output differs from the final command stage")
    return {
        "scope": "one_static_device_invocation",
        "routine": symbol,
        "dispatch": {"index": dispatch_index, "function": dispatch.function.sym_name.data,
                     "mapping": dispatch.mapping, "sites": list(dispatch.sites)},
        "compile_record_sha256": sha256_text(record_text),
        "schedule_receipt_sha256": sha256_text(receipt_text),
        **({"pass_provenance_sha256": sha256_text(provenance_text)} if provenance_text is not None else {}),
        "placed_sha256": sha256_text(placed_text),
        "host_graph_sha256": sha256_text(host_text),
        "commands_sha256": sha256_text(command_text),
        "isa_sha256": sha256_text(isa_text),
        "binary_sha256": program["sha256"],
        **product,
        "passes": passes,
    }


def bind_product(lifted, target, design, schedule, isa_text, checked, *, dispatch=None):
    """Match the selected product's dynamic command sequence and generated machine IR."""
    program, status = lifted["program"], lifted["status"]
    symbol = program["entry"]
    selected = select(schedule, design)
    buffers = program.get("buffers", {})
    if any(arg.name not in buffers or buffers[arg.name]["register"] not in (f"a{i}", f"x{10+i}")
           or buffers[arg.name]["bytes"] != arg.nbytes for i, arg in enumerate(schedule.args)):
        raise ValueError("bind each device pointer in ABI order with its schedule tensor name and byte length")
    bases = {arg.name: buffers[arg.name]["address"] for arg in schedule.args}
    pending = zip(lifted["events"], _commands(selected), strict=True)
    words = {site["pc"]: int(site["word"], 16) for site in lifted["sites"]}
    sites = []

    def match(site, command, args):
        event, (want, symbolic) = next(pending)
        operands = {
            name: (bases[value.tensor] + value.offset if isinstance(value, ConcretePtr) else value) & target.machine.mask
            for name, value in symbolic.items()
        }
        word = words[event["pc"]]
        if not machine_ir.match(command, args, target, word, event):
            raise ValueError(f"ISA stage differs from lifted command {event['seq']} at {event['pc']:#x}")
        name = WAIT if command is None else f"{decode(design.isa['instructions'], word)[0]}.{event['form']}"
        actual = {key: row["value"] for key, row in event["operands"].items()}
        if (name, actual) != (want, operands):
            raise CommandMismatch(f"Lift at {event['pc']:#x} diverges", event["seq"], (want, operands), (name, actual))
        tensors = sorted({v.tensor for v in symbolic.values() if isinstance(v, ConcretePtr)})
        sites.append({"event": event["seq"], "isa_op": site, "pc": event["pc"], "tensors": tensors})

    try:
        machine_ir.replay(isa_text, design, target, symbol, bases.values(), match, budget=status["steps"])
    except StopIteration:
        raise ValueError("generated ISA issues more commands than the lifted binary") from None
    if next(pending, None) is not None:
        raise ValueError("generated ISA issues fewer commands than the lifted binary")

    tensors = [{"name": a.name, "shape": list(a.shape), "dtype": a.dtype, "access": a.access}
               for a in schedule.args]
    if schedule.window or getattr(dispatch, "schedule", None) == "direct_convolution":
        from .mixed import window_contract

        if dispatch is None:
            raise ValueError("a window schedule requires a verified convolution dispatch")
        contract = window_contract(dispatch, None, design)
        if contract["readout"] != checked.get("readout", "full"):
            raise ValueError("compiled window readout differs from the placed convolution")
        aliases = {arg.name: port["name"] for arg, port in zip(schedule.args, contract["tensors"], strict=True)}
        for row in sites:
            row["tensors"] = [aliases[name] for name in row["tensors"]]
        return {"contract": contract, "events": sites, "physical_tensors": tensors, "tensor_roles": aliases,
                "selected": _profile(selected, status["commands"])}
    return {"contract": {"operation": "matmul", "tensors": tensors, "readout": checked.get("readout", "full")},
            "events": sites}


def pass_profile(name, row, before, after, symbol, schedule, design, max_events):
    """Recheck and summarize a saved command rewrite for the selected routine."""
    old, new = (_view(text, symbol, design) for text in (before, after))
    if old[0].args != schedule.args or new[0].args != schedule.args:
        raise ValueError(f"{name} changes the device routine's tensor interface")
    check_schedules(before, after, design)
    past, current = (_profile(view[1], max_events) for view in (old, new))
    return {"pass": name, "before_sha256": sha256_text(before), "after_sha256": sha256_text(after),
            **({"declared_library": row["library"]} if "library" in row else {}),
            **({"declared_derivative": row["derived_from"]} if "derived_from" in row else {}),
            "changed_selected_commands": past["ordered_commands_sha256"] != current["ordered_commands_sha256"],
            "before": past, "after": current}
