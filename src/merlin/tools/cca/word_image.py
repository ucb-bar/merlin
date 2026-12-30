"""Join a word-addressed lift to a reverified native physical stream.

The external tool is explicitly selected by the caller. No executable path from
a compile receipt is trusted. The lift is always of the exact image bytes.
"""

import itertools
import json
import subprocess
from collections import Counter
from math import prod
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_file
from merlin.contracts import isa, load_design
from merlin.contracts.isa.setting_effects import schedule
from merlin.tools.cca import riscv
from merlin.tools.cca.images import load_image



def _bytes(root, name):
    path = (root / name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{name!r} is outside the compile directory")
    return path.read_bytes()


def _disjoint(buffers):
    bounds = sorted((v["address"], v["address"] + v["bytes"]) for v in buffers.values())
    if any(left[1] > right[0] for left, right in itertools.pairwise(bounds)):
        raise ValueError("buffer attribution requires disjoint host ranges")


def _native_graph(root, binary, abi):
    """Check the published graph, native execution plan and typed external addresses."""
    from merlin.compiler.semantic.model import KernelRequest

    prefix, revision = abi["namespace"], abi["revision"]
    raw = _bytes(root, "manifest.json")
    manifest = json.loads(raw)
    artifacts = manifest["stage_artifacts"]
    if (manifest["schema"] != f"{prefix}.native_resident_graph_compilation.v1"
            or manifest["artifact_kind"] != "program" or manifest["engine"] != "merlin_native"
            or not manifest["target_identity"].startswith(f"{prefix}-rtl-{revision}:")
            or manifest["binary_sha256"] != binary or artifacts["program.bin"] != binary
            or sha256_bytes(_bytes(root, "program.bin")) != binary
            or manifest["execution_plan_sha256"] != artifacts["execution_plan.json"]):
        raise ValueError("the native compile manifest differs from the image or target")

    def stage(name):
        payload = _bytes(root, name)
        if sha256_bytes(payload) != artifacts[name]:
            raise ValueError(f"{name} differs from the published stage")
        return payload

    physical = json.loads(stage("physical-program.json"))
    plan = json.loads(stage("execution_plan.json"))
    source = json.loads(_bytes(root, "source-request.json"))
    if (plan["schema"] != f"{prefix}.resident_graph_execution_plan.v1" or plan["launches_per_invocation"] != 1
            or canonical_sha256(source) != manifest["request_digest"]
            or source["target_identity"] != manifest["target_identity"]):
        raise ValueError("request or single-launch execution plan differs from the manifest")
    request = KernelRequest.from_record(source)
    if ([row["node"] for row in plan["inputs"]] != [key for key, _ in request.input_storages]
            or [row["node"] for row in plan["outputs"]] != list(request.outputs)):
        raise ValueError("source and plan disagree on ordered ports")
    buffers = {}
    for row in plan["buffers"]:
        name, address, size = row["node"], row["address"], row["bytes"]
        tensor = request.node(name).type
        width = {"fp8_e4m3": 1, "bf16": 2}.get(tensor.dtype)
        if (name in buffers or width is None or type(size) is not int or size != prod(tensor.shape) * width
                or type(address) is not int or address < 0 or address + size > 1 << 64):
            raise ValueError(f"plan has unsupported or inconsistent storage for {name}")
        buffers[name] = {"address": address, "bytes": size}
    _disjoint(buffers)
    for port in plan["inputs"] + plan["outputs"]:
        name = port["node"]
        if (port["type"] != request.node(name).type.record()
                or buffers.get(name) != {"address": port["address"], "bytes": port["bytes"]}):
            raise ValueError(f"typed port {name} differs from the physical plan")
    return stage(abi["stage"]), physical, buffers, {
        "compile_record_sha256": sha256_bytes(raw), "request_sha256": manifest["request_digest"],
        "contract": {"operation": "native_graph", "request_sha256": request.digest()},
        "execution_plan_sha256": manifest["execution_plan_sha256"],
        "publication_scope": manifest["qualification_scope"], "published_emitter_sha256": manifest[abi["emitter_digest"]],
        "declared_pipeline": plan["lowering_pipeline"], "graph_nodes": [node.record() for node in request.nodes],
        "routine": "program.bin", "dispatch": {"function": "program.bin", "mapping": "native_graph"},
    }


def _oot(root, binary, design, compile_input, abi):
    from merlin.runtime import device_image

    receipt = root / "compile.json"
    if not receipt.resolve(strict=True).is_relative_to(root):
        raise ValueError("receipt is outside the compile directory")
    image = device_image.load_image(receipt, design)
    record = image.record
    if record["device_image"]["format"] != "raw-le32" or sha256_bytes(image.code) != binary:
        raise ValueError("image differs from the OOT compile receipt")
    source = _bytes(root, "input.mlir") if compile_input is None else Path(compile_input).read_bytes()
    entry, mappings = device_image._verified_entry(source, design)
    device_image._check_source(image, source, entry, mappings)
    stage, = (row["ir"] for row in record["stages"] if row["level"] == "isa")
    routine = entry.sym_name.data
    buffers = _ports(image.abi, entry.function_type, abi)
    return _bytes(root, stage), None, buffers, {
        "compile_record_sha256": image.compile_sha256, "placed_sha256": record["input_sha256"],
        "abi_sha256": record["device_image"]["abi_sha256"], "routine": routine,
        "dispatch": {"function": routine, "mapping": record.get("mapping", record.get("mappings"))},
        "declared_passes": record["passes"],
    }


def _ports(ports, signature, abi):
    buffers = {}
    if ports.get("schema") != abi["namespace"] + ".oot.tile-abi.v1":
        raise ValueError("expected the physical tile ABI")
    declared = abi.get("abi", {}).get("ports", {})
    for side, types in [("inputs", signature.inputs), ("outputs", signature.outputs)]:
        for index, (port, tensor) in enumerate(zip(ports[side], types, strict=True)):
            element = str(tensor.get_element_type())
            if declared:
                spec = declared.get(str(tensor))
                if spec is None and tensor.get_shape() == (abi["tile"],) * 2:
                    spec = declared.get(element)
                if spec is None:
                    raise ValueError(f"no image layout for {tensor}")
                dtype, layout, size = spec["dtype"], spec["layout"], spec["bytes"]
                logical = spec.get("logical_bytes", size)
            else:
                dtype, layout, width = abi["layouts"][element]
                logical = size = prod(tensor.get_shape()) * width
            address = port["address"]
            if ((port["dtype"], port["layout"], port["bytes"], port["index"]) != (dtype, layout, size, index)
                    or port.get("logical_bytes", size) != logical
                    or type(address) is not int or address < 0 or address + size > 1 << 64):
                raise ValueError(f"{side} port {index} differs from the placed ABI")
            buffers[f"{side}[{index}]"] = {"address": address, "bytes": size, "layout": layout, "dtype": dtype}
    _disjoint(buffers)
    return buffers


def _emit(emitter, option, module):
    result = subprocess.run([emitter, option, "-"], input=module, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"image emitter {option} refused the schedule: {result.stderr.decode(errors='replace')[:1500]}")
    return json.loads(result.stdout)


def _control(pc, word, machine):
    inst = riscv.decode(word, machine)
    if inst is None or inst.kind not in ("branch", "jal", "jalr"):
        return {"kind": "trap" if inst and inst.name in ("ecall", "ebreak") else "sequential"}
    slot = {"delay_slot_word_index": pc + 1}
    if inst.kind == "jalr":
        return dict(slot, kind="jump_register", base_register=inst.rs1, offset_words=inst.imm)
    slot["target_word_index"] = pc + inst.imm // 2
    if inst.kind == "branch":
        return dict(slot, kind="conditional_direct", fallthrough_word_index=pc + 2)
    return dict(slot, kind="jump_direct")


def _verify_map(word_map, physical, words, target, design):
    from merlin.contracts.isa.stream import read_conflict, stream_rules

    rules = stream_rules(design.isa)
    abi = target.spec["word_image"]
    prefix = abi["namespace"]
    count = len(words)
    if (word_map.get("schema") != f"{prefix}.machine_word_map.v1" or word_map.get("word_count") != count
            or physical.get("schema") != f"{prefix}.physical_program.v1" or physical.get("word_count") != count
            or physical.get("pc_unit") != "instruction_word" or physical.get("word_endianness") != "little"
            or physical.get("entry_word_index") != 0 or physical.get("timing_state") != "timed"
            or not physical.get("timing_provider")
            or physical.get("selected_rtl_revision") != abi["revision"]
            or len(word_map["operations"]) != count or len(physical["instructions"]) != count):
        raise ValueError("map or timed program does not cover the selected image and RTL revision")
    rows, slot = [], None
    for pc, (word, source, op) in enumerate(zip(words, word_map["operations"], physical["instructions"], strict=True)):
        name, fields = isa.decode(design.isa["instructions"], word)
        if conflict := read_conflict(rules.get(name, {}), fields):
            raise ValueError(f"{name} at word {pc}: {conflict}")
        command = target.classify(word)
        if (command is None or target.layouts[command.name].spec != name
                or source["word_index"] != pc or source["byte_offset"] != pc * 4 or op["word_index"] != pc
                or source["word_hex"] != f"{word:08x}" or op["word_hex"] != source["word_hex"]
                or op["word_u32"] != word or op["operation"] != source["operation"]):
            raise ValueError(f"native word map, spec or RTL decoding differs at word {pc}")
        control = _control(pc, word, target.machine)
        direct = control.get("target_word_index")
        if (control != op["control"] or direct != source.get("direct_target_word_index")
                or direct is not None and not 0 <= direct < count
                or slot != op.get("delay_slot_for_word_index") or slot != source.get("delay_slot_for_word_index")
                or slot is not None and control["kind"] != "sequential"):
            raise ValueError(f"branch or delay slot differs at word {pc}")
        cycles = fields.get("cycles") if name == abi["delay_instruction"] else None
        if (cycles != op.get("explicit_delay_cycles") or cycles != source.get("explicit_stall_cycles")
                or (op["operation"] == f"{prefix}.delay") != (cycles is not None)):
            raise ValueError(f"explicit delay differs at word {pc}")
        rows.append({"pc": pc, "instruction": command.name, "operation": op["operation"], "control": control,
                     **({"delay_slot_for": slot} if slot is not None else {}),
                     **({"csr": fields["csr"]} if "csr" in fields else {}),
                     **({"explicit_delay_cycles": cycles} if cycles is not None else {}),
                     **({"source_name": source["source_name"]} if "source_name" in source else {}),
                     "schedule": {k: v for k, v in op["fields"].items() if k.startswith(prefix + ".")}})
        slot = pc if "delay_slot_word_index" in control else None
    if slot is not None:
        raise ValueError("program ends before the last control-transfer delay slot")
    return rows


def _load_timing(design, words, rows):
    """Check the issue distances implied by a straight-line image and its encoded delays.

    This projection cannot turn an unobserved wait or a taken branch into a known issue cycle.
    The external verifier remains responsible for physical timing.
    """
    from merlin.contracts.isa.setting_effects import schedule_words

    ports = {mode["id"]: mode["load_port"] for mode in design.isa["instructions"] if "load_port" in mode}
    if not ports:
        return {}
    if any(row["control"]["kind"] != "sequential" for row in rows[:-1]) or (
            rows and rows[-1]["control"]["kind"] not in ("trap", "sequential")):
        return {"load_timing": {"status": "unresolved", "reason": "requires dynamic control path"}}
    checks = []
    for pc, stamp in enumerate(schedule_words(design.isa, words, interlocked=True)):
        name = stamp["instruction"]
        if port := ports.get(name):
            stamp["port"] = port["name"]
            stamp["response"] = stamp["issue"] + port["writeback"]
        if port or stamp["stalls"]:
            checks.append({"pc": pc, **stamp})
    return {"load_timing": {
        "status": "requires_stalls" if any(check["stalls"] for check in checks) else "no_conflict",
        "scope": "single_issue_with_encoded_delays_and_no_external_stalls", "checks": checks,
    }}


def _dma_schedule(events, buffers, abi, controller):
    """Check channel retirement and local hazards. Bind host intervals when buffers are known."""
    transfers, pending, logical = [], {}, []
    ring = controller.get("ring_slots")
    field = controller["channel"]

    def check_rows(pc, start, end, read):
        for channel, transfer in pending.items():
            if read and transfer["direction"] == "write":
                continue
            lo, hi = transfer["local_rows"]
            if start < hi and lo < end:
                raise ValueError(f"word {pc} uses local rows before DMA wait on channel {channel}")

    for event in events:
        name, pc = event["name"], event["pc"]
        for access in event.get("scalar_accesses_since_previous", ()):
            if "unknown" in access:
                raise ValueError(f"word {access['pc']}: {access['unknown']}")
            if access["memory"] == abi["local"]:
                check_rows(access["pc"], access["row"], access["row"] + 1, access["kind"] == "load")
        if name == abi["wait"]:
            channel = event["fields"][field]
            if channel in pending:
                pending.pop(channel)["wait"] = event["seq"]
            continue
        for side in ("local_reads", "local_writes"):
            for access in event["effects"].get(side, ()):
                if access["memory"] != abi["local"]:
                    continue
                check_rows(pc, *access["rows"], side == "local_reads")
        if name not in (abi["load"], abi["store"]):
            continue
        read = name == abi["load"]
        channel = event["fields"][field]
        if ring and len(transfers) >= ring and "wait" not in transfers[-ring]:
            raise ValueError(f"word {pc} reuses a DMA command slot before its channel wait")
        access = event.get("reads") if read else event["effects"].get("host_writes")
        if (not access or len(access.get("ranges", [])) != 1 or access.get("relative_to") or channel in pending):
            raise ValueError(f"unresolved or overlapping DMA at word {pc}")
        lo, hi = access["ranges"][0]
        tensor, address = None, 0
        if buffers is not None:
            matches = [k for k, v in buffers.items() if v["address"] <= lo < hi <= v["address"] + v["bytes"]]
            if len(matches) != 1:
                raise ValueError(f"DMA at word {pc} escapes the declared buffers")
            tensor, = matches
            address = buffers[tensor]["address"]
        interval = (name, tensor, lo - address, hi - address)
        local, = event["effects"]["local_writes" if read else "local_reads"]
        if local["memory"] != abi["local"] or (local["rows"][1] - local["rows"][0]) * local["columns"] != hi - lo:
            raise ValueError(f"DMA at word {pc} differs from the local footprint")
        pending[channel] = {"event": event["seq"], "pc": pc, "tensor": tensor, "command": name, "direction": "read" if read else "write",
                            "bytes": list(interval[2:]), "channel": channel, "local_rows": local["rows"]}
        transfers.append(pending[channel])
        logical.append(interval)
    if pending:
        raise ValueError("image halts with pending DMA channels")
    return transfers, {"requests": len(logical), "prefix": transfers[:8],
                       "multiset_sha256": canonical_sha256(sorted(logical)), "order_sha256": canonical_sha256(logical)}


def _check_issue(lifted, target, design, *, interlocked=False):
    """Check the minimum issue distances for the executed path, without credit for memory stalls."""
    program, status = lifted["program"], lifted["status"]
    if (program["kind"] != "words" or program["entry"] != 0 or program.get("buffers") or program["registers"]
            or status["reason"] != "ecall" or status["truncated"] or status["assumptions"]
            or status["commands"] != len(lifted["events"]) or not lifted["events"]):
        raise ValueError("binding requires a complete unassumed raw image lift from reset through ECALL")
    if (not target.spec or "word_image" not in target.spec or not target.effect_identity
            or target.machine.pc_unit != "word" or target.machine.delay_slots != 1 or not target.machine.reset_zero):
        raise ValueError("expected a spec and RTL binding with reset and one delay slot")
    abi = target.spec["word_image"]
    if design.sha256 != target.spec["sha256"]:
        raise ValueError("design changed after the lift")
    timing = design.software.get("timing", {})
    if timing.get("register_holds"):
        events = lifted["events"]
        # Lifted fields contain resolved addresses. Issue rules need physical register numbers.
        decoded = {site["pc"]: isa.decode(design.isa["instructions"], int(site["word"], 16))
                   for site in lifted["sites"]}
        commands = (decoded[e["pc"]] for e in events)
        for _ in schedule(design.isa, commands, interlocked=interlocked, timing=timing, steps=(e["step"] for e in events)):
            pass
    return abi, design.isa["controllers"][abi["wait"]]


def _check_mappings(software, mappings, issued):
    """Require evidence on the executed path. A setup or a readout alone cannot prove a product."""
    products = {
        name: {s["instruction"] for s in mapping["stages"] if s["role"] in ("compute", "first_product", "next_product")}
        for name, mapping in software["mappings"].items()
    }
    selected = set(mappings)
    allowed = {op for key in selected for op in products.get(key, ())}
    unexpected = issued.intersection(set().union(*products.values())) - allowed
    if unexpected:
        raise ValueError(f"image issued unselected products {sorted(unexpected)}")
    for key in selected:
        if key in products:
            present = bool(products[key] & issued)
        elif key in software.get("elementwise_mappings", {}):
            present = software["elementwise_mappings"][key]["instruction"]["id"] in issued
        else:
            moves = software["move_mappings"][key]["instructions"]
            present = bool(moves) and issued.issuperset(moves)
        if not present:
            raise ValueError(f"no executed instruction for placed mapping {key}")


def _row_copy(case, memory):
    """A direct local transfer with no permutation, conversion or accumulation."""
    if (case.get("op") != "move" or case.get("when")
            or len(case.get("reads", ())) != 1 or len(case.get("writes", ())) != 1):
        return False
    endpoints = case["reads"] + case["writes"]
    return (all(isinstance(p, dict) for p in endpoints) and any(p.get("memory") == memory for p in endpoints)
            and not any(p.get(k) for p in endpoints for k in ("transposed", "format", "accumulate", "stride", "block_stride")))


def _scalar_copy(access, local, values):
    """Snapshot a load at its issue point. Arithmetic and constants carry no copy evidence."""
    key = access["memory"], access["row"]
    offset, size, value = access["offset"], access["size"], access["value"]
    row = local.get(key, frozenset())
    if isinstance(row, frozenset):
        row = (row,) * access["width"]
    if access["kind"] == "load":
        if value:  # A load into the zero register discards the result.
            values[value] = tuple(commands | {access["name"]} for commands in row[offset:offset + size])
    else:
        source = values.get(value, ())
        copied = tuple(commands | {access["name"]} for commands in source[:size])
        if len(copied) != size:
            copied = (frozenset(),) * size
        local[key] = row[:offset] + copied + row[offset + size:]


def _output_commands(events, transfers, abi, outputs, *, row_copies=()):
    """Propagate reaching commands through local rows, retained weights and DMA.

    Dependencies are conservative within a command. A later write replaces the previous
    producer, including a second store to the same output. Simulation still checks each byte.
    """
    local, slots, host, values = {}, {}, {}, {}
    dma = {row["event"]: row for row in transfers}
    width = None

    def rows(regions):
        return ((r["memory"], i) for r in regions for i in range(*r["rows"]))

    def commands_for(row):
        # A partial scalar overwrite must not leave an old producer credited for the row.
        return row if isinstance(row, frozenset) else frozenset.intersection(*row)

    for event in events:
        name, effect = event["name"], event["effects"]
        if "unknown" in effect:
            raise ValueError(f"cannot attribute {name}: {effect['unknown']}")
        for access in event.get("scalar_accesses_since_previous", ()):
            _scalar_copy(access, local, values)
        for write in event.get("host_writes_since_previous", ()):
            if "range" not in write:
                raise ValueError("cannot attribute an unresolved host write")
            start, end = write["range"]
            if any(start < p["address"] + p["bytes"] and p["address"] < end for p in outputs):
                raise ValueError("a scalar store overlaps a device output")
        if transfer := dma.get(event["seq"]):
            lo, hi = transfer["bytes"]
            start, end = transfer["local_rows"]
            width = width or (hi - lo) // (end - start)
            if lo % width or hi - lo != (end - start) * width:
                raise ValueError("expected aligned DMA rows of uniform width")
            for offset, row in enumerate(range(start, end)):
                key, address = (abi["local"], row), lo + offset * width
                if transfer["direction"] == "read":
                    local[key] = host.get(address, frozenset())
                else:
                    host[address] = local.get(key, frozenset())
            continue
        if name in row_copies:
            # A block copy does not mix neighboring rows. Snapshot first in case they overlap.
            source = [local.get(key, frozenset()) for key in rows(effect["local_reads"])]
            for key, row in zip(rows(effect["local_writes"]), source, strict=True):
                local[key] = commands_for(row) | {name}
            continue
        reads = (commands_for(local.get(key, frozenset())) for key in rows(effect["local_reads"]))
        commands = frozenset((name,)).union(*reads)
        if name in abi["weight_reads"]:
            key = abi["weight_reads"][name], event["fields"][abi["slot"]]
            if key not in slots:
                raise ValueError(f"no reaching weight write for {name}")
            commands |= slots[key]
        if name in abi["weight_writes"]:
            slots[abi["weight_writes"][name], event["fields"][abi["slot"]]] = commands
        for key in rows(effect["local_writes"]):
            local[key] = commands

    for index, port in enumerate(outputs):
        start, size = port["address"], port["bytes"]
        if not width or start % width or size % width or size <= 0:
            raise ValueError(f"invalid DMA output extent at port {index}")
        for address in range(start, start + size, width):
            if address not in host:
                raise ValueError(f"output {index} has unwritten rows")
            yield index, commands_for(host[address])


def _required_mappings(schedule):
    """Collect the placed producers feeding each returned tensor."""
    sources = {}
    for step in schedule["steps"]:
        inputs = set().union(*(sources.get(value, ()) for value in step["inputs"]))
        if step.get("mapping"):
            inputs.add(step["mapping"])
        for value in step["outputs"]:
            sources[value] = inputs
    return [sources.get(value, set()) for value in schedule["returns"]]


def check_image(program, target, design, *, mappings=(), interlocked=False, ports=None, signature=None,
                program_schedule=None):
    """Check a bounded raw image before simulation, without a compiler-supplied timing proof."""
    from .lifting import lift

    lifted = lift(program, target, budget=100_000, max_events=100_000)
    abi, controller = _check_issue(lifted, target, design, interlocked=interlocked)
    transfers, _ = _dma_schedule(lifted["events"], None, abi, controller)
    if mappings:
        issued = {target.layouts[event["name"]].spec for event in lifted["events"]}
        issued.update(target.layouts[access["name"]].spec for event in lifted["events"]
                      for access in event.get("scalar_accesses_since_previous", ()))
        _check_mappings(design.software, mappings, issued)
    if program_schedule is not None:
        _ports(ports, signature, abi)
        required = _required_mappings(program_schedule)
        outputs = ports["outputs"]
        if not outputs or len(required) != len(outputs):
            raise ValueError("image output ports differ from the placed schedule")
        copies = {mode["id"] for mode in design.isa["instructions"]
                  if len(mode.get("cases", ())) == 1 and _row_copy(mode["cases"][0], abi["local"])}
        row_copies = {name for name, layout in target.layouts.items() if layout.spec in copies}
        for index, commands in set(_output_commands(lifted["events"], transfers, abi, outputs, row_copies=row_copies)):
            visible = {target.layouts[name].spec for name in commands}
            _check_mappings(design.software, required[index], visible)


def bind(lifted, target, directory, *, emitter, compile_input=None):
    """Validate the timed physical schedule, then join dynamic commands by word PC."""
    design = load_design(Path(target.spec["path"]))
    abi, controller = _check_issue(lifted, target, design)
    program = lifted["program"]
    root = Path(directory).resolve(strict=True)
    binary = program["sha256"]
    if (root / "compile.json").exists():
        module, published, buffers, metadata = _oot(root, binary, design, compile_input, abi)
    else:
        if compile_input is not None:
            raise ValueError("a native publication already specifies its own source request")
        module, published, buffers, metadata = _native_graph(root, binary, abi)
    image = load_image(program["path"])
    if image.sha256 != binary or len(image.words) * 4 > abi["capacity"]:
        raise ValueError("image changed after the lift or exceeds IMEM capacity")
    emitter = Path(emitter).resolve(strict=True)
    digest = sha256_file(emitter)
    word_map = _emit(emitter, "--map-json", module)
    physical = _emit(emitter, "--program-json", module)
    if sha256_file(emitter) != digest or (published is not None and published != physical):
        raise ValueError("emitter changed or the published physical program differs from its re-emission")
    rows = _verify_map(word_map, physical, image.words, target, design)
    sites = {site["pc"]: int(site["word"], 16) for site in lifted["sites"]}
    transfers, dma = _dma_schedule(lifted["events"], buffers, abi, controller)
    tensors = {row["event"]: [row["tensor"]] for row in transfers}
    occurrences = []
    for event in lifted["events"]:
        pc = event["pc"]
        if pc not in sites or sites[pc] != image.words[pc] or event["name"] != rows[pc]["instruction"]:
            raise ValueError(f"command differs from word {pc}")
        occurrences.append({"event": event["seq"], "pc": pc, "isa_op": pc,
                            "physical_op": rows[pc]["operation"], "tensors": tensors.get(event["seq"], [])})
    # The binary-only lift has no timing proof. The selected native verifier
    # checks the timing model's issue distances, DMA ordering and resource conflicts.
    ranges = target.spec.get("register_storage", {}).get("scalar_writable", {})
    hidden = {name for name, (lo, hi) in ranges.items() if any(lo <= row.get("csr", -1) <= hi for row in rows)}
    for event in lifted["events"]:
        effect = event["effects"]
        if (effect.get("scope") == "operand_only" and not effect.get("unmodeled_register_files")
                and not any(r["memory"] in hidden for r in effect["local_reads"] + effect["local_writes"])):
            effect["scope"] = "timed_register_operands"
    if buffers:
        program["buffers"] = buffers
    delays = Counter()
    for event in lifted["events"]:
        if event["name"] == abi["delay_instruction"]:
            reason = rows[event["pc"]]["schedule"].get(abi["namespace"] + ".reason", "unspecified")
            delays[reason] += event["fields"]["cycles"]
    return {"scope": "timed_physical_image", **metadata, "binary_sha256": binary,
            "isa_sha256": sha256_bytes(module), "emitter_sha256": digest, "passes": [],
            "physical_program_sha256": canonical_sha256(physical), "word_map_sha256": canonical_sha256(word_map),
            "events": occurrences, "words": rows, "dma": dma, "verified_register_stream": True,
            "timing": {"provider": physical["timing_provider"], "scope": physical["timing_scope"],
                       **_load_timing(design, image.words, rows),
                       "assumptions": physical.get("timing_assumptions", []),
                       "dram_contract": physical.get("input_dram_contract"),
                       "static_control": dict(Counter(row["control"]["kind"] for row in rows)),
                       "static_delay_slots": sum("delay_slot_for" in row for row in rows),
                       "executed_delays": sum(e["name"] == abi["delay_instruction"] for e in lifted["events"]),
                       "executed_explicit_delay_cycles": sum(delays.values()),
                       "explicit_delay_cycles_by_reported_reason": dict(delays)}}
