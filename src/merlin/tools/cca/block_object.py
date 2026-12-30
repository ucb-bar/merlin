"""Bind a published block-scaled graph and physical RoCC program to a lifted ELF.

The physical program is a target-specific command list, with no ISA MLIR
intermediate. Its ABI is bound by the recorded invocation and checked against
the lifted operands, including stack arguments materialized by the caller.
"""

import gzip
import hashlib
import json

from merlin.oot.grading import dispatch_trace

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_file
from merlin.infra.spike_log import commit, register_writes
from merlin.tools.cca.lifting import load_elf
from merlin.tools.cca.block_scaled import analyze as analyze_blocks
from merlin.tools.cca.oracle import ROCC_OPCODES


def _check(ok, reason):
    if not ok:
        raise ValueError(f"linked object: {reason}")


def _transfers(event, effects, writes):
    """Check each traced DMA byte against the lifted ranges, retaining write data."""
    addresses = {"reads": [], "memory": []}
    pos = 0
    while pos < len(effects):
        _check(effects[pos] == "mem" and pos + 1 < len(effects), "unexpected RoCC side effect")
        address = int(effects[pos + 1], 16)
        pos += 2
        if pos == len(effects) or effects[pos] == "mem":
            addresses["reads"].append(address)
        else:
            value = effects[pos]
            pos += 1
            _check(len(value) == 4 and value.startswith("0x") and address not in writes,
                   "non-byte or duplicate DMA write")
            writes[address] = int(value, 16)
            addresses["memory"].append(address)
    for kind, actual in addresses.items():
        ranges = event.get(kind, {}).get("ranges", [] if kind not in event else None)
        _check(ranges is not None and all(a <= b for a, b in ranges)
               and sum(b - a for a, b in ranges) == len(actual)
               and sorted(actual) == [i for a, b in ranges for i in range(a, b)],
               f"event {event['seq']} {kind} disagrees with trace")


def _outputs(writes, buffers, launches, hashes, spec, bindings):
    """Interpret the declared output ABI, including independently observable intermediates."""
    config = spec["dataflow"]["configuration"]
    dim, block = config["mesh_dim"], config["scale_block"]
    layouts = spec["block_object"]["ordered_outputs"]
    summary = {}
    for name, binding in bindings.items():
        buf = buffers[name]
        ref, index = binding["reference"], binding["launch"]
        _check(type(index) is int and 0 <= index < len(launches), "unknown output launch")
        op = launches[index]
        m, n = op["m"], op["n"]
        _check(m % dim == n % dim == n % block == 0, "partial output")
        layout = layouts[buf["layout"]]
        if layout == "physical16":
            count = 2 * m * n
            order = range(count)
        elif layout == "tiled8":
            count = m * n
            order = ((((r // dim) * (n // dim) + c // dim) * dim + r % dim) * dim + c % dim
                     for r in range(m) for c in range(n))
        elif layout == "group_major8":
            count = m * (n // block)
            order = (g * m + r for r in range(m) for g in range(n // block))
        else:
            raise ValueError(f"unverified physical layout for {name}")
        base = buf["address"]
        _check(count == buf["bytes"] and count <= len(writes)
               and all(base + i in writes for i in range(count)), f"missing writes to {name}")
        raw = bytes(writes.pop(base + i) for i in range(count))
        decoded = bytes(raw[i] for i in order)
        _check(len(decoded) == count and sha256_bytes(decoded) == hashes[ref], f"trace differs from {ref}")
        summary[name] = {"bytes": count, "dma_sha256": sha256_bytes(raw), "reference_sha256": hashes[ref]}
    _check(not writes, "unexpected output DMA")
    return summary


def _trace(path, checked, entry, lifted):
    """Replay the recorded call window, including fences omitted from the RoCC oracle."""
    before, after = checked["window"]
    digest = hashlib.sha256()
    regs, events = {0: 0}, []
    writes = {}
    started = ended = at_call = False
    with gzip.open(path, "rb") as stream:
        for raw in stream:
            digest.update(raw)
            if ended or (ins := commit(raw.decode(errors="replace"))) is None:
                continue
            pc, word = ins.pc, ins.word
            if at_call:
                _check(pc == entry, "trace enters another routine")
                at_call = False
            if started and pc == after:
                ended = True
                continue
            if started and word & 0x7f in ROCC_OPCODES:
                _transfers(lifted["events"][len(events)], ins.effects, writes)
                events.append({"pc": pc, "word": word, "rs1": regs[word >> 15 & 31], "rs2": regs[word >> 20 & 31]})
            elif started and word & 0x7f == 0x0f:
                _check(word == 0x0ff0000f, "unexpected trace fence")
                events.append({"pc": pc, "fence": True})
            if pc == before:
                _check(not started and after == pc + (4 if word & 3 == 3 else 2), "invalid call window")
                started = at_call = True
            _check(len(events) <= checked["commands"], "trace exceeds expected command count")
            regs.update(register_writes(ins.effects))
            regs[0] = 0
    _check(ended and digest.hexdigest() == checked["trace_sha256"]
           and events == checked["invocation"]["commands"], "saved trace differs from invocation")
    return writes


def _buffers(rows, arguments, abi):
    buffers = {}
    for i, (row, base) in enumerate(zip(rows, arguments, strict=True)):
        name, size = row["name"], row["minimum_bytes"]
        names = abi["inputs" if row["role"] == "read" else "outputs"]
        _check(name not in buffers and row["position"] == i and row["role"] in ("read", "write")
               and names[row["slot"]] == name
               and type(base) is int and type(size) is int and size > 0 and 0 < base < base + size <= 1 << 64
               and row["alignment_bytes"] > 0 and base % row["alignment_bytes"] == 0
               and all(base + size <= v["address"] or base >= v["address"] + v["bytes"] for v in buffers.values()),
               f"invalid buffer placement for {name}")
        buffers[name] = {"address": base, "bytes": size, "layout": row["layout"], "position": i,
                         "register": f"a{i}" if i < 8 else f"sp+{(i-8)*8}"}
    _check(set(buffers) == set(abi["inputs"].values()) | set(abi["outputs"].values()), "incomplete buffer ABI")
    return buffers


def _resolve(arg, buffers):
    name, shift, mask = arg["buffer"], arg["address_shift"], arg["address_mask"]
    offset, flags = arg["byte_offset"], arg["or_bits"]
    if name is None:
        _check(mask is None and shift == offset == flags == 0 and type(arg["immediate"]) is int,
               "malformed physical immediate")
        return arg["immediate"]
    buf = buffers[name]
    _check(arg["immediate"] is None and 0 <= offset < buf["bytes"] and 0 <= shift < 64, "invalid address operand")
    addr = buf["address"] + offset
    _check((mask is None or addr & mask == addr) and not (addr << shift) & flags, "truncated or overlapping address")
    return (addr << shift) | flags


def _project(lifted, physical, executed, buffers):
    words = {s["pc"]: int(s["word"], 16) for s in lifted["sites"]}
    result = []
    for i, (event, cmd, trace) in enumerate(zip(lifted["events"], physical, executed, strict=True)):
        pc = event["pc"]
        word = words[pc]
        _check(trace["pc"] == pc and event["seq"] == i, f"PC mismatch at event {i}")
        tensors = []
        if cmd["kind"] == "fence":
            _check(word == 0x0ff0000f and trace.get("fence") is True, f"missing fence at event {i}")
        else:
            _check(cmd["kind"] == "command" and cmd["funct"] == word >> 25 and trace["word"] == word,
                   f"command mismatch at event {i}")
            for k in ("rs1", "rs2"):
                _check(_resolve(cmd[k], buffers) == event["operands"][k]["value"] == trace[k],
                       f"physical operand {k} mismatch at event {i}")
                if name := cmd[k]["buffer"]:
                    tensors.append(name)
        result.append({"event": i, "pc": pc, "physical_op": i, "isa_op": None, "tensors": tensors})
    return result


def _ports(doc, event, witness, abi):
    """Bind the selected witness to independently recorded RTL write addresses."""
    tx, = doc["transactions"]
    operands = {key: event["fields"][field] for key, field in abi["port_fields"].items()}
    _check(doc["complete"] is True and tx["operands"] == operands,
           "RTL port observation uses different requantization operands")
    size, base = witness["scale_bytes"], operands["scale_addr"]
    expected = {"codes": range(*witness["scratchpad_rows"]),
                "host_scales": range(base, base + size, abi["host_word_bytes"]),
                "resident_scales": range(0, size, abi["scale_word_bytes"])}
    _check(set(tx["ports"]) == set(expected), "incomplete port recording")
    issued, retired = tx["issued"], tx["reservation_retired"]
    summary, accepted = {}, {}
    for name, addresses in expected.items():
        writes = tx["ports"][name]
        cycles, observed = zip(*writes, strict=True)
        _check(sorted(observed) == list(addresses) and list(cycles) == sorted(set(cycles))
               and issued <= cycles[0] <= cycles[-1] <= retired, f"inconsistent {name} port writes")
        accepted[name] = set(cycles)
        summary[name] = {"first": cycles[0], "last": cycles[-1], "writes": len(writes)}
    return {"scope": "matching operands and address sets only, no ELF identity in port file",
            "issued": issued, "retired": retired, "ports": summary,
            "distinct_write_cycles":len(set.union(*accepted.values())),
            "simultaneous_write_cycles":{f"{a}+{b}":len(x & accepted[b]) for a,x in accepted.items()
                                         for b in accepted if a < b}}


def bind_connected(lifted, target, root, *, max_events):
    """Require one retained FP8/VPU publication and its linked executable."""
    try:
        return _bind(lifted, target, root, max_events)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"linked object: incomplete publication ({error})") from error


def _bind(lifted, target, root, max_events):
    program, status = lifted["program"], lifted["status"]
    _check(program["kind"] == "elf" and program["entry"] == "main" and not program.get("buffers")
           and status["reason"] == "returned from the entry" and not status["assumptions"]
           and not status["external_calls"] and set(status["skipped_calls"]) <= {"printf"}
           and not status["truncated"] and 0 < len(lifted["events"]) <= max_events
           and target.spec == lifted["target"]["spec"] and target.effect_identity == lifted["target"]["effect_identity"],
           "requires a complete unassumed lift from main with the selected binding")
    directory = root / "object"
    compiled = json.loads((directory / "compile_manifest.json").read_text())
    obj = json.loads((directory / "object_manifest.json").read_text())
    physical = json.loads((directory / "physical_program.json").read_text())
    abi = json.loads((root / "abi.json").read_text())
    checked = json.loads((root / "checked-commands.json").read_text())
    results = json.loads((root / "result.json").read_text())
    contract = target.spec["block_object"]
    prefix = contract["namespace"]
    profile_path, = (path for path in (root.parent / "profiles").glob("*.json")
                     if sha256_file(path) == checked["profile_sha256"])
    profile = json.loads(profile_path.read_text())
    call = checked["invocation"]
    _check(compiled["schema"] == prefix + ".compiler_object_dispatch.v1"
           and abi["schema"] == prefix + ".resident_vpu_buffer_map.v1"
           and results["schema"] == prefix + ".current_connected_scale_layout_check.v1"
           and physical["schema"] == prefix + ".resident_vpu_physical.v1"
           and obj["schema"] == prefix + ".resident_vpu_linkable_object.v1"
           and obj["defined_symbol"] == call["symbol"] and checked["matched"] is True
           and checked["commands"] == len(lifted["events"])
           and checked["fences"] == sum(e["name"] == "fence" for e in lifted["events"]),
           "unexpected publication or incomplete invocation")
    object_path, = directory.glob("*.o")
    source = sha256_file(root / "connected.mlir")
    _check(sha256_file(directory / "object_manifest.json") == compiled["object_manifest_sha256"]
           and sha256_file(object_path) == compiled["object_sha256"] == obj["object_sha256"]
           == results["object_sha256"]
           and sha256_file(directory / "physical_program.json") == compiled["physical_program_sha256"]
           == obj["physical_program_sha256"]
           and sha256_file(root / "abi.json") == obj["abi_json_sha256"]
           and source == compiled["bound_mlir_sha256"] == obj["bound_mlir_sha256"] == checked["source_sha256"],
           "compiler products differ from manifest")
    _check(sha256_file(profile_path) == checked["profile_sha256"]
           and canonical_sha256(profile, trailing_newline=True) == physical["profile_sha256"]
           == compiled["profile_sha256"] == obj["profile_sha256"] == results["rtl_sha256"]
           and profile["resources"][contract["layout"]] == obj[contract["layout"]]
           and obj[contract["layout"]]["physical_axes"] == contract["scale_axes"]
           and obj["rtl_revision"] == profile["source"][contract["revision_field"]],
           "profile or scale layout mismatch")
    model = target.spec["dataflow"]["model_limits"][contract["model"]]
    pins = {key: model[key] for key in ("spike_sha256", "extension_sha256", "params_sha256")}
    check = results["checks"]["declared-layout"]
    _check(check["elf_sha256"] == program["sha256"] == checked["elf_sha256"]
           and check["passes"] is True and (root / "declared-layout.log").read_text().splitlines() == check["output"]
           and all(checked.get(key) == results.get(key) == value for key, value in pins.items()),
           "functional receipt differs from selected executable or model")
    elf = load_elf(root / "declared-layout.elf")
    _check(elf.sha256 == program["sha256"], "published ELF differs from lift")
    outputs = results["observed_outputs"]
    _check(set(outputs) == set(abi["outputs"].values()), "incomplete output bindings")
    references = {row["reference"] for row in outputs.values()}
    inputs = set(abi["inputs"].values())
    _check(not inputs.intersection(references) and set(results["input_and_golden_sha256"]) == inputs | references,
           "incomplete inputs or references")
    for name, digest in results["input_and_golden_sha256"].items():
        _check(name.isidentifier(), "expected a named tensor")
        data = (root / f"{name}.bin").read_bytes()
        start = elf.symbols[name]
        _check(data and sha256_bytes(data) == digest and any(
            base <= start and image[start-base:start-base+len(data)] == data for base, image, _ in elf.segments
        ), f"input or reference mismatch for {name}")
    buffers = _buffers(obj["buffer_abi"], call["arguments"], abi)
    _check(all(elf.symbols[name] == buf["address"] for name, buf in buffers.items()),
           "invocation disagrees with linked ABI addresses")
    events = _project(lifted, physical["commands"], call["commands"], buffers)
    writes = _trace(root / "commit.log.gz", checked, elf.symbols[call["symbol"]], lifted)
    graph = analyze_blocks(lifted)
    _check(graph["coverage"] == "declared_path" and graph["launches"]
           and [graph["launches"][-1][key] for key in "mnk"] == physical["shape_mnk"]
           == obj["shape_mnk"] == results["shape_mnk"], "unresolved connected scratchpad graph")
    ports = root / "rtl-ports.json"
    observations = json.loads(ports.read_text())
    transactions = observations["transactions"]
    witnesses = [w for w in graph["witnesses"] if w["kind"] == "resident_requantization"]
    _check(witnesses and len(witnesses) == len(transactions), "missing resident edge or port transaction")
    projections = [_ports(dict(observations, transactions=[tx]), lifted["events"][w["producer"]], w, contract)
                   for tx, w in zip(transactions, witnesses, strict=True)]
    outputs = _outputs(writes, buffers, graph["launches"], results["input_and_golden_sha256"], target.spec, outputs)
    sites = {name: value for name, value in obj.items() if name.endswith("_site")}
    _check(all(physical[key] == value for key, value in sites.items()), "inconsistent sites")
    program["buffers"] = buffers
    return {"scope": "connected physical command replay against linked caller and saved Spike trace",
            "routine": call["symbol"], "dispatch": {"function": call["symbol"], "mapping": compiled["lowering_family"],
                                                   "sites": list(sites.values())},
            "contract": {"operation": "native_graph", "request_sha256": source},
            "binary_sha256": program["sha256"], "commands_sha256": compiled["physical_program_sha256"],
            "compile_record_sha256": sha256_file(directory / "compile_manifest.json"),
            "schedule_receipt_sha256": sha256_file(root / "checked-commands.json"),
            "trace_sha256": checked["trace_sha256"], "profile_sha256": compiled["profile_sha256"],
            "functional_receipt_sha256": sha256_file(root / "result.json"),
            "functional_model": pins, "trace_outputs": outputs,
            "rtl_port_projections": projections, "port_receipt_sha256": sha256_file(ports),
            "events": events, "passes": []}


def _rewrite_reload(commands, witness, design, spec):
    """Allow only the spec's resident bit, scale load and its completion fence to differ."""
    ins = {x["id"]: x for x in design.isa["instructions"]}
    producer = witness["producer"]
    offset = witness["reload"]
    _check(offset == producer + 2 and commands[producer + 1]["kind"] == "fence", "producer completion")
    def instruction(action):
        name, = (name for name, row in spec["dataflow"]["protocol"]["commands"].items()
                 if row.get("action") == action)
        return ins[spec["names"].get(name, name)]

    regs = instruction("requantize")["payloads"][0]["registers"]
    flag, = (f for reg in regs if reg["register"] == "rs1" for f in reg["fields"] if f["name"] == "resident")
    operand = commands[producer]["rs1"]
    bit = 1 << flag["offset"]
    _check(flag["width"] == 1 and operand["or_bits"] & bit, "resident producer in the publication")
    operand["or_bits"] &= ~bit
    commands[offset:offset] = [
        {"kind": "command", "funct": instruction("scales")["match"] >> 25,
         "rs1": operand | {"address_shift": 0, "or_bits": 0},
         "rs2": commands[producer]["rs2"] | {"immediate": witness["scale_bytes"]}},
        {"kind": "fence"},
    ]


def _window(lines, entry):
    last = None
    for line in lines:
        ins = commit(line)
        if ins is None:
            continue
        if ins.pc == entry and last is not None:
            return last.pc, last.pc + (4 if last.word & 3 == 3 else 2)
        last = ins
    raise ValueError("missing object call")


def verify_arm(arm, root, design, expected, lifted, graph):
    """Bind an already checked edge to the compiler ABI and an independent execution trace."""
    elf_path, trace = arm / "pair.elf", arm / "commit.log.gz"
    witness, = graph["witnesses"]
    elf = load_elf(elf_path)
    _check(elf.sha256 == lifted["program"]["sha256"], "unchanged ELF")
    hashes = json.loads((root / "result.json").read_bytes())["input_and_golden_sha256"]
    for name, digest in hashes.items():
        data = (root / f"{name}.bin").read_bytes()
        start = elf.symbols[name]
        _check(data and sha256_bytes(data) == digest and any(
            base <= start and image[start-base:start-base+len(data)] == data for base, image, _ in elf.segments
        ), f"published input or reference {name}")
    obj = json.loads((root / "object/object_manifest.json").read_bytes())
    rows, symbol = obj["buffer_abi"], obj["defined_symbol"]
    abi = json.loads((root / "abi.json").read_bytes())
    raw = gzip.decompress(trace.read_bytes())
    _check(sha256_bytes(raw) == expected, "the pinned uncompressed trace")
    lines = raw.decode(errors="replace").splitlines()
    entry = elf.symbols[symbol]
    begin, end = _window(lines, entry)
    (_, args, events), = dispatch_trace._calls(lines, begin, end, {entry: symbol}, {symbol: len(rows)})
    buffers = _buffers(rows, args, abi)
    _check(all(elf.symbols[k] == buf["address"] for k, buf in buffers.items()), "linked ABI addresses")
    commands = [dict(pc=pc, word=w, rs1=a, rs2=b) if w is not None else dict(pc=pc, fence=True)
                for pc, w, a, b in events]
    checked = dict(window=[begin, end], commands=len(events), trace_sha256=expected, invocation=dict(commands=commands))
    writes = _trace(trace, checked, entry, lifted)
    physical = json.loads((root / "object/physical_program.json").read_bytes())["commands"]
    if "reload" in witness:
        _rewrite_reload(physical, witness, design, lifted["target"]["spec"])
    _project(lifted, physical, commands, buffers)
    outputs = _outputs(writes, buffers, graph["launches"], hashes,
                       lifted["target"]["spec"], json.loads((root / "result.json").read_bytes())["observed_outputs"])
    return dict(commands=len(commands), outputs=outputs)
