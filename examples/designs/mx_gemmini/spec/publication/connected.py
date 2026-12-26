"""Bind a published connected MX graph and physical RoCC program to a lifted ELF.

The physical program is a target-specific command list, with no ISA MLIR
intermediate. Its ABI is bound by the recorded invocation and checked against
the lifted operands, including stack arguments materialized by the caller.
"""

import gzip
import hashlib
import json

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_file
from merlin.infra.spike_log import commit, register_writes
from merlin.tools.cca.lifting import load_elf
from merlin.tools.cca.block_scaled import analyze as analyze_mx
from merlin.tools.cca.oracle import ROCC_OPCODES


def _check(ok, reason):
    if not ok:
        raise ValueError(f"MX connected binding: {reason}")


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


def _outputs(writes, buffers, launches, hashes, config):
    """Undo the resident pair's physical output layouts before comparing pinned goldens."""
    dim, block = config["mesh_dim"], config["scale_block"]
    summary = {}

    def verify(key, layout, ref, count, indices):
        buf = buffers[key]
        base = buf["address"]
        _check(buf["layout"] == layout and count == buf["bytes"], f"invalid output layout for {key}")
        _check(count <= len(writes) and all(base + i in writes for i in range(count)), f"missing writes to {key}")
        raw = bytes(writes.pop(base + i) for i in range(count))
        decoded = bytes(raw[i] for i in indices)
        _check(len(decoded) == count and sha256_bytes(decoded) == hashes[ref], f"trace differs from {ref}")
        summary[key] = {"bytes": count, "dma_sha256": sha256_bytes(raw), "reference_sha256": hashes[ref]}

    size = 2 * launches[0]["m"] * launches[0]["n"]
    verify("c1_bf16_observed", "output_tile_major_bf16", "c1_bf16", size, range(size))
    for label, op in zip(("c1", "c2"), launches, strict=True):
        m, n = op["m"], op["n"]
        _check(m % dim == n % dim == n % block == 0, "partial output")
        # Codes are [row tile, column tile, row, column]. Scales are [group, row].
        tiles = ((((r // dim) * (n // dim) + c // dim) * dim + r % dim) * dim + c % dim
                 for r in range(m) for c in range(n))
        verify(label + "_tiled", "tile_major_fp8", label + "_codes_ref", m * n, tiles)
        verify(label + "_scales", "group_major_e8m0_scales", label + "_scales_ref", m * (n // block),
               (g * m + r for r in range(m) for g in range(n // block)))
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


def _ports(doc, event, witness):
    """Check the observed write sets and ordering. The port file has no ELF digest."""
    tx, = doc["transactions"]
    f = event["fields"]
    _check(doc["complete"] is True and tx["operands"] == {
        "src": f["src"], "dst": f["dst"], "m": f["m"], "n": f["n"], "scale_addr": f["scale_dram"],
    }, "RTL port observation uses different requantization operands")
    size, base = witness["scale_bytes"], f["scale_dram"]
    expected = {"codes": range(*witness["scratchpad_rows"]), "host_scales": range(base, base + size, 32),
                "resident_scales": range(0, size, 8)}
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
        raise ValueError(f"MX connected binding: incomplete publication ({error})") from error


def _bind(lifted, target, root, max_events):
    program, status = lifted["program"], lifted["status"]
    _check(program["kind"] == "elf" and program["entry"] == "main" and not program.get("buffers")
           and status["reason"] == "returned from the entry" and not status["assumptions"]
           and not status["external_calls"] and set(status["skipped_calls"]) <= {"printf"}
           and not status["truncated"] and 0 < len(lifted["events"]) <= max_events
           and target.spec == lifted["target"]["spec"] and target.effect_identity == lifted["target"]["effect_identity"],
           "requires a complete unassumed lift from main with the selected MX binding")
    directory = root / "object"
    compiled = json.loads((directory / "compile_manifest.json").read_text())
    obj = json.loads((directory / "object_manifest.json").read_text())
    physical = json.loads((directory / "physical_program.json").read_text())
    abi = json.loads((root / "abi.json").read_text())
    checked = json.loads((root / "checked-commands.json").read_text())
    results = json.loads((root / "result.json").read_text())
    profile_path = root.parent / "profiles" / "MxFp4E3M2E4M3VpuGemminiRocketConfig.json"
    profile = json.loads(profile_path.read_text())
    call = checked["invocation"]
    _check(compiled["schema"] == "mx_gemmini.compiler_object_dispatch.v1"
           and abi["schema"] == "mx_gemmini.resident_vpu_buffer_map.v1"
           and results["schema"] == "mx_gemmini.current_connected_scale_layout_check.v1"
           and compiled["lowering_family"] == "resident_vpu_pair"
           and physical["schema"] == "mx_gemmini.resident_vpu_physical.v1"
           and obj["schema"] == "mx_gemmini.resident_vpu_linkable_object.v1"
           and obj["defined_symbol"] == call["symbol"] and checked["matched"] is True
           and checked["commands"] == len(lifted["events"])
           and checked["fences"] == sum(e["name"] == "fence" for e in lifted["events"]),
           "unexpected publication or incomplete invocation")
    source = sha256_file(root / "connected.mlir")
    _check(sha256_file(directory / "object_manifest.json") == compiled["object_manifest_sha256"]
           and sha256_file(directory / "mx_issue.o") == compiled["object_sha256"] == obj["object_sha256"]
           == results["object_sha256"]
           and sha256_file(directory / "physical_program.json") == compiled["physical_program_sha256"]
           == obj["physical_program_sha256"]
           and sha256_file(root / "abi.json") == obj["abi_json_sha256"]
           and source == compiled["bound_mlir_sha256"] == obj["bound_mlir_sha256"] == checked["source_sha256"],
           "compiler products differ from manifest")
    _check(sha256_file(profile_path) == checked["profile_sha256"]
           and canonical_sha256(profile, trailing_newline=True) == physical["profile_sha256"]
           == compiled["profile_sha256"] == obj["profile_sha256"] == results["rtl_sha256"]
           and profile["resources"]["requant_scale_layout"] == obj["requant_scale_layout"]
           and obj["requant_scale_layout"]["physical_axes"] == ["column_group", "row"]
           and obj["rtl_revision"] == profile["source"]["gemmini_revision"],
           "profile or scale layout mismatch")
    model = target.spec["dataflow"]["model_limits"]["spike-mx"]
    pins = {key: model[key] for key in ("spike_sha256", "extension_sha256", "params_sha256")}
    check = results["checks"]["declared-layout"]
    _check(check["elf_sha256"] == program["sha256"] == checked["elf_sha256"]
           and check["passes"] is True and (root / "declared-layout.log").read_text().splitlines() == check["output"]
           and all(checked.get(key) == results.get(key) == value for key, value in pins.items()),
           "functional receipt differs from selected executable or model")
    elf = load_elf(root / "declared-layout.elf")
    _check(elf.sha256 == program["sha256"], "published ELF differs from lift")
    references = {"c1_bf16", "c1_codes_ref", "c1_scales_ref", "c2_codes_ref", "c2_scales_ref"}
    _check(set(results["input_and_golden_sha256"]) == set(abi["inputs"].values()) | references,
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
    graph = analyze_mx(lifted)
    _check(graph["coverage"] == "declared_path" and len(graph["launches"]) == 2
           and [graph["launches"][1][key] for key in "mnk"] == physical["shape_mnk"]
           == obj["shape_mnk"] == results["shape_mnk"], "unresolved connected scratchpad graph")
    witness, = graph["witnesses"]
    producer = lifted["events"][witness["producer"]]
    _check(witness["kind"] == "resident_requantization" and producer["name"] == "SPAD_REQUANT",
           "no resident requantization edge")
    ports = root / "rtl-ports.json"
    projection = _ports(json.loads(ports.read_text()), producer, witness)
    outputs = _outputs(writes, buffers, graph["launches"], results["input_and_golden_sha256"],
                       target.spec["dataflow"]["configuration"])
    program["buffers"] = buffers
    return {"scope": "connected physical command replay against linked caller and saved Spike trace",
            "routine": call["symbol"], "dispatch": {"function": call["symbol"], "mapping": compiled["lowering_family"],
                                                   "sites": [obj["first_site"], obj["second_site"]]},
            "contract": {"operation": "native_graph", "request_sha256": source},
            "binary_sha256": program["sha256"], "commands_sha256": compiled["physical_program_sha256"],
            "compile_record_sha256": sha256_file(directory / "compile_manifest.json"),
            "schedule_receipt_sha256": sha256_file(root / "checked-commands.json"),
            "trace_sha256": checked["trace_sha256"], "profile_sha256": compiled["profile_sha256"],
            "functional_receipt_sha256": sha256_file(root / "result.json"),
            "functional_model": pins, "trace_outputs": outputs,
            "rtl_port_projection": projection | {"receipt_sha256": sha256_file(ports)},
            "events": events, "passes": []}
