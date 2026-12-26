"""Join a word-addressed Atlas lift to a reverified native physical stream.

The external tool is explicitly selected by the caller. No executable path from
a compile receipt is trusted. The lift is always of the exact image bytes.
"""

import itertools
import json
import struct
import subprocess
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

from merlin.common.digest import canonical_sha256, is_sha256, sha256_bytes, sha256_file
from merlin.contracts import isa, load_design
from merlin.tools.cca import riscv
from merlin.tools.cca.lifting import Program


def load_image(path):
    """Read raw little-endian instructions without a hex-text round trip."""
    path = Path(path)
    data = path.read_bytes()
    if not data or len(data) % 4:
        raise ValueError("a raw-le32 image requires nonempty whole instruction words")
    return Program(str(path), sha256_bytes(data), "words", [], {}, [word for word, in struct.iter_unpack("<I", data)])


def _bytes(root, name):
    path = (root / name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{name!r} is outside the compile directory")
    return path.read_bytes()


def _disjoint(buffers):
    bounds = sorted((v["address"], v["address"] + v["bytes"]) for v in buffers.values())
    if any(left[1] > right[0] for left, right in itertools.pairwise(bounds)):
        raise ValueError("Atlas buffer attribution requires disjoint host ranges")


def _native_graph(root, binary, revision):
    """Check the published graph, native execution plan and typed external addresses."""
    from merlin.compiler.semantic.model import KernelRequest

    raw = _bytes(root, "manifest.json")
    manifest = json.loads(raw)
    artifacts = manifest["stage_artifacts"]
    if (manifest["schema"] != "atlas.native_resident_graph_compilation.v1"
            or manifest["artifact_kind"] != "program" or manifest["engine"] != "merlin_native"
            or not manifest["target_identity"].startswith(f"atlas-rtl-{revision}:")
            or manifest["binary_sha256"] != binary or artifacts["program.bin"] != binary
            or sha256_bytes(_bytes(root, "program.bin")) != binary
            or manifest["execution_plan_sha256"] != artifacts["execution_plan.json"]):
        raise ValueError("the native Atlas compile manifest differs from the image or target")

    def stage(name):
        payload = _bytes(root, name)
        if sha256_bytes(payload) != artifacts[name]:
            raise ValueError(f"Atlas {name} differs from the published stage")
        return payload

    physical = json.loads(stage("physical-program.json"))
    plan = json.loads(stage("execution_plan.json"))
    source = json.loads(_bytes(root, "source-request.json"))
    if (plan["schema"] != "atlas.resident_graph_execution_plan.v1" or plan["launches_per_invocation"] != 1
            or canonical_sha256(source) != manifest["request_digest"]
            or source["target_identity"] != manifest["target_identity"]):
        raise ValueError("Atlas request or single-launch execution plan differs from the manifest")
    # Legacy v2 kernels stored input order in the physical plan.
    if source["schema"] == "merlin.semantic_kernel.v2":
        if source.keys() & {"input_order", "physical_extents", "boundary_layouts", "output_layouts"}:
            raise ValueError("ambiguous legacy Atlas request layout")
        source = dict(source, schema="merlin.semantic_kernel", input_order=[r["node"] for r in plan["inputs"]],
                      physical_extents={}, boundary_layouts={}, output_layouts=[])
    request = KernelRequest.from_record(source)
    if ([row["node"] for row in plan["inputs"]] != [key for key, _ in request.input_storages]
            or [row["node"] for row in plan["outputs"]] != list(request.outputs)):
        raise ValueError("Atlas source and plan disagree on ordered ports")
    buffers = {}
    for row in plan["buffers"]:
        name, address, size = row["node"], row["address"], row["bytes"]
        tensor = request.node(name).type
        width = {"fp8_e4m3": 1, "bf16": 2}.get(tensor.dtype)
        if (name in buffers or width is None or type(size) is not int or size != prod(tensor.shape) * width
                or type(address) is not int or address < 0 or address + size > 1 << 64):
            raise ValueError(f"Atlas plan has unsupported or inconsistent storage for {name}")
        buffers[name] = {"address": address, "bytes": size}
    _disjoint(buffers)
    for port in plan["inputs"] + plan["outputs"]:
        name = port["node"]
        if (port["type"] != request.node(name).type.record()
                or buffers.get(name) != {"address": port["address"], "bytes": port["bytes"]}):
            raise ValueError(f"Atlas typed port {name} differs from the physical plan")
    return stage("atlas-machine.mlir"), physical, buffers, {
        "compile_record_sha256": sha256_bytes(raw), "request_sha256": manifest["request_digest"],
        "contract": {"operation": "native_graph", "request_sha256": request.digest()},
        "execution_plan_sha256": manifest["execution_plan_sha256"],
        "publication_scope": manifest["qualification_scope"], "published_emitter_sha256": manifest["atlas_emit_sha256"],
        "declared_pipeline": plan["lowering_pipeline"], "graph_nodes": [node.record() for node in request.nodes],
        "routine": "program.bin", "dispatch": {"function": "program.bin", "mapping": "native_graph"},
    }


def _oot(root, binary, design, compile_input):
    from merlin.runtime import device_image

    receipt = root / "compile.json"
    if not receipt.resolve(strict=True).is_relative_to(root):
        raise ValueError("Atlas receipt is outside the compile directory")
    image = device_image.load_image(receipt, design)
    record = image.record
    if record["device_image"]["format"] != "raw-le32" or sha256_bytes(image.code) != binary:
        raise ValueError("Atlas image differs from the OOT compile receipt")
    source = _bytes(root, "input.mlir") if compile_input is None else Path(compile_input).read_bytes()
    entry = device_image._verified_entry(source, design)
    device_image._check_source(image, source, entry)
    stage, = (row["ir"] for row in record["stages"] if row["level"] == "isa")
    routine = entry.sym_name.data
    buffers = {}
    if image.abi.get("schema") != "atlas.oot.tile-abi.v1":
        raise ValueError("expected the physical Atlas tile ABI")
    for side, types in [("inputs", entry.function_type.inputs), ("outputs", entry.function_type.outputs)]:
        for index, (port, tensor) in enumerate(zip(image.abi[side], types, strict=True)):
            layouts = {"f8E4M3FN": ("fp8_e4m3fn", "row_major", 1), "bf16": ("bf16", "bf16_column_halves", 2)}
            dtype, layout, width = layouts[str(tensor.get_element_type())]
            size = prod(tensor.get_shape()) * width
            address = port["address"]
            if ((port["dtype"], port["layout"], port["bytes"], port["index"]) != (dtype, layout, size, index)
                    or type(address) is not int or address < 0 or address + size > 1 << 64):
                raise ValueError(f"Atlas {side} port {index} differs from the placed ABI")
            buffers[f"{side}[{index}]"] = {"address": address, "bytes": size, "layout": layout, "dtype": dtype}
    _disjoint(buffers)
    return _bytes(root, stage), None, buffers, {
        "compile_record_sha256": image.compile_sha256, "placed_sha256": record["input_sha256"],
        "abi_sha256": record["device_image"]["abi_sha256"], "routine": routine,
        "dispatch": {"function": routine, "mapping": record.get("mapping", record.get("mappings"))},
        "declared_passes": record["passes"],
    }


def _emit(emitter, option, module):
    result = subprocess.run([emitter, option, "-"], input=module, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"atlas-emit {option} refused the schedule: {result.stderr.decode(errors='replace')[:1500]}")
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
    count = len(words)
    if (word_map.get("schema") != "atlas.machine_word_map.v1" or word_map.get("word_count") != count
            or physical.get("schema") != "atlas.physical_program.v1" or physical.get("word_count") != count
            or physical.get("pc_unit") != "instruction_word" or physical.get("word_endianness") != "little"
            or physical.get("entry_word_index") != 0 or physical.get("timing_state") != "timed"
            or not physical.get("timing_provider")
            or physical.get("selected_rtl_revision") != design.configuration["constants"]["REVISION"]
            or len(word_map["operations"]) != count or len(physical["instructions"]) != count):
        raise ValueError("Atlas map or timed program does not cover the selected image and RTL revision")
    rows, slot = [], None
    for pc, (word, source, op) in enumerate(zip(words, word_map["operations"], physical["instructions"], strict=True)):
        name, fields = isa.decode(design.isa["instructions"], word)
        command = target.classify(word)
        if (command is None or target.layouts[command.name].spec != name
                or source["word_index"] != pc or source["byte_offset"] != pc * 4 or op["word_index"] != pc
                or source["word_hex"] != f"{word:08x}" or op["word_hex"] != source["word_hex"]
                or op["word_u32"] != word or op["operation"] != source["operation"]):
            raise ValueError(f"Atlas native word map, spec or RTL decoding differs at word {pc}")
        control = _control(pc, word, target.machine)
        direct = control.get("target_word_index")
        if (control != op["control"] or direct != source.get("direct_target_word_index")
                or direct is not None and not 0 <= direct < count
                or slot != op.get("delay_slot_for_word_index") or slot != source.get("delay_slot_for_word_index")
                or slot is not None and control["kind"] != "sequential"):
            raise ValueError(f"Atlas branch or delay slot differs at word {pc}")
        cycles = fields.get("cycles") if name == "DELAY" else None
        if (cycles != op.get("explicit_delay_cycles") or cycles != source.get("explicit_stall_cycles")
                or (op["operation"] == "atlas.delay") != (cycles is not None)):
            raise ValueError(f"Atlas explicit delay differs at word {pc}")
        rows.append({"pc": pc, "instruction": command.name, "operation": op["operation"], "control": control,
                     **({"delay_slot_for": slot} if slot is not None else {}),
                     **({"csr": fields["csr"]} if "csr" in fields else {}),
                     **({"explicit_delay_cycles": cycles} if cycles is not None else {}),
                     **({"source_name": source["source_name"]} if "source_name" in source else {}),
                     "schedule": {k: v for k, v in op["fields"].items() if k.startswith("atlas.")}})
        slot = pc if "delay_slot_word_index" in control else None
    if slot is not None:
        raise ValueError("Atlas program ends before the last control-transfer delay slot")
    return rows


def _dma_schedule(events, buffers):
    """Bind each transfer to a host interval, a physical VMEM range and its channel wait."""
    transfers, pending, logical = [], {}, []
    for event in events:
        name, pc = event["name"], event["pc"]
        if name == "DMA_WAIT_ANY":
            channel = event["fields"]["channel"]
            if channel not in pending:
                raise ValueError(f"unmatched Atlas DMA wait at word {pc}")
            pending.pop(channel)["wait"] = event["seq"]
        if name not in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            continue
        read = name == "DMA_LOAD_ANY"
        channel = event["fields"]["channel"]
        access = event.get("reads") if read else event["effects"].get("host_writes")
        if (not access or len(access.get("ranges", [])) != 1 or access.get("relative_to") or channel in pending):
            raise ValueError(f"unresolved or overlapping Atlas DMA at word {pc}")
        lo, hi = access["ranges"][0]
        matches = [k for k, v in buffers.items() if v["address"] <= lo < hi <= v["address"] + v["bytes"]]
        if len(matches) != 1:
            raise ValueError(f"Atlas DMA at word {pc} escapes the declared buffers")
        tensor, = matches
        address = buffers[tensor]["address"]
        interval = (name, tensor, lo - address, hi - address)
        local, = event["effects"]["local_writes" if read else "local_reads"]
        if local["memory"] != "vmem" or (local["rows"][1] - local["rows"][0]) * local["columns"] != hi - lo:
            raise ValueError(f"Atlas DMA at word {pc} differs from the local footprint")
        pending[channel] = {"event": event["seq"], "pc": pc, "tensor": tensor, "command": name,
                            "bytes": list(interval[2:]), "channel": channel, "vmem_rows": local["rows"]}
        transfers.append(pending[channel])
        logical.append(interval)
    if pending:
        raise ValueError("Atlas image halts with pending DMA channels")
    return transfers, {"requests": len(logical), "prefix": transfers[:8],
                       "multiset_sha256": canonical_sha256(sorted(logical)), "order_sha256": canonical_sha256(logical)}


def bind(lifted, target, directory, *, emitter, compile_input=None):
    """Validate the timed physical schedule, then join dynamic commands by word PC."""
    program, status = lifted["program"], lifted["status"]
    if (program["kind"] != "words" or program["entry"] != 0 or program.get("buffers") or program["registers"]
            or status["reason"] != "ecall" or status["truncated"] or status["assumptions"]
            or status["commands"] != len(lifted["events"]) or not lifted["events"]):
        raise ValueError("Atlas binding requires a complete unassumed raw image lift from reset through ECALL")
    if (not target.spec or target.spec["target"] != "atlas" or not target.effect_identity
            or target.machine.pc_unit != "word" or target.machine.delay_slots != 1 or not target.machine.reset_zero):
        raise ValueError("expected an Atlas spec and RTL binding with reset and one delay slot")
    design = load_design(Path(target.spec["path"]))
    if design.sha256 != target.spec["sha256"]:
        raise ValueError("Atlas design changed after the lift")
    root = Path(directory).resolve(strict=True)
    binary = program["sha256"]
    if (root / "compile.json").exists():
        module, published, buffers, metadata = _oot(root, binary, design, compile_input)
    else:
        if compile_input is not None:
            raise ValueError("a native Atlas publication already specifies its own source request")
        module, published, buffers, metadata = _native_graph(root, binary, design.configuration["constants"]["REVISION"])
    image = load_image(program["path"])
    if image.sha256 != binary or len(image.words) * 4 > design.configuration["constants"]["IMEM_BYTES"]:
        raise ValueError("Atlas image changed after the lift or exceeds IMEM capacity")
    emitter = Path(emitter).resolve(strict=True)
    digest = sha256_file(emitter)
    word_map = _emit(emitter, "--map-json", module)
    physical = _emit(emitter, "--program-json", module)
    if sha256_file(emitter) != digest or (published is not None and published != physical):
        raise ValueError("Atlas emitter changed or the published physical program differs from its re-emission")
    rows = _verify_map(word_map, physical, image.words, target, design)
    sites = {site["pc"]: int(site["word"], 16) for site in lifted["sites"]}
    transfers, dma = _dma_schedule(lifted["events"], buffers)
    tensors = {row["event"]: [row["tensor"]] for row in transfers}
    occurrences = []
    for event in lifted["events"]:
        pc = event["pc"]
        if pc not in sites or sites[pc] != image.words[pc] or event["name"] != rows[pc]["instruction"]:
            raise ValueError(f"Atlas command differs from word {pc}")
        occurrences.append({"event": event["seq"], "pc": pc, "isa_op": pc,
                            "physical_op": rows[pc]["operation"], "tensors": tensors.get(event["seq"], [])})
    # The binary-only lift has no timing proof. The selected native verifier
    # checks the timing model's issue distances, DMA ordering and resource conflicts.
    scale_csr = any(0x860 <= row.get("csr", -1) <= 0x87F for row in rows)
    for event in lifted["events"]:
        effect = event["effects"]
        if (effect.get("scope") == "operand_only" and not effect.get("unmodeled_register_files")
                and not (scale_csr and any(r["memory"] == "scale_registers"
                                           for r in effect["local_reads"] + effect["local_writes"]))):
            effect["scope"] = "atlas_timed_register_operands"
    if buffers:
        program["buffers"] = buffers
    delays = Counter()
    for event in lifted["events"]:
        if event["name"] == "DELAY":
            reason = rows[event["pc"]]["schedule"].get("atlas.reason", "unspecified")
            delays[reason] += event["fields"]["cycles"]
    return {"scope": "atlas_timed_physical_image", **metadata, "binary_sha256": binary,
            "isa_sha256": sha256_bytes(module), "emitter_sha256": digest, "passes": [],
            "physical_program_sha256": canonical_sha256(physical), "word_map_sha256": canonical_sha256(word_map),
            "events": occurrences, "words": rows, "dma": dma,
            "timing": {"provider": physical["timing_provider"], "scope": physical["timing_scope"],
                       "assumptions": physical.get("timing_assumptions", []),
                       "dram_contract": physical.get("input_dram_contract"),
                       "static_control": dict(Counter(row["control"]["kind"] for row in rows)),
                       "static_delay_slots": sum("delay_slot_for" in row for row in rows),
                       "executed_delays": sum(e["name"] == "DELAY" for e in lifted["events"]),
                       "executed_explicit_delay_cycles": sum(delays.values()),
                       "explicit_delay_cycles_by_reported_reason": dict(delays)}}


def register_dependencies(lifted):
    """Track architectural reaching writes and exposed reader hazards on one path.

    A push and a multiply can name the same slot even if the former is
    still in flight. Report this as an issue-order dependence, separately
    from whether the native timing provider admitted the schedule.
    """
    compiler = lifted.get("compiler", {})
    checked = compiler.get("scope") == "atlas_timed_physical_image"
    # A scalar CSR write can change a scale without issuing a command. Only
    # include scales when the full physical stream rules out such a write.
    include_scales = checked and not any(0x860 <= row.get("csr", -1) <= 0x87F for row in compiler["words"])
    writers, readers = {}, {}
    evidence = defaultdict(list)
    counts = Counter()
    gaps = Counter()
    bypasses = []

    def keys(region):
        memory = region["memory"]
        if memory == "vmem" or memory == "scale_registers" and not include_scales:
            return ()
        return [(memory, i) for i in range(*region["rows"])]

    for event in lifted["events"]:
        seq = event["seq"]
        effect = event.get("effects", {})
        if not effect or effect.get("unknown"):
            writers.clear()
            readers.clear()
            gaps["opaque_commands"] += 1
            continue
        gaps.update(effect.get("unmodeled_register_files", []))
        for region in effect["local_reads"]:
            rows = keys(region)
            if not rows:
                continue
            sources = {writers.get(key) for key in rows}
            if None in sources:
                gaps["unresolved_register_reads"] += 1
            else:
                memory = region["memory"]
                counts[memory] += 1
                if len(evidence[memory]) < 6:
                    evidence[memory].append({"producers": sorted(sources), "consumer": seq, "rows": region["rows"]})
            for key in rows:
                readers[key] = seq
        for region in effect["local_writes"]:
            rows = keys(region)
            if region.get("wait_for_readers") is False:
                prior = sorted({readers[key] for key in rows if key in readers})
                if prior:
                    gaps["bypassed_reader_checks"] += 1
                    if len(bypasses) < 8:
                        bypasses.append({"readers": prior, "writer": seq, "memory": region["memory"],
                                         "rows": region["rows"], "operand_fact": region["operand_fact"]})
            for key in rows:
                writers[key] = seq
                readers.pop(key, None)
    return {"scope": "architectural_issue_order", "timing": compiler["timing"]["provider"] if checked else "unverified",
            "scales_included": include_scales, "resolved_reads": dict(counts), "examples": dict(evidence),
            "limitations": dict(gaps), "reader_bypasses": bypasses}


def compare_schedules(a, b):
    """Separate an observed permutation of host requests from a transfer reduction."""
    left, right = (side.get("compiler", {}) for side in (a, b))
    if (a["target"] != b["target"] or left.get("contract", {}).get("operation") != "native_graph"
            or left.get("contract") != right.get("contract")
            or any(row.get("scope") != "atlas_timed_physical_image" or "dma" not in row for row in (left, right))):
        return None
    x, y = left["dma"], right["dma"]
    same = x["multiset_sha256"] == y["multiset_sha256"]
    reordered = same and x["order_sha256"] != y["order_sha256"]
    if left["binary_sha256"] == right["binary_sha256"]:
        return None

    def loads(row):
        return [r for r in row["prefix"] if r["command"] == "DMA_LOAD_ANY"][:2]

    timing = {}
    if (p := left.get("timeline")) and (q := right.get("timeline")):
        paired = (is_sha256(p.get("dram_sha256", "")) and p["dram_sha256"] == q.get("dram_sha256")
                  and all(p[k] == q[k] for k in ("simulator_sha256", "input_sha256", "results_sha256"))
                  and p["case"]["sample"] == q["case"]["sample"]
                  and all(t["case"]["numerically_exact"] and not any(t["case"]["mismatching_bytes"].values())
                          for t in (p,q)))
        timing = {"paired_timing": {"scope": "retained Penguin simulations", "matched": paired}}
        if paired:
            timing["paired_timing"].update(expert_minus_candidate_cycles=q["cycles"]-p["cycles"],
                                           candidate_intersections=p["dma_channel_intersections"],
                                           expert_intersections=q["dma_channel_intersections"])
    return {**timing,"family": "atlas_schedule", "relation": "reordered_dma_requests" if reordered else "physical_schedule",
            "same_logical_dma_multiset": same, "candidate_loads": [r["event"] for r in loads(x)],
            "expert_loads": [r["event"] for r in loads(y)], "candidate_prefix": loads(x), "expert_prefix": loads(y),
            "candidate_delay_cycles": left["timing"]["executed_explicit_delay_cycles"],
            "expert_delay_cycles": right["timing"]["executed_explicit_delay_cycles"],
            "checker": "atlas-emit --map-json", "scope": "command issue and explicit delays",
            "requires": ["verify generated DMA channels, waits, VMEM lifetimes and MXU issue spacing",
                         "compare every output and time both complete invocations with matched inputs"]}
