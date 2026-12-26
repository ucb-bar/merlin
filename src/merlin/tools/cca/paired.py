"""Rebuild narrowly scoped, evaluator-owned comparisons from target publications."""

import gzip
import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.contracts import load_design
from merlin.infra.spike_log import commit
from merlin.oot.grading import dispatch_trace
from merlin.tools.cca import api, mx_compiler
from merlin.tools.cca.lifting import load_elf
from merlin.tools.cca.mx import analyze_mx


def _check(ok, detail):
    if not ok:
        raise ValueError(f"CCA pair requires {detail}")


def _publish(out, mechanism, **evidence):
    report = {"schema": "merlin.cca_pair.v1", "mechanism": mechanism, **evidence}
    report["citation"] = canonical_sha256(report)
    (out / "pair.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def atlas_dma(*, before, after, target, facts, emitter, out):
    """Check actual re-emissions of the mandatory and optimized connected schedules."""
    arms = []
    for label, root in zip(("before", "after"), (before, after), strict=True):
        directory = root / "compiled"
        lift = api.lift(target=target, facts=facts, image=directory / "program.bin", compile_dir=directory,
                        atlas_emit=emitter, atlas_run=root / "run-0", out=out / label, html=False)
        bound = lift["compiler"]
        arms.append({k: bound.get(k) for k in ("binary_sha256", "isa_sha256", "emitter_sha256",
                    "published_emitter_sha256", "word_map_sha256", "timing", "timeline", "declared_pipeline")})
    a, b = arms
    _check(a["declared_pipeline"] == "mandatory" and b["declared_pipeline"] == "optimized"
           and a["emitter_sha256"] == b["emitter_sha256"]
           and all(a["timing"][k] == b["timing"][k] for k in ("provider", "scope", "assumptions")),
           "the same revalidation emitter and timing contract")
    pair = api.analyze(out / "before", out / "comparison", expert=out / "after")
    delta = pair.get("atlas_schedule") or {}
    _check(pair["contract_comparison"] == "matching_checked_schedules"
           and delta.get("relation") == "reordered_dma_requests" and delta["same_logical_dma_multiset"]
           and delta["paired_timing"]["matched"]
           and all(not pair[k]["barriers"] for k in ("candidate", "expert")),
           "a reordered logical DMA multiset on the same checked workload and simulation")
    return _publish(out, "atlas.dma_order", admission="revalidated physical schedules and word maps",
                    emitted_effect=delta, before=a, after=b, numerics="connected outputs and guards checked",
                    timing=delta["paired_timing"], limitation="the pair may include other scheduling changes")


def _rewrite_reload(commands, witness, design):
    """Allow only the spec's resident bit, scale load and its completion fence to differ."""
    ins = {x["id"]: x for x in design.isa["instructions"]}
    producer = witness["producer"]
    offset = witness["reload"]
    _check(offset == producer + 2 and commands[producer + 1]["kind"] == "fence", "producer completion")
    regs = ins["SPAD_REQUANT"]["payloads"][0]["registers"]
    flag, = (f for reg in regs if reg["register"] == "rs1" for f in reg["fields"] if f["name"] == "resident")
    operand = commands[producer]["rs1"]
    bit = 1 << flag["offset"]
    _check(flag["width"] == 1 and operand["or_bits"] & bit, "resident producer in the publication")
    operand["or_bits"] &= ~bit
    commands[offset:offset] = [
        {"kind": "command", "funct": ins["MX_LOAD_SCALES"]["match"] >> 25,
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
    raise ValueError("missing MX call")


def _mx_arm(arm, root, target, facts, design, expected, kind, out):
    elf_path, trace = arm / "pair.elf", arm / "commit.log.gz"
    lifted = api.lift(elf=elf_path, target=target, facts=facts, out=out, html=False, entry="main")
    status = lifted["status"]
    _check(status["reason"] == "returned from the entry" and not status["assumptions"]
           and not status["truncated"] and not status["external_calls"]
           and set(status["skipped_calls"]) <= {"printf"}, "complete MX execution")
    graph = analyze_mx(lifted)
    _check(graph["coverage"] == "declared_path" and len(graph["witnesses"]) == 1
           and graph["witnesses"][0]["kind"] == kind, f"a checked {kind} edge")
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
    rows = json.loads((root / "object/object_manifest.json").read_bytes())["buffer_abi"]
    abi = json.loads((root / "abi.json").read_bytes())
    raw = gzip.decompress(trace.read_bytes())
    _check(sha256_bytes(raw) == expected, "the pinned uncompressed trace")
    lines = raw.decode(errors="replace").splitlines()
    entry = elf.symbols["mx_issue"]
    begin, end = _window(lines, entry)
    (_, args, events), = dispatch_trace._calls(lines, begin, end, {entry: "mx_issue"}, {"mx_issue": len(rows)})
    buffers = mx_compiler._buffers(rows, args, abi)
    _check(all(elf.symbols[k] == buf["address"] for k, buf in buffers.items()), "linked ABI addresses")
    commands = [dict(pc=pc, word=w, rs1=a, rs2=b) if w is not None else dict(pc=pc, fence=True)
                for pc, w, a, b in events]
    checked = dict(window=[begin, end], commands=len(events), trace_sha256=expected, invocation=dict(commands=commands))
    writes = mx_compiler._trace(trace, checked, entry, lifted)
    physical = json.loads((root / "object/physical_program.json").read_bytes())["commands"]
    if kind == "requant_scale_reload":
        _rewrite_reload(physical, witness, design)
    mx_compiler._project(lifted, physical, commands, buffers)
    outputs = mx_compiler._outputs(writes, buffers, graph["launches"], hashes,
                                   lifted["target"]["spec"]["dataflow"]["configuration"])
    return dict(elf_sha256=elf.sha256, trace_sha256=expected, commands=len(commands), witness=witness, outputs=outputs)


def mx_residency(*, publication, before, after, target, facts, before_trace, after_trace, out):
    """Compare a reload control with resident assembly, binding both to a checked publication."""
    reference = api.lift(elf=publication / "declared-layout.elf", target=target, facts=facts, compile_dir=publication,
                         entry="main", out=out / "reference", html=False)
    design = load_design(Path(reference["target"]["spec"]["path"]))
    a = _mx_arm(before, publication, target, facts, design, before_trace, "requant_scale_reload", out / "before")
    b = _mx_arm(after, publication, target, facts, design, after_trace, "resident_requantization", out / "after")
    _check(a["outputs"] == b["outputs"] == reference["compiler"]["trace_outputs"]
           and a["commands"] == b["commands"] + 2
           and all(a["witness"][k] == b["witness"][k] for k in
                   ("producer", "scale_bytes", "scratchpad_rows", "scale_half", "shape")), "matched MX pair")
    return _publish(out, "mx.resident_requantization", admission="physical command projection and completion checks",
                    contract=reference["compiler"]["contract"], before=a, after=b,
                    emitted_effect={"reload_bytes_removed": a["witness"]["scale_bytes"], "fences_removed": 1},
                    numerics={"golden_bytes_per_arm": sum(v["bytes"] for v in a["outputs"].values())},
                    timing=None, limitation="assembly variants, no compiler pass attribution or RTL capacity claim")


def rolling(*, root, target, facts, out, before_rtl=None, after_rtl=None):
    """Relink a trusted evaluator harness and compare the two native rolling routes."""
    from math import prod
    from tempfile import TemporaryDirectory

    from merlin.common.digest import sha256_file
    from merlin.oot.repository.rolling import placed_dispatch
    from merlin.runtime.toolchain import Tools
    from merlin.tools.cca import feedback, gemmini

    _check((before_rtl is None) == (after_rtl is None), "both RTL receipts or neither")
    source = root / "interface.mlir"
    design = load_design(Path(api.load_target(target, facts).spec["path"]))
    tools = Tools.find()
    arms = []
    for route, rtl in (("rolling", before_rtl), ("rolling_grouped", after_rtl)):
        directory = root / route
        record = json.loads((directory / "mixed.json").read_bytes())
        dispatch, row = placed_dispatch(source.read_text(), record, 0, design=design)
        _check(len(record["dispatches"]) == 1 and row["path"] == route and record["artifact"] == "forward.o",
               "a single native rolling dispatch in each arm")
        elf = directory / "forward.elf"
        timing = directory / "run/spike-timing/spike-timing.json"
        contract = gemmini.window_contract(dispatch, row, design)
        buffers = {f"a{i}": (t["name"], prod(t["shape"]) * {"i8": 1, "i32": 4}[t["dtype"]], None)
                   for i, t in enumerate(contract["tensors"])}
        lift = api.lift(elf=elf, target=target, facts=facts, out=out / route, html=False, entry=row["symbol"],
                        compile_dir=directory, compile_input=source, compile_timing=timing, buffers=buffers)
        digest = lift["program"]["sha256"]
        with TemporaryDirectory() as folder:
            rebuilt = Path(folder) / "forward.elf"
            error = tools.link([root / "harness.c", root / "capture.S", directory / "forward.o"], rebuilt, host=True)
            _check(not error and sha256_file(rebuilt) == digest, "a byte-identical relink with the shared harness")
        t = json.loads(timing.read_bytes())
        window, = t["counter_windows"]
        report = json.loads((directory / "run/elf-replay.json").read_bytes())
        _check(report["elf_sha256"] == digest and t["estimated_cycles"] == window["estimated_cycles"]
               and t["timing_complete"] and t["execution_completed"] and t["functional_status"] == "PASS"
               and {r["engine"] for r in report["runs"]} == {"spike", "spike-timing"}
               and all(r["passed"] and r["engine_build"]["pinned"] and r["engine_build"]["state"] == "match"
                       and (r["engine"] != "spike-timing" or r["timed_cycles"] == t["estimated_cycles"])
                       for r in report["runs"]), "a pinned passing functional and modeled call")
        domain = {k: t[k] for k in ("scope_sha256", "model_sha256", "device_sha256", "domain_sha256",
                                    "memory_initial_state", "engine_qualification")}
        arm = dict(elf_sha256=digest, modeled_cycles=t["estimated_cycles"], domain=domain,
                   replay=lift["compiler"]["replay"]["matched_calls"], timing_sha256=sha256_file(timing),
                   functional_receipt_sha256=sha256_file(directory / "run/elf-replay.json"))
        if rtl:
            arm["rtl"] = feedback._rtl(rtl, arm)
        arms.append(arm)
    a, b = arms
    pair = api.analyze(out / "rolling", out / "comparison", expert=out / "rolling_grouped")
    delta = pair.get("rolling_delta")
    _check(a["domain"] == b["domain"] and delta and delta["same_non_fence_counts"]
           and delta["fences_removed"] > 0 and delta["expert"]["rows_per_group"] > 1,
           "matched rolling coverage, non-fence counts and an emitted reduction in fences")
    timing = {"modeled_cycle_delta": b["modeled_cycles"] - a["modeled_cycles"]}
    if before_rtl:
        _check(a["rtl"]["emulator"] == b["rtl"]["emulator"], "same RTL build")
        timing["rtl_cycle_delta"] = b["rtl"]["call_cycles"] - a["rtl"]["call_cycles"]
    return _publish(out, "spatial.grouped_rolling_window", admission="source indexing and transport checks",
                    emitted_effect=delta, before=a, after=b, contract=contract, timing=timing,
                    numerics="matched evaluator harness and passing functional replay",
                    sources={name: sha256_file(root / name) for name in
                             ("interface.mlir", "harness.c", "capture.bin", "capture.S")})
