#!/usr/bin/env python3
"""Merlin dispatch runner for an OOT compiler implementing merlin.c and a declared simulator."""

import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from xdsl.dialects.builtin import StringAttr
from xdsl.ir import BlockArgument

from merlin.api import load_bundle
from merlin.common import cache
from merlin.common.digest import canonical_sha256, sha256_file, sha256_text
from merlin.common.placed_ir import UNITS
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.oot.grading import measurement, rtlchecks, run
from merlin.oot.grading.input import design_path
from merlin.oot.grading.phase import harness
from merlin.oot.grading.probe import Program, _run
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.forms import forms_of
from merlin.oot.repository.manifest import PLACED_INPUTS, load
from merlin.oot.repository.versions import SNAPSHOT_IGNORE
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host
from merlin.runtime.toolchain import host_link_inputs
from merlin.verification.numerical import load_program


def shared_weight_argument(text):
    """Identify the shared RHS in the captured graph before placement changes its storage."""
    block = ir.entry_function(ir.parse(text)).body.block
    uses = Counter()
    for op in block.ops:
        if ir.integer_contraction(op):
            rhs = op.inputs[1]
            if isinstance(rhs, BlockArgument) and rhs.block is block:
                uses[rhs.index] += 1
    shared = [index for index, count in uses.items() if count > 1]
    if len(shared) != 1:
        raise ValueError("the shared-projection case requires one identifiable shared RHS argument")
    return shared[0]


def host_load_encodings(design):
    instructions = tuple(row for row in design.isa["instructions"]
                         if any(form["name"] == "move_in" for form in row.get("payloads", ())))
    if not instructions:
        raise ValueError("weight tracing requires declared host-to-local load encodings")
    return instructions


def count_weight_commands(tools, artifact, directory, params, arrays, *, weight_arguments, design,
                          host=False, libraries=None, timeout=300):
    """Trace loads whose source address belongs to a bound weight argument."""
    if not weight_arguments:
        raise ValueError("weight tracing requires operand identities")
    loads = host_load_encodings(design)
    source, elf = directory / "trace.c", directory / "trace.elf"
    source.write_text(rtlchecks.trace_harness("forward", params, arrays))
    if error := tools.link([source, artifact], elf, host=host, link_inputs=libraries):
        raise ValueError(error)
    with run.cpu_pool.slot(label="dispatch weight trace"):
        trace = rtlchecks.capture(tools, elf, params, "forward", timeout_s=timeout, isa=rtlchecks.cpu(design))
    if trace.error or not trace.returned:
        raise ValueError(trace.error or "weight-load trace did not return from forward")
    weights = [(trace.params[i]["address"], arrays[i].nbytes) for i in weight_arguments]

    def weight_load(event):
        if event["op"] != "rocc":
            return False
        return (any(base <= event["rs1"] < base + size for base, size in weights)
                and any(event["insn"] & mode["mask"] == mode["match"] for mode in loads))

    return {
        "weight_loads": sum(weight_load(event) for event in trace.events),
        "fences": sum(event["op"] == "fence" for event in trace.events),
    }


def _run_host_trial(tools, choice, manifest, target_design, text, directory, arrays, goldens, timeout, *, warmup):
    """Compile a verified placed host phase and use the same grading harness as a device trial."""
    from merlin.compiler.interface import verify as verify_interface
    from merlin.compiler.placement.outlined import verify as verify_outlined

    module = ir.parse(text)
    verify = verify_outlined if manifest.outlined_dispatches else verify_interface
    if verify(module, [target_design])["dispatches"]:
        raise ValueError("host trial still contains a device dispatch")
    module.verify()
    compiled = directory / "compile"
    compiled.mkdir(parents=True)
    source = directory / "source.mlir"
    source.write_text(text)
    params = run.signature(text)
    elf = directory / "forward.elf"
    with run.cpu_pool.slot(label="compile dispatch trial on host"):
        artifact = compile_host(source, compiled, len(params), timeout, profile=tools.profile)
        sources = harness(directory, params, arrays, goldens, exact_float=True, warmup=warmup, complete=True)
        if error := tools.link([*sources, artifact], elf, link_inputs=host_link_inputs(tools.profile)):
            raise ValueError(error)
    result = run.Outcome("forward", "dispatch_trial", {}, False, elf=str(elf), sha256=sha256_file(elf))
    with choice.engine.hold(label="execute dispatch trial on host"):
        choice.engine.execute(tools, [run.Job(elf, directory, manifest.target, result)], timeout)
    commands = result.profile.get("target_commands", {})
    if any(count for name, count in commands.items() if name != "fence"):
        raise ValueError("host trial executed accelerator commands")
    return result


def measure(request):
    repo = Path(os.environ["MERLIN_DISPATCH_OOT"]).resolve()
    manifest = load(repo)
    if manifest.target not in request["designs"]:
        raise ValueError("OOT target does not match the placement")
    tools = run.Tools.find(repo=repo)
    engine = os.environ.get("MERLIN_DISPATCH_ENGINE")
    choice = run.select(
        manifest.target, engine=engine, fidelity=None if engine else "cycle-accurate", tools=tools
    )
    protocol = measurement.invocation_protocol(request.get("invocation"),
                                               default_warm=choice.engine.fidelity == "cycle-approx")
    warmup = protocol == measurement.WARM_PROTOCOL
    admitted = load_bundle(request["bundle"])
    if sha256_file(admitted.path / "bundle.json") != request["bundle_sha256"]:
        raise ValueError("trial bundle differs from the pinned capture")
    captured = load_program(admitted.path, request["program"], io_only=True)
    layouts = [WeightLayout.from_record(row) for row in request["normalized"]["weight_layouts"]]
    arrays = bind_layouts(layouts, captured.arguments)
    source = Path(request["interface"] if manifest.input in PLACED_INPUTS else request["prepared"])
    hash_key = "interface_sha256" if manifest.input in PLACED_INPUTS else "prepared_sha256"
    source_hash = request[hash_key]
    if sha256_file(source) != source_hash:
        raise ValueError("trial input differs from the pinned interface or prepared source")
    module = ir.parse(source.read_text())
    ir.entry_function(module).properties["sym_name"] = StringAttr("forward")
    text = str(module)
    host = manifest.input in PLACED_INPUTS and not forms_of(text)
    packs = ()
    physical = None
    if manifest.outlined_dispatches and not host and manifest.input in PLACED_INPUTS:
        from merlin.runtime.packing import bindings, fold_weight_concats, pack_arguments

        program = next(p for p in admitted.programs if p.name == request["program"])
        packs = fold_weight_concats(module, program)
        if packs:
            arrays = pack_arguments(program, packs, arrays)
            physical = {source: index for index, (source, pack) in enumerate(bindings(program, packs))
                        if pack is None}
            text = ir.print_generic(module)
    timeout = float(os.environ.get("MERLIN_DISPATCH_ENGINE_TIMEOUT", "300"))
    with tempfile.TemporaryDirectory(prefix="merlin-oot-") as temp:
        dest = Path(temp)
        if host:
            from merlin.contracts import load_design

            if request["regions"] or request.get("tile_reuse"):
                raise ValueError("host trial cannot acknowledge device regions or residency")
            design = load_design(design_path(manifest.target))
            if request["designs"][manifest.target] != design.sha256:
                raise ValueError("host trial differs from the pinned design")
            result = _run_host_trial(tools, choice, manifest, design, text, dest / "trial", arrays,
                                     captured.goldens, timeout, warmup=warmup)
            trace = {}
        else:
            result, trace = _run_device_trial(repo, manifest, tools, choice, admitted, text, module, arrays,
                                              captured.goldens, request, dest, timeout, warmup=warmup, physical=physical)
        if not result.passed or not result.cycles:
            raise ValueError(result.detail)
    tools_digest = {}
    if manifest.input in PLACED_INPUTS:
        from merlin.infra.toolchains import ToolNotFound

        with cache.batched():
            for name in ("mlir-opt", "mlir-translate", "llc"):
                try:
                    tools_digest[name] = cache.sha256(llvm_tool(name))
                except ToolNotFound:
                    tools_digest[name] = None
    context = {
        "invocation_protocol": protocol,
        "repo": cache.tree_digest(repo, ignore=SNAPSHOT_IGNORE),
        "engine": choice.engine.name,
        "fidelity": choice.engine.fidelity,
        "build": choice.engine_build,
        "compiler_sha256": sha256_file(tools.cc),
        "host_tools": tools_digest,
    }
    return {
        "schema": "merlin.dispatch_measurement.v1",
        "trial_sha256": request["trial_sha256"],
        "exact": True,
        "cycles": result.cycles,
        "context_sha256": canonical_sha256(context),
        "engine": choice.engine.name,
        "fidelity": choice.engine.fidelity,
        "scope": "whole_program",
        "protocol": protocol,
        "engine_build": choice.engine_build,
        "elf_sha256": result.sha256,
        "executor": "host" if host else "oot",
        "weight_packs": [{"sources": list(p.sources), "axis": p.axis, "shape": list(p.shape)} for p in packs],
        "target_commands": result.profile.get("target_commands", {}),
        **({"command_trace": trace} if trace else {}),
    }


def _run_device_trial(repo, manifest, tools, choice, admitted, text, module, arrays, goldens, request, dest, timeout,
                      *, warmup, physical=None):
    # The compiler receives the source and selected regions. The independent harness owns the outputs.
    selection = dest / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "trial_sha256": request["trial_sha256"],
                "regions": request["regions"],
                "input_sha256": sha256_text(text),
                **({"tile_reuse": request["tile_reuse"]} if "tile_reuse" in request else {}),
            }
        )
    )
    env = {**tools.compile_env(), "MERLIN_DISPATCH_SELECTION": str(selection)}
    if manifest.build:
        error = _run(manifest.build, repo, {}, timeout, None, env)
        if error:
            raise ValueError(error)
    result = run._one(
        repo,
        manifest.compile,
        resolve(repo),
        Program("forward", text, {}, "dispatch_trial", bundle=admitted, interface=manifest.input in PLACED_INPUTS,
                exact_float=True, warmup=warmup, complete=True),
        0,
        0,
        dest / "trial",
        tools=tools,
        engine=choice.engine,
        target=manifest.target,
        timeout_s=timeout,
        jail=None,
        env=env,
        isa=None,
        inputs=arrays,
        goldens=goldens,
    )
    if not result.passed or not result.cycles:
        raise ValueError(result.detail)
    requested_modes = {mode for row in request["regions"] for mode in row["region"].get("parameters", {})
                       if mode in {"retain", "direct_convolution", "scale"}}
    record = json.loads((dest / "trial/compile/compile.json").read_text())
    checked_path = dest / "trial/compile/dispatch-lowering.json"
    checked_rows = json.loads(checked_path.read_text()) if checked_path.is_file() else []
    checked_modes = set()
    for row in checked_rows:
        if row["schedule"]:
            checked_modes.add(row["schedule"])
        if row["retained"]:
            checked_modes.add("retain")
        if row["scaled"]:
            checked_modes.add("scale")
    if ((manifest.input not in PLACED_INPUTS or request.get("tile_reuse") or not requested_modes <= checked_modes)
            and record.get("dispatch_trial_sha256") != request["trial_sha256"]):
        raise ValueError("driver did not acknowledge the requested selection in compile.json")
    trace = {}
    if request.get("trace_weights"):
        from merlin.contracts import load_design

        if manifest.input not in PLACED_INPUTS:
            raise ValueError("weight-load tracing requires placed input")
        design = load_design(design_path(manifest.target))
        units = module.attributes.get(UNITS, module.attributes.get("merlin_iface.units"))
        if design.sha256 != units.data[manifest.target].data:
            raise ValueError("trace ISA differs from the placed design")
        original = Path(request["prepared"])
        if sha256_file(original) != request["prepared_sha256"]:
            raise ValueError("weight trace source differs from the pinned prepared IR")
        operand = shared_weight_argument(original.read_text())
        if physical is not None:
            if operand not in physical:
                raise ValueError("shared RHS trace requires an independently addressable argument")
            operand = physical[operand]
        params = run.signature(text)
        artifact, libraries = run._grading_artifact(dest / "trial/compile", record, len(params), tools, repo)
        trace = count_weight_commands(tools, artifact, dest, params, arrays, weight_arguments=(operand,),
                                      design=design, libraries=libraries, timeout=timeout)
    return result, trace


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: merlin.oot.grading.dispatch_measurement REQUEST.json")
    try:
        receipt = measure(json.loads(Path(sys.argv[1]).read_text()))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
