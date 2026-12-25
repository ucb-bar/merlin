"""Assemble OOT merlin.c phase artifacts into a single live native session."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from xdsl.dialects import func
from xdsl.dialects.builtin import StringAttr, SymbolRefAttr

from merlin.common import cpu_pool
from merlin.common.digest import canonical_sha256, sha256_text, write_pretty_json
from merlin.compiler.frontend import Bundle, ir, open_bundle, prepare
from merlin.compiler.interface.tiles import verified_contract_values
from merlin.compiler.schedule import program as program_schedule
from merlin.contracts import load_design
from merlin.infra.artifacts import file_sha256
from merlin.oot import designs
from merlin.oot.engines import Job, Outcome, select
from merlin.oot.grading import forbidden
from merlin.oot.repository import driver, hooks
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import PLACED_INPUTS, load
from merlin.runtime.toolchain import Tools, host_link_inputs

from .abi import signature
from .artifact import link_input
from .host_calls import finish_host_graph
from .host_phase import compile_host, phase_placement
from .native_session import (CompiledPhase, link_compiled_session, read_outputs, read_preparations,
                             rename_phase as rename_phase, session_bindings)
from .pre_model import compile_preparations, split


# Each core in the default bare-metal startup has a 128 KiB stack shared with TLS.
HOST_STACK_BUFFER_LIMIT = 1024
ASSEMBLY = "assembly.json"


def _run_driver(command, repo, values, timeout, env):
    error = driver.run_command(command, repo, values, timeout, None, env=env)
    if error:
        raise RuntimeError(f"OOT compiler: {error}")



def _phase_input(module, source: Path, *, placed_context=None, designs=(), dialects=()):
    """Write the native ABI entry and bind its exact renamed placed program."""
    module = module.clone()
    entry = ir.entry_function(module)
    original = entry.sym_name.data
    if original != "forward":
        if any(isinstance(op, func.FuncOp) and op.sym_name.data == "forward" for op in module.ops):
            raise ValueError("another function already owns the native forward entry")
        entry.properties["sym_name"] = StringAttr("forward")
        for op in module.walk():
            if isinstance(op, func.CallOp) and op.callee == SymbolRefAttr(original):
                op.properties["callee"] = SymbolRefAttr("forward")
    text = ir.print_generic(module)
    context_file = None
    if placed_context is not None:
        from merlin.oot.placement import PlacedProgram

        context = dict(placed_context)
        placed = PlacedProgram(text, designs, dialects=dialects)
        context["dispatches"] = placed.contracts()
        context["program_schedule"] = placed.schedule.record()
        (source.parent / program_schedule.FILENAME).write_text(placed.schedule.text)
        context_file = source.with_name("context.json")
        context_file.write_text(json.dumps(context, indent=2) + "\n")
    source.write_text(text)
    return text, context_file



def _changing_inputs(bundle, program, input_sequences):
    """The arguments of a program that a phase produces or that differ between invocations."""
    initial, feedback = session_bindings(bundle)
    changing = initial.keys() | feedback.keys() | (input_sequences or {}).keys()
    inputs = [index for index, argument in enumerate(program.arguments) if argument.kind == "input"]
    return {index for port, index in enumerate(inputs) if (program.name, port) in changing}


def _phase_provenance(input_text, native_text, *, source):
    """Bind the native ABI entry to the placed payload and its upstream passes."""
    before, after = sha256_text(input_text), sha256_text(native_text)
    if before == after:
        return None
    return {"kind": "native_phase_entry", "source": source, "placed_sha256": before, "native_sha256": after}


def _artifact(out, path, *, sha256=None):
    path = path.resolve(strict=True)
    if not path.is_relative_to(out):
        raise ValueError("assembly evidence must be inside the session directory")
    observed = file_sha256(path)
    if sha256 is not None and observed != sha256:
        raise ValueError(f"{path.name} changed after phase preparation")
    return {"path": path.relative_to(out).as_posix(), "sha256": observed}


def _assembly(out, bundle, session, phases, placements, compilation, inputs):
    entries = []
    for i, (captured, phase, placement, compile_inputs, obj, link_input_sha256) in enumerate(zip(
        bundle.programs, phases, placements, compilation, session.phase_objects, session.link_input_sha256, strict=True,
    )):
        source, native_sha256, schedule_sha256 = compile_inputs
        work = source.parent / "compile"
        generated = {"placement": placement["executor"], "native_input": _artifact(out, source, sha256=native_sha256),
                     "compile_record": _artifact(out, work / "compile.json")}
        if schedule_sha256 is not None:
            generated["program_schedule"] = _artifact(out, source.with_name(program_schedule.FILENAME),
                                                       sha256=schedule_sha256)
        for key, name in (("pass_provenance", hooks.PASS_PROVENANCE), ("dispatch_lowering", "dispatch-lowering.json"),
                          ("program_schedule_lowering", "program-schedule-lowering.json")):
            if (path := work / name).is_file():
                generated[key] = _artifact(out, path)
        if (inputs_object := obj.with_name("phase-input.o")).is_file():
            generated["assembled_input_object"] = _artifact(out, inputs_object)
        entries.append({"name": phase.name, "symbol": f"merlin_phase_{i}", "repeat": placement["repeat"],
                        "abi": "merlin.c", "parameters": [asdict(param) for param in phase.parameters],
                        "argument_kinds": [argument.kind for argument in captured.arguments],
                        "input_layouts": list(phase.layouts.values()), **generated,
                        "preparations": [
                            {"kind": one.kind, "symbol": f"merlin_prepare_{i}_{one.kind}", "arguments": one.arguments,
                             "parameters": [asdict(param) for param in one.parameters],
                             "source": _artifact(out, source.parent / f"prepare-{one.kind}" / "source.mlir"),
                             "linked_object": _artifact(out, source.parent / f"prepare-{one.kind}" / "phase.o")}
                            for one in phase.preparations],
                        "link_input": _artifact(out, phase.artifact, sha256=link_input_sha256),
                        "linked_object": _artifact(out, obj)})

    def edges(producers):
        return [{"from": {"program": source[0], "result": source[1]},
                 "to": {"program": sink[0], "input": sink[1]}} for sink, source in producers.items()]

    initial, feedback = session_bindings(bundle)
    harness = session.harness
    return {"schema": "merlin.runtime.native_session_assembly.v1", "elf": _artifact(out, session.elf),
            "bundle_manifest_sha256": canonical_sha256(bundle.manifest), "phases": entries,
            "initial_bindings": edges(initial), "feedback_bindings": edges(feedback),
            "input_overrides": [{"program": phase, "input": port} for phase, port in sorted(inputs or {})],
            "input_sequences": harness.input_sequences, "feedback_rotations": harness.feedback_rotations,
            "argument_layout": "far" if harness.far_arguments else "near",
            "harness": _artifact(out, harness.source), "argument_assembly": _artifact(out, harness.arguments),
            "argument_data": _artifact(out, out / "arguments.bin"),
            "readback": {"phase": phases[-1].name, "invocation": placements[-1]["repeat"] - 1,
                         "result_ports": [result.index for result in bundle.programs[-1].results]}}


def _session_timing(out, outcome, elf_sha256):
    """Retain whole-session timing scope independently of numerical readback."""
    from merlin.oot.grading.measurement import counter_scope

    report = outcome.profile.get("report")
    timing = {"scope": "whole session", "estimated_cycles": None, "target_commands": {}}
    if not report:
        return timing | {"status": "unavailable", "reason": outcome.profile.get("unresolved", ["no timing report"])}
    report = Path(report).resolve(strict=True)
    if not report.is_relative_to(out):
        raise ValueError("session timing report must be inside the result directory")
    record = json.loads(report.read_text())
    scope = counter_scope(record)
    if (scope.get("elf_sha256") != elf_sha256 or record.get("elf_sha256") != elf_sha256
            or record.get("execution_completed") is not True or record.get("functional_status") != "PASS"):
        raise ValueError("timing report does not attest the completed session ELF")
    timing.update(report=report.relative_to(out).as_posix(), report_sha256=file_sha256(report), counter_window=scope,
                  target_commands=outcome.profile.get("target_commands", {}))
    if record.get("timing_complete") is True:
        cycles = record.get("estimated_cycles")
        if type(cycles) is not int or cycles <= 0 or outcome.cycles != cycles:
            raise ValueError("session timing cycles differ from the bounded observer estimate")
        return timing | {"status": "complete", "estimated_cycles": cycles}
    return timing | {"status": "incomplete", "reason": outcome.profile.get("unresolved", ["timing incomplete"])}


def run_host_session(bundle, out, *, design, repeats=None, inputs=None, engine=None, fidelity=None, timeout_s=600,
                     argument_layout="auto", input_sequences=None, rotate_feedback=False,
                     authored_elements=frozenset()):
    """Link a captured CPU session without an accelerator compiler."""
    return run_oot_session(None, bundle, out, design=design, repeats=repeats, inputs=inputs,
                           engine=engine, fidelity=fidelity, timeout_s=timeout_s, argument_layout=argument_layout,
                           input_sequences=input_sequences, rotate_feedback=rotate_feedback,
                           authored_elements=authored_elements)


def run_oot_session(repo, bundle, out, *, repeats=None, inputs=None, design=None, engine=None, fidelity=None,
                    timeout_s=600.0, authored_elements=frozenset(), dialects=(), storage_type=None,
                    argument_layout="auto", input_sequences=None, rotate_feedback=False):
    """Compile, link and run one session on its declared engine; return the last phase's output arrays.

    `inputs[(phase_name, input_ordinal)]` supplies new external inputs, including initial recurrent
    state. The default for each unbound input is its capture. `repeats` gives invocation counts by
    phase. `input_sequences[(phase_name, input_ordinal)]` supplies one external tensor per
    invocation along its leading dimension. Every bound input uses its live producer. The output
    directory must be fresh and retains the IR, compile records, ELF, engine output and result NPZ.
    `authored_elements`, `dialects` and `storage_type` carry the provider's authored IR contract.
    The built-in RV64 runtime can place large immutable arguments outside the code's direct address range.
    Set `rotate_feedback` to alternate disjoint buffers when recurrent input and output ports permit it.
    """
    repo = Path(repo).resolve() if repo is not None else None
    out = Path(out).resolve()
    if isinstance(bundle, Bundle):
        dialects = dialects or bundle.dialects
        bundle = bundle.path
    admitted = open_bundle(Path(bundle).resolve(), dialects=dialects)
    manifest = load(repo) if repo is not None else None
    if manifest is not None and manifest.kind != "compiler":
        raise ValueError("session execution requires an OOT compiler")
    design_path = design or os.environ.get("MERLIN_OOT_DESIGN")
    design = forbidden.spec_dir(design_path)
    if design_path is not None and design is None:
        raise ValueError(f"{design_path}: missing design spec")
    if design is None and manifest is not None:
        design = forbidden.spec_dir(designs.directory(manifest.target))
    contract = load_design(design) if design is not None else None
    if manifest is None and contract is None:
        raise ValueError("host-only session execution requires a design with a runtime engine")
    if manifest is not None and contract is not None and contract.name != manifest.target:
        raise ValueError(f"design {contract.name!r} does not match compiler target {manifest.target!r}")
    if design is not None:
        design = design.resolve()
    recipe = None
    if manifest is not None:
        compiler_hooks = hooks.load(repo, manifest)
        recipe = hooks.recipe_of(admitted.path)
        problems = [f"{k}: {v}" for k, v in compiler_hooks.problems] + hooks.admit_recipe(compiler_hooks.schemes, recipe)
        if problems:
            raise hooks.HookRefusal(problems)
    tools = Tools.find(repo=repo)
    host_profile = tools.profile
    if argument_layout not in {"auto", "near", "far"}:
        raise ValueError("argument layout must be near, far or auto")
    if tools.native is not None and argument_layout == "far":
        raise ValueError("far session arguments require the built-in RV64 linker and startup")
    target = manifest.target if manifest is not None else contract.name
    choice = select(target, engine=engine, fidelity=fidelity, tools=tools,
                    design=design.parent if design is not None else None)
    runner = choice.engine
    plan = resolve(repo) if manifest is not None else None
    policy = forbidden.load(target, design) if manifest is not None else None
    out.mkdir(parents=True, exist_ok=False)
    lowered = out / "lowered"
    design_env = {"MERLIN_OOT_DESIGN": str(design)} if design is not None else {}
    env = tools.compile_env() | design_env
    phases, placements, compilation = [], [], []
    with cpu_pool.slot(label="assemble OOT graph"):
        report = None
        verify_tiles = None
        if manifest is not None and manifest.input in PLACED_INPUTS:
            if contract is None:
                raise ValueError("interface-input compiler requires a design")
            report = hooks.lower(repo, admitted.path, [contract], lowered, check_level="none",
                                 elements=authored_elements, dialects=dialects, storage_type=storage_type)
            if not report["ok"]:
                raise ValueError("OOT compiler does not accept all selected dispatches")
            verify_tiles = partial(verified_contract_values, designs=[contract],
                                   recipe=recipe["recipe"] if recipe else None)
        if manifest is not None and manifest.build and (report is None or any(
                row["forms"] for row in report["programs"].values())):
            _run_driver(manifest.build, repo, {}, timeout_s, env)
        prepared = prepare(admitted, elements=authored_elements, verify_tiles=verify_tiles, storage_type=storage_type)
        for i, program in enumerate(prepared):
            phase = out / f"phase-{i}"
            compiled = phase / "compile"
            compiled.mkdir(parents=True)
            source = phase / "source.mlir"
            values = {"input": str(source), "out": str(compiled), "bundle": str(admitted.path)}
            layouts = {}
            forms = report["programs"][program.name]["forms"] if report is not None else None
            placement = ({"executor": "host", "reason": "host-only execution"} if manifest is None
                         else phase_placement(program, contract, forms))
            placements.append({"name": program.name, "repeat": (repeats or {}).get(program.name, 1), **placement})
            host = placement["executor"] == "host"
            context = None
            lowering, lowering_source, input_adapter = None, None, None
            placed_input = not host and report is not None
            if report is not None:
                directory = lowered / program.name
                placed_source = directory / "interface.mlir"
                placed_text = placed_source.read_text()
                module = ir.parse(placed_text, dialects=dialects)
                lowering_file = directory / "lowering.json"
                lowering = json.loads(lowering_file.read_text())
                lowering_source = lowering_file.relative_to(out).as_posix()
                layouts = {row["argument"]: row for row in lowering["normalized"]["weight_layouts"]}
                context = json.loads((directory / "context.json").read_text())
                if placed_input and not manifest.outlined_dispatches:
                    values["context"] = str(directory / "context.json")
            else:
                module = program.module
            preparations = ()
            if placed_input and manifest.outlined_dispatches and manifest.host_compilation == "merlin":
                varying = _changing_inputs(admitted, admitted.programs[i], input_sequences)
                preparations = compile_preparations(split(module, varying=varying), phase, tools, dialects=dialects,
                                                    timeout=timeout_s)
            text, context_file = _phase_input(
                module, source,
                placed_context=context if report is not None and manifest.outlined_dispatches else None,
                designs=[contract], dialects=dialects,
            )
            schedule_sha256 = None
            if context_file is not None:
                values["context"] = str(context_file)
                schedule_sha256 = file_sha256(source.with_name(program_schedule.FILENAME))
            if lowering is not None:
                input_adapter = _phase_provenance(placed_text, text, source=placed_source.relative_to(out).as_posix())
            params = signature(text, dialects=dialects)
            if host:
                stack_limit = HOST_STACK_BUFFER_LIMIT if manifest is None else None
                artifact = compile_host(source, compiled, len(params), timeout_s, profile=host_profile,
                                        stack_limit=stack_limit)
                if lowering is not None:
                    record_file = compiled / "compile.json"
                    record = json.loads(record_file.read_text())
                    record["placed_input"] = {"source": placed_source.relative_to(out).as_posix(),
                                              "sha256": sha256_text(placed_text), "lowering": lowering_source,
                                              "native_input_sha256": sha256_text(text)}
                    record_file.write_text(json.dumps(record, indent=2) + "\n")
            else:
                _run_driver(manifest.compile, repo, values, timeout_s, env)
                if error := driver.check_compile_record(plan, compiled, interface_text=text if placed_input else None,
                                                        interface_dialects=dialects, design=design, timeout_s=timeout_s,
                                                        input_sha256=sha256_text(text), lowering=lowering,
                                                        lowering_source=lowering_source, input_adapter=input_adapter):
                    raise ValueError(f"{program.name}: {error}")
                outcome = Outcome(program.name, "whole_phase", {}, True)
                forbidden.fail_outcome(outcome, compiled, policy, plan)
                if not outcome.passed:
                    raise ValueError(outcome.detail)
                record = json.loads((compiled / "compile.json").read_text())
                if manifest.host_compilation == "merlin":
                    finish_host_graph(compiled, record, tools, source_text=text, timeout=timeout_s)
                    (compiled / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
                artifact = link_input(compiled, record, parameter_count=len(params), target_triple=host_profile.target_triple,
                                      object_flags=host_profile.object_flags,
                                      compatible_triples=host_profile.compatible_triples)
            phases.append(CompiledPhase(program.name, artifact, params, layouts, preparations))
            compilation.append((source, sha256_text(text), schedule_sha256))
        host = any(p["executor"] == "host" for p in placements)
        shared_host = manifest is not None and manifest.host_compilation == "merlin"
        # Host fallbacks use the normal host services regardless of who
        # compiles the other phases. Provider profiles can override them.
        if host or shared_host:
            link_inputs = host_link_inputs(host_profile, include_device=shared_host)
        else:
            link_inputs = host_profile.device_link_inputs
            if link_inputs is None:
                link_inputs = ("-lgcc",) if tools.native is None else ()
        session = link_compiled_session(admitted, phases, out, tools=tools, repeats=repeats, inputs=inputs,
                                        input_sequences=input_sequences, storage_type=storage_type,
                                        argument_layout=argument_layout, link_inputs=link_inputs,
                                        rotate_feedback=rotate_feedback)
        assembly = _assembly(out, admitted, session, phases, placements, compilation, inputs)
        write_pretty_json(out / ASSEMBLY, assembly)
    elf, harness = session.elf, session.harness
    if problem := forbidden.check_binary(elf, policy, timeout_s=timeout_s):
        raise ValueError(f"{forbidden.CODE}: {problem}")
    outcome = Outcome("session", "session", {}, False)
    with runner.hold(label="execute OOT graph"):
        runner.execute(tools, [Job(elf, out, target, outcome)], timeout_s)
    if not outcome.passed:
        raise RuntimeError(f"session execution: {outcome.detail}")
    elf_digest = file_sha256(elf)
    if elf_digest != assembly["elf"]["sha256"]:
        raise ValueError("session ELF changed after linking")
    arrays = read_outputs(out / f"{runner.name}.log", admitted.programs[-1])
    np.savez(out / "outputs.npz", **{f"result{i}": value for i, value in enumerate(arrays)})
    timing = _session_timing(out, outcome, elf_digest) if runner.driver == "annotated-spike" else None
    binary = out / "program.bin"
    binary.hardlink_to(elf)
    (out / "session.json").write_text(json.dumps({
        "schema": "merlin.runtime.native_session.v1", "engine": runner.name, "fidelity": runner.fidelity,
        "engine_build": choice.engine_build, "elf_sha256": elf_digest, "cycles": outcome.cycles,
        "preparation_cycles": read_preparations(out / f"{runner.name}.log"),
        "program": {"path": binary.name, "format": "elf", "abi": "merlin.c", "sha256": elf_digest},
        "assembly": _artifact(out, out / ASSEMBLY),
        "argument_layout": "far" if harness.far_arguments else "near",
        "phases": placements, "timing": timing,
        "bindings": admitted.bindings, "feedback_bindings": admitted.feedback_bindings, "outputs": "outputs.npz",
        "input_sequences": harness.input_sequences,
        **({"feedback_rotations": harness.feedback_rotations} if rotate_feedback else {}),
    }, indent=2) + "\n")
    return arrays
