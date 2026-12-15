"""Assemble OOT merlin.c phase artifacts into a single live native session."""

from __future__ import annotations

import json
import os
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
from xdsl.dialects.builtin import StringAttr

from merlin.common import cpu_pool
from merlin.compiler.frontend import Bundle, ir, open_bundle, prepare
from merlin.compiler.interface.tiles import verified_tile_values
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
from .native_session import read_outputs, write_harness


# Each core in the default bare-metal startup has a 128 KiB stack shared with TLS.
HOST_STACK_BUFFER_LIMIT = 1024


def _phase_object(tools, artifact, directory, index):
    """Give each OOT forward a private namespace; leave platform imports unresolved for the final link."""
    env = tools.child_env()
    obj = artifact
    if artifact.suffix != ".o":
        obj = directory / "phase-input.o"
        subprocess.run([tools.cc, *tools.cflags, "-c", artifact, "-o", obj], check=True, env=env)
    return rename_phase(obj, directory, f"merlin_phase_{index}", tools.objcopy, env=env)


def rename_phase(obj, directory, entry, objcopy, *, env=None):
    """Rename forward and localize other definitions before linking a phase."""
    renamed, final = directory / "renamed.o", directory / "phase.o"
    subprocess.run([objcopy, "--redefine-sym", f"forward={entry}", obj, renamed], check=True, env=env)
    subprocess.run([objcopy, "--keep-global-symbol", entry, renamed, final], check=True, env=env)
    return final


def _run_driver(command, repo, values, timeout, env):
    error = driver.run_command(command, repo, values, timeout, None, env=env)
    if error:
        raise RuntimeError(f"OOT compiler: {error}")


def run_host_session(bundle, out, *, design, repeats=None, inputs=None, engine=None, fidelity=None, timeout_s=600):
    """Link a captured CPU session without an accelerator compiler."""
    return run_oot_session(None, bundle, out, design=design, repeats=repeats, inputs=inputs,
                           engine=engine, fidelity=fidelity, timeout_s=timeout_s)


def run_oot_session(repo, bundle, out, *, repeats=None, inputs=None, design=None, engine=None, fidelity=None,
                    timeout_s=600.0, authored_elements=frozenset(), dialects=(), storage_type=None):
    """Compile, link and run one session on its declared engine; return the last phase's output arrays.

    `inputs[(phase_name, input_ordinal)]` supplies new external inputs, including initial recurrent
    state. The default for each unbound input is its capture. `repeats` gives invocation counts by
    phase. Every downstream bound input uses the last live producer output. The supplied output
    directory must be fresh and retains the IR, compile records, ELF, engine output and result NPZ.
    `authored_elements`, `dialects` and `storage_type` carry the provider's authored IR contract.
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
    objects, phases, placements = [], [], []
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
            verify_tiles = partial(verified_tile_values, designs=[contract],
                                   recipe=recipe["recipe"] if recipe else None, mappings=manifest.tile_mappings)
        if manifest is not None and manifest.build:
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
            if not host and manifest.input in PLACED_INPUTS:
                directory = lowered / program.name
                module = ir.parse((directory / "interface.mlir").read_text(), dialects=dialects)
                record = json.loads((directory / "lowering.json").read_text())
                layouts = {row["argument"]: row for row in record["normalized"]["weight_layouts"]}
                values["context"] = str(directory / "context.json")
            else:
                module = program.module.clone()
            ir.entry_function(module).properties["sym_name"] = StringAttr("forward")
            source.write_text(ir.print_generic(module))
            params = signature(source.read_text(), dialects=dialects)
            if host:
                stack_limit = HOST_STACK_BUFFER_LIMIT if manifest is None else None
                artifact = compile_host(source, compiled, len(params), timeout_s, profile=host_profile,
                                        stack_limit=stack_limit)
            else:
                _run_driver(manifest.compile, repo, values, timeout_s, env)
                if error := driver.check_compile_record(plan, compiled):
                    raise ValueError(f"{program.name}: {error}")
                outcome = Outcome(program.name, "whole_phase", {}, True)
                forbidden.fail_outcome(outcome, compiled, policy, plan)
                if not outcome.passed:
                    raise ValueError(outcome.detail)
                record = json.loads((compiled / "compile.json").read_text())
                if manifest.host_compilation == "merlin":
                    finish_host_graph(compiled, record, tools, source_text=source.read_text(), timeout=timeout_s)
                    (compiled / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
                artifact = link_input(compiled, record, parameter_count=len(params), target_triple=host_profile.target_triple,
                                      object_flags=host_profile.object_flags,
                                      compatible_triples=host_profile.compatible_triples)
            objects.append(_phase_object(tools, artifact, phase, i))
            phases.append((params, layouts))
        harness, arguments = write_harness(out, admitted, repeats or {}, inputs or {}, phases,
                                           cycle_reader=host_profile.cycle_reader, storage_type=storage_type)
        elf = out / "session.elf"
        host = any(p["executor"] == "host" for p in placements)
        shared_host = manifest is not None and manifest.host_compilation == "merlin"
        use_merlin_runtime = shared_host or manifest is None
        if use_merlin_runtime:
            link_inputs = host_link_inputs(host_profile, include_device=shared_host)
        else:
            link_inputs = host_profile.link_inputs if host else host_profile.device_link_inputs
        if error := tools.link([harness, arguments, *objects], elf, host=host and not use_merlin_runtime,
                               link_inputs=link_inputs):
            raise RuntimeError(f"session link: {error}")
    outcome = Outcome("session", "session", {}, False)
    with runner.hold(label="execute OOT graph"):
        runner.execute(tools, [Job(elf, out, target, outcome)], timeout_s)
    if not outcome.passed:
        raise RuntimeError(f"session execution: {outcome.detail}")
    arrays = read_outputs(out / f"{runner.name}.log", admitted.programs[-1])
    np.savez(out / "outputs.npz", **{f"result{i}": value for i, value in enumerate(arrays)})
    (out / "session.json").write_text(json.dumps({
        "schema": "merlin.runtime.native_session.v1", "engine": runner.name, "fidelity": runner.fidelity,
        "engine_build": choice.engine_build, "elf_sha256": file_sha256(elf), "cycles": outcome.cycles,
        "phases": placements,
        "bindings": admitted.bindings, "outputs": "outputs.npz",
    }, indent=2) + "\n")
    return arrays
