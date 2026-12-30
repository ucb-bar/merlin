"""Lower grading programs with the candidate's plan before starting its compiler."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import sha256_text
from merlin.oot import designs
from merlin.oot.repository import forms, hooks
from merlin.oot.repository.driver import check_compile_record
from merlin.oot.repository.manifest import PLACED_INPUTS, PREPARED


def design_path(target, explicit=None, env=None) -> Path:
    selected = explicit or (env or {}).get(designs.ENV) or os.environ.get(designs.ENV)
    root = Path(selected) if selected else designs.root() / target
    return (root / "spec" if (root / "spec").is_dir() else root).resolve()


def compile_case(invoke, command, repo, plan, program, source, out, timeout_s, jail, env=None):
    """Invoke a compiler on one case and return its compile error, if any."""
    values = {"input": str(source), "out": str(out)}
    lowered, host_only, search_text = None, False, None
    manifest = getattr(plan, "manifest", None)
    text = program.text
    placed = getattr(manifest, "input", PREPARED) in PLACED_INPUTS
    needs_lowering = placed and not (program.interface or forms.is_form(program.family))
    profile = (env or {}).get("MERLIN_COMPILER_PROFILE", os.environ.get("MERLIN_COMPILER_PROFILE"))
    reusable = (env or {}).get("MERLIN_REQUIRE_REUSABLE_PLAN", os.environ.get("MERLIN_REQUIRE_REUSABLE_PLAN"))
    controls = None
    packs, adapter = (), None
    # Preplaced inputs skip lowering, but still compile with the candidate's policy.
    if needs_lowering or (placed and (profile or reusable == "1")):
        try:
            controls = hooks.load(repo, manifest)
            if controls.problems:
                raise hooks.HookRefusal([message for _, message in controls.problems])
            placement = controls.plan["placement"]
            if profile in hooks.WITHOUT_LIBRARY and controls.plan.get("transforms"):
                raise hooks.HookRefusal(["this condition excludes optional shared library passes"])
            if profile == "framework" and (placement.get("automatic") is not None or placement.get("shared_operands")):
                raise hooks.HookRefusal(["this condition uses basic placement without optional optimization policies"])
            if profile or reusable == "1":
                if problem := hooks.production_plan_problem(controls.plan):
                    raise hooks.HookRefusal([problem])
        except (OSError, ValueError) as exc:
            return f"compiler plan: {exc}"
    if needs_lowering:
        from merlin.compiler.frontend.prepare import FrontendProgram
        from merlin.compiler.pipeline import lower_prepared
        from merlin.contracts import load_design

        try:
            path = design_path(manifest.target, program.design, env)
            design = load_design(path)
            if design.name != manifest.target:
                raise ValueError(f"{path} declares {design.name}, expected {manifest.target}")
            recipe = hooks.recipe_of(program.bundle.path) if program.bundle else None
            if problems := hooks.admit_recipe(controls.schemes, recipe):
                raise hooks.HookRefusal(problems)
            prepared = FrontendProgram.from_prepared_ir(program.name, program.text, captured=program.captured)
            lowered = lower_prepared(prepared, [design], controls.plan, bundle=program.bundle,
                                     tile_recipe=recipe["recipe"] if recipe else None,
                                     structured=manifest.structured_dispatches,
                                     outlined=manifest.outlined_dispatches,
                                     supports_region=lambda region: forms.supports_region(manifest, region))
            if refused := hooks.refused_dispatches(manifest, lowered.text, dialects=prepared.dialects):
                raise hooks.HookRefusal([f"declare the emitted dispatch forms: {refused[:3]}"])
            host_only = lowered.placement["dispatches"] == 0
            text, schedule = lowered.text, lowered.program_schedule
            if manifest.outlined_dispatches and not host_only and prepared.program is not None:
                from merlin.compiler.frontend import ir
                from merlin.compiler.schedule import program as scheduling
                from merlin.runtime.packing import fold_weight_concats

                module = ir.parse(text, dialects=prepared.dialects)
                packs = fold_weight_concats(module, prepared.program)
                if packs:
                    from merlin.runtime.native import _phase_provenance

                    text = ir.print_generic(module)
                    schedule = scheduling.build(module)
                    adapter = _phase_provenance(lowered.text, text, source="input.placed.mlir", packs=packs)
            config = _context(controls, design, path, text, recipe, prepared.dialects,
                              schedule=schedule.text if schedule else None)
        except (OSError, ValueError, ParseError, VerifyException) as exc:
            return f"interface lowering: {exc}"
        candidates = None
        if lowered.dispatch_search is not None:
            search = source.parent / "dispatch-search.json"
            search_text = json.dumps(lowered.dispatch_search, indent=2) + "\n"
            search.write_text(search_text)
            candidates = str(search)
        context = source.parent / "context.json"
        context.write_text(json.dumps(config | {"dispatch_candidates": candidates}) + "\n")
        values["context"] = str(context)
        env = {**(env or {}), designs.ENV: str(path)}
    elif getattr(manifest, "input", PREPARED) in PLACED_INPUTS:
        dialects = getattr(program.captured, "dialects", ())
        if program.design or program.family == "dispatch_tile":
            env = {**(env or {}), designs.ENV: str(design_path(manifest.target, program.design, env))}
        if program.interface or manifest.outlined_dispatches:
            try:
                # The compiler needs the numerical recipe, while the capture stores the oracle.
                from merlin.compiler.frontend import ir
                from merlin.compiler.interface import verify
                from merlin.contracts import load_design

                rows = forms.forms_of(text, dialects=dialects)
                if manifest.outlined_dispatches or any("body" in row for row in rows):
                    if any(row.get("body") == "structured" for row in rows):
                        verify(ir.parse(text, dialects=dialects))
                    if refused := hooks.refused_forms(manifest, rows):
                        return f"interface admission: compiler does not accept dispatches {refused[:3]}"
                if manifest.outlined_dispatches or (jail is not None and program.bundle):
                    path = design_path(manifest.target, program.design, env)
                    recipe = hooks.recipe_of(program.bundle.path) if program.bundle else None
                    settings = _context(controls or hooks.load(repo, manifest), load_design(path), path, text, recipe, dialects)
                    context = source.parent / "context.json"
                    context.write_text(json.dumps(settings) + "\n")
                    values["context"] = str(context)
            except (ValueError, ParseError, VerifyException) as exc:
                return f"interface admission: {exc}"
            host_only = not rows
        if program.bundle and "context" not in values:
            values["bundle"] = str(program.bundle.path)
    source.write_text(text)
    if jail is not None:
        jail = jail.with_scratch(source.parent)
    error = invoke(command, repo, values, timeout_s, jail, env) if env is not None else invoke(
        command, repo, values, timeout_s, jail)
    if plan is not None and not error:
        selected_design = program.design or (env or {}).get(designs.ENV)
        error = check_compile_record(plan, out, host_only=host_only,
                                     interface_text=text if manifest.input in PLACED_INPUTS else None,
                                     interface_dialects=getattr(program.captured, "dialects", ()),
                                     design=selected_design, timeout_s=timeout_s,
                                     input_sha256=sha256_text(text), lowering=lowered.record if lowered else None,
                                     lowering_source="prepared_compilation" if lowered else None,
                                     input_adapter=adapter, jail=jail)
        if not error and manifest.host_compilation == "merlin":
            from merlin.infra.processes import ToolError
            from merlin.runtime.host_calls import finish_host_graph
            from merlin.runtime.toolchain import Tools, ToolsMissing

            record = json.loads((out / "compile.json").read_text())
            try:
                finish_host_graph(out, record, Tools.find(repo=repo), source_text=text, timeout=timeout_s)
            except (OSError, ValueError, ToolError, ToolsMissing, ParseError, VerifyException,
                    subprocess.TimeoutExpired) as exc:
                return f"host compilation: {exc}"
            (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    if not error and lowered is not None:
        if packs:
            (out / "input.placed.mlir").write_text(lowered.text)
            lowered.record["native_binding"] = {"adapter": adapter, "weight_packs": [asdict(p) for p in packs]}
        (out / "input.interface.mlir").write_text(text)
        (out / "input.lowering.json").write_text(json.dumps(lowered.record, indent=2) + "\n")
        placement = lowered.placement
        if lowered.dispatch_search:
            from merlin.compiler.placement.policy import fusion_activity
            from merlin.oot.repository.forms import host_gaps

            fusion = fusion_activity(lowered.dispatch_search)
            if fusion:
                placement = {**placement, "fusion": fusion}
            if placement["sites_by_placement"].get("host"):
                gaps = host_gaps(lowered.dispatch_search, cover="selected")
                if gaps:
                    placement = {**placement, "host_gaps": gaps}
        (out / "input.placement.json").write_text(json.dumps(placement, indent=2) + "\n")
        if schedule is not None:
            from merlin.compiler.schedule.program import FILENAME

            (out / f"input.{FILENAME}").write_text(schedule.text)
            if packs and lowered.program_schedule is not None:
                (out / f"input.placed.{FILENAME}").write_text(lowered.program_schedule.text)
        if search_text is not None:
            (out / "input.dispatch-search.json").write_text(search_text)
    return error


def _context(controls, design, path, text, recipe, dialects, *, schedule=None):
    dispatches = program_schedule = None
    if controls.manifest.outlined_dispatches:
        from merlin.oot.placement import PlacedProgram

        placed = PlacedProgram(text, design, dialects=dialects, schedule=schedule)
        dispatches, program_schedule = placed.contracts(), placed.schedule.record()
    return hooks.context(controls, designs={design.name: str(path)}, recipe=recipe,
                         dispatches=dispatches, program_schedule=program_schedule)
