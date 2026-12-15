"""Lower grading programs with the candidate's plan before starting its compiler."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from xdsl.utils.exceptions import ParseError, VerifyException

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
    if getattr(manifest, "input", PREPARED) in PLACED_INPUTS and not (program.interface or forms.is_form(program.family)):
        from merlin.compiler.frontend.prepare import FrontendProgram
        from merlin.compiler.pipeline import lower_prepared
        from merlin.contracts import load_design

        try:
            path = design_path(manifest.target, program.design, env)
            design = load_design(path)
            if design.name != manifest.target:
                raise ValueError(f"{path} declares {design.name}, expected {manifest.target}")
            controls = hooks.load(repo, manifest)
            if controls.problems:
                raise hooks.HookRefusal([message for _, message in controls.problems])
            if (env or {}).get("MERLIN_REQUIRE_REUSABLE_PLAN", os.environ.get("MERLIN_REQUIRE_REUSABLE_PLAN")) == "1":
                if problem := hooks.production_plan_problem(controls.plan):
                    raise hooks.HookRefusal([problem])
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
        except (OSError, ValueError, ParseError, VerifyException) as exc:
            return f"interface lowering: {exc}"
        text = lowered.text
        candidates = None
        if lowered.dispatch_search is not None:
            search = source.parent / "dispatch-search.json"
            search_text = json.dumps(lowered.dispatch_search, indent=2) + "\n"
            search.write_text(search_text)
            candidates = str(search)
        context = source.parent / "context.json"
        context.write_text(json.dumps(hooks.context(controls, designs={design.name: str(path)},
                                                    recipe=recipe, candidates=candidates)) + "\n")
        values["context"] = str(context)
        env = {**(env or {}), designs.ENV: str(path)}
    elif getattr(manifest, "input", PREPARED) in PLACED_INPUTS:
        if program.design or program.family == "dispatch_tile":
            env = {**(env or {}), designs.ENV: str(design_path(manifest.target, program.design, env))}
        if program.bundle:
            if jail is not None and program.interface:
                # The compiler needs the numerical recipe, while the capture stores the oracle.
                context = source.parent / "context.json"
                design = design_path(manifest.target, program.design, env)
                settings = hooks.context(hooks.load(repo, manifest), recipe=hooks.recipe_of(program.bundle.path),
                                         designs={manifest.target: str(design)})
                context.write_text(json.dumps(settings) + "\n")
                values["context"] = str(context)
            else:
                values["bundle"] = str(program.bundle.path)
        if program.interface:
            try:
                from merlin.compiler.frontend import ir
                from merlin.compiler.interface import verify

                dialects = getattr(program.captured, "dialects", ())
                rows = forms.forms_of(text, dialects=dialects)
                if manifest.outlined_dispatches or any("body" in row for row in rows):
                    if any(row.get("body") == "structured" for row in rows):
                        verify(ir.parse(text, dialects=dialects))
                    if refused := hooks.refused_forms(manifest, rows):
                        return f"interface admission: compiler does not accept dispatches {refused[:3]}"
            except (ValueError, ParseError, VerifyException) as exc:
                return f"interface admission: {exc}"
            host_only = not rows
    source.write_text(text)
    error = invoke(command, repo, values, timeout_s, jail, env) if env is not None else invoke(
        command, repo, values, timeout_s, jail)
    if plan is not None and not error:
        error = check_compile_record(plan, out, host_only=host_only,
                                     interface_text=text if manifest.input in PLACED_INPUTS else None,
                                     interface_dialects=getattr(program.captured, "dialects", ()), timeout_s=timeout_s)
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
        (out / "input.interface.mlir").write_text(lowered.text)
        (out / "input.lowering.json").write_text(json.dumps(lowered.record, indent=2) + "\n")
        (out / "input.placement.json").write_text(json.dumps(lowered.placement, indent=2) + "\n")
        if search_text is not None:
            (out / "input.dispatch-search.json").write_text(search_text)
    return error
