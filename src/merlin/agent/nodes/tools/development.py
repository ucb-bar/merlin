"""Bounded, read-only guidance and repeatable development measurements."""

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.agent.nodes.tools.jobs import MAX_WAIT_S, SCRATCH_ENV
from merlin.agent.public_cases import selected as functional_case

if TYPE_CHECKING:
    from merlin.library import Prompt


REPLAY_INPUTS = ("assignment",)

TOOLS = (
    ToolSpec(
        name="development",
        summary="Read trait-matched optimization guides and replay assigned development cases.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action("development_guides", "List applicable optimization guides, or read one by its ID.",
                   ("guides",), (Param("id", "str", "guide ID, omitted to list the available guides"),)),
            Action("development_choices", "List legal dispatch choices for a visible full-model capture.",
                   ("choices",), (Param("catalog", "path", "bound development dispatch catalog", required=True),
                                  Param("witness_catalog", "path", "bound public dispatch examples"),
                                  Param("site", "str", "placement site ID, omitted for the summary"),
                                  Param("program", "str", "program name from the model or public examples")),
                   requires_bound=("catalog",)),
            Action("development_replay", "Compile one assigned development case, check its output and estimate cycles.",
                   ("replay",), (Param("repo", "path", "compiler checkout (defaults to the workspace)", positional=True),
                                 Param("case", "str", "assigned case ID", required=True),
                                 Param("timing", "path", "bound public timing panel"),
                                 Param("out", "out", "new workspace directory for the verified command-SCF receipt"),
                                 Param("panel", "path", "bound dense panel"),
                                 Param("bundle", "path", "bound dense bundle"),
                                 Param("assignment", "path", "worker assignment", required=True)),
                   background=True, requires_bound=REPLAY_INPUTS, workspace_repo=True,
                   bound_only=("panel", "bundle", "timing")),
            Action("development_checkpoint", "Queue unseen public witnesses on one frozen tree, optionally varying one declared knob.",
                   (), (Param("family", "str", "assigned family, omitted to interleave families"),
                        Param("explore", "bool", "automatically select a declared knob for a complete comparison"),
                        Param("knob", "str", "compare selected value to alternatives in its declared domain"),
                        Param("limit", "int", "total replays, 1 to 12, default scales with available job lanes")),
                   job="checkpoint", requires_bound=REPLAY_INPUTS),
            Action("development_status", "Inspect development jobs, sanitized failure graphs and provisional timings.", (),
                   (Param("job", "str", "job ID, omitted to list all jobs"),), job="status",
                   requires_bound=REPLAY_INPUTS),
            Action("development_witness", "Inspect input MLIR and the ABI of an assigned public witness.",
                   ("witness",), (Param("repo", "path", "compiler checkout (defaults to the workspace)", positional=True),
                                  Param("case", "str", "assigned case ID", required=True),
                                  Param("timing", "path", "bound public timing panel", required=True),
                                  Param("assignment", "path", "bound worker assignment", required=True)),
                   requires_bound=("timing", "assignment"), workspace_repo=True),
            Action("development_result", "Collect a background development result.", (),
                   (Param("job", "str", "job ID", required=True),
                    Param("wait_s", "int", f"wait up to {MAX_WAIT_S} seconds")), job="result",
                   requires_bound=REPLAY_INPUTS),
        ),
    ),
)


def register(commands):
    guides = commands.add_parser("guides")
    guides.add_argument("--id")
    guides.set_defaults(func=_guides)
    choices = commands.add_parser("choices")
    choices.add_argument("--catalog", required=True, type=Path)
    choices.add_argument("--witness-catalog", type=Path)
    choices.add_argument("--site")
    choices.add_argument("--program")
    choices.set_defaults(func=_choices)
    replay = commands.add_parser("replay")
    replay.add_argument("repo", nargs="?", type=Path, default=Path.cwd())
    replay.add_argument("--case", required=True)
    replay.add_argument("--timing", type=Path)
    replay.add_argument("--out", type=Path)
    replay.add_argument("--panel", type=Path)
    replay.add_argument("--bundle", type=Path)
    replay.add_argument("--assignment", required=True, type=Path)
    replay.set_defaults(func=_replay)
    witness = commands.add_parser("witness")
    witness.add_argument("repo", nargs="?", type=Path, default=Path.cwd())
    witness.add_argument("--case", required=True)
    witness.add_argument("--timing", type=Path, required=True)
    witness.add_argument("--assignment", type=Path, required=True)
    witness.set_defaults(func=_witness)


def guides_for(spec: Path) -> dict[str, "Prompt"]:
    from merlin.contracts import load_design
    from merlin.contracts.hardware.traits import derive
    from merlin.library import select

    return {guide.id: guide for guide in select(derive(load_design(spec)))}


def _guides(args):
    if not (spec := os.environ.get("MERLIN_OOT_DESIGN")):
        print("The run must supply a target design.")
        return 2
    guides = guides_for(Path(spec))
    if not args.id:
        print("\n".join(f"{guide.id}  {guide.title}" for guide in guides.values()))
        return 0
    if guide := guides.get(args.id):
        print(guide.body)
        return 0
    print("Guide unavailable for this design. Call development_guides() to list its guides.")
    return 2


def _choices(args):
    from collections import Counter

    from merlin.oot.repository.dispatch_catalog import _file, choices

    try:
        witness_catalog = getattr(args, "witness_catalog", None)
        catalogs = [args.catalog, *([witness_catalog] if witness_catalog else [])]
        records = [(path.parent, json.loads(path.read_text())) for path in catalogs]
        programs = {name: (directory, record) for directory, record in records for name in record["programs"]}
        if args.site and args.program is None and len(programs) > 1:
            print(json.dumps({"programs": list(programs), "detail": "Pass a program name to inspect its site."}))
            return 2
        names = (args.program,) if args.program else tuple(programs)
        prepared = {}
        for name in names:
            directory, record = programs[name]
            entry = record["programs"][name]
            discovery = json.loads(_file(directory, entry, "discovery").read_text()) if "discovery" in entry else {}
            prepared[name] = (entry, *choices(directory, record, name), discovery)
    except (OSError, ValueError, RuntimeError, KeyError):
        print("Could not read the prepared development model's dispatch catalog.")
        return 2
    result = {}
    for program, (entry, options, search, discovery) in prepared.items():
        rows = search["alternatives"]
        selected = set(search["baseline"])
        design_regions = [row for key in ("regions", "direct_convolutions", "grouped_products")
                          for row in discovery.get(key, ()) if row["parameters"]]
        report = {
            "program_key": search["program_key"],
            "sites": entry["source_sites"],
            "baseline_dispatches": sum(row["id"] in selected and row["unit"] != "host" for row in rows),
            "device_alternatives": sum(row["unit"] != "host" for row in rows),
            "grouped_alternatives": Counter(key for row in rows if len(row["sites"]) > 1
                                            for key in row["signature"]["parameters"]),
            "refusals": Counter(row["code"] for row in search["refusals"]),
            "complete_for_candidates": all(component["complete_for_candidates"] for component in search["components"]),
            "queued_trials": len(search["trial_queue"]),
            "design_schedule_alternatives": Counter(key for row in design_regions for key in row["parameters"]
                                                   if key in {"direct_convolution", "retain", "row_stack", "column_stack",
                                                              "batch_products", "row_batches", "scale"}),
            "tile_residency": [row for row in options if row.get("kind") == "residency"][:12],
        }
        if args.site:
            component = next((row for row in search["components"] if args.site in row["sites"]), None)
            region_choices = {row["region"]: row["choice"] for row in options if row["kind"] == "region"}
            alternative_rows = [row for row in rows if args.site in row["sites"]]
            alternative_rows.sort(key=lambda row: (-len(row["sites"]),
                                                    "row_batches" not in row["signature"].get("parameters", {})))
            report["site_alternatives"] = len(alternative_rows)
            site_ops = {min(row["ops"]) for row in rows if row["sites"] == [args.site]}
            admitted = {(tuple(row["ops"]), json.dumps(row["signature"].get("parameters", {}), sort_keys=True))
                        for row in alternative_rows}
            needs_lowering = [row for row in design_regions if site_ops.intersection(row["ops"])
                              and (tuple(row["ops"]), json.dumps(row["parameters"], sort_keys=True)) not in admitted]
            from merlin.oot.repository.forms import DIRECT_CONVOLUTION, region_form

            report["requires_backend_support"] = [
                {**{key: row[key] for key in ("mapping", "ops", "parameters")},
                 "form": region_form(row),
                 **({"schedule": DIRECT_CONVOLUTION} if DIRECT_CONVOLUTION in row["parameters"] else {})}
                for row in needs_lowering[:12]
            ]
            report["alternatives"] = [
                {"id": row["id"], "sites": row["sites"], "unit": row["unit"],
                 **({"choice": region_choices[row["id"]]} if row["id"] in region_choices else {}),
                 "mapping": row["signature"].get("mapping"),
                 "parameters": row["signature"].get("parameters", {})}
                for row in alternative_rows[:12]
            ]
            if component:
                sites = component["sites"]
                report["component_first_site"] = sites[0]
                key = (component["class"], component["baseline"])
                representative = next(c for c in search["components"] if (c["class"], c["baseline"]) == key)
                choice_ids = {row["option"]: row["choice"] for row in options
                              if (row.get("class"), row.get("baseline")) == key
                              and row.get("sites", representative["sites"]) == sites}
                report["covers"] = [
                    {"option": option, "selection": selection,
                     **({"choice": choice_ids[option]} if option in choice_ids else {})}
                    for option, selection in list(component["options"].items())[1:5]
                ]
                report["baseline_component"] = component["options"][component["baseline"]]
                if len(search["baseline"]) <= 64:
                    report["baseline"] = search["baseline"]
        result[program] = report
    print(json.dumps(result))
    return 0


def _timing_case(args, assignment):
    from merlin.common.digest import sha256_file

    timing = assignment.get("timing", {}).get(args.case)
    if timing is not None and (args.timing is None or sha256_file(args.timing) != assignment["timing_sha256"]):
        raise ValueError("the public timing witnesses changed after assignment")
    return timing


def _witness(args):
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared
    from merlin.contracts import load_design
    from merlin.oot.grading.input import design_path
    from merlin.oot.grading.panel import load_cases
    from merlin.oot.placement import PlacedProgram
    from merlin.oot.repository import forms, hooks
    from merlin.oot.repository.manifest import load

    try:
        assignment = json.loads(args.assignment.read_text())
        timing = _timing_case(args, assignment)
        functional = functional_case(assignment, args.case)
        if functional:
            (_, program, _), = load_cases(functional[0], "functional", names=[args.case])
        elif timing:
            (_, program, _), = load_cases(args.timing, "performance", family=timing["family"], names=[args.case])
        else:
            raise ValueError("choose a public witness from this worker's assignment")
        manifest = load(args.repo)
        design = load_design(design_path(manifest.target))
        prepared = FrontendProgram.from_prepared_ir(program.name, program.text, captured=program.captured)
        controls = hooks.load(args.repo, manifest)
        if controls.problems:
            raise ValueError("the compiler hooks could not be read")
        lowered = lower_prepared(prepared, [design], controls.plan, bundle=program.bundle,
                                 outlined=True, supports_region=lambda region: forms.supports_region(manifest, region))
        dispatches = PlacedProgram(lowered.text, design, dialects=prepared.dialects).contracts()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Could not inspect the public witness. {exc}")
        return 2
    print(json.dumps({"case": args.case, "dispatches": dispatches, "mlir": lowered.text}))
    return 0


def _replay(args):
    from merlin.oot.engines.drivers.activity import feedback
    from merlin.agent.nodes.tools.oot import HIDDEN_ENV, _without
    from merlin.common.digest import sha256_file
    from merlin.oot.grading import panel
    from merlin.oot.repository import command_scf

    try:
        assignment = json.loads(args.assignment.read_text())
        timing = _timing_case(args, assignment)
        functional = functional_case(assignment, args.case)
        if not functional and timing is None and args.case not in assignment["cases"]:
            print("Choose a case from this worker's assignment.")
            return 2
        if not functional and timing is None and (
            args.panel is None or args.bundle is None or sha256_file(args.panel) != assignment["panel_sha256"]
        ):
            print("The development catalog changed after assignment.")
            return 2
        saved = getattr(args, "out", None)
        if saved is not None and saved.exists():
            print("Choose a new directory for command evidence.")
            return 2
        exported = None
        with (tempfile.TemporaryDirectory(prefix="development-", dir=os.environ.get(SCRATCH_ENV) or None) as tmp,
              _without(HIDDEN_ENV)):
            common = {"names": [args.case], "fidelity": "cycle-approx", "timeout_s": 240, "jobs": 1,
                      "strict_timing": True, "runtime_evidence": True, "keep_artifacts": saved is not None}
            if functional:
                result = panel.grade(args.repo, functional[0], "functional", Path(tmp),
                                     require_dispatch=functional[1], **common)
            elif timing is None:
                result = panel.grade(args.repo, args.panel, "dense", Path(tmp), dense=args.bundle, **common)
            else:
                result = panel.grade(args.repo, args.timing.parent, "performance", Path(tmp), witness=True,
                                     require_reusable_plan=True, **timing, **common)
            if saved is not None:
                receipt = Path(tmp) / "candidate/000/compile" / command_scf.FILENAME
                if receipt.is_file():
                    command_scf.export_published(receipt, saved)
                    exported = saved / command_scf.FILENAME
    except (OSError, ValueError, RuntimeError, KeyError):
        print("Development replay could not start. Check the compiler manifest or ask the study operator to check its inputs.")
        return 2
    metrics = result.get("metrics") or {}
    profile = metrics.get("profile_by_program", {}).get(args.case) or {}
    print(json.dumps({
        "case": args.case, "passed": result["passed"],
        **({"command_scf_receipt": str(exported) if exported is not None else None} if saved is not None else {}),
        "checks": [{"name": check["name"], "passed": check["passed"],
                    **({"detail": check["detail"].replace(tmp, "<build>")[-1200:]}
                       if timing is not None or check["detail"].startswith("dispatch command evidence:") else {})}
                   for check in result["checks"]],
        "engine": metrics.get("engine"), "engine_build": metrics.get("engine_build"),
        "estimated_cycles": metrics.get("cycles_by_program", {}).get(args.case),
        "resources": profile.get("busy_cycles"),
        "activity": feedback(profile.get("activity")),
        "host_instruction_classes": profile.get("instruction_classes"),
        "unresolved": profile.get("unresolved", []),
        "guest_instructions": profile.get("instructions"),
        "target_commands": profile.get("target_commands"),
        "command_evidence": profile.get("dispatch_commands"),
        "weight_trace": profile.get("command_trace"),
    }))
    return 0 if result["passed"] else 1
