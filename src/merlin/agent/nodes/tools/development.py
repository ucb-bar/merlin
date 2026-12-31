"""Bounded, read-only guidance and repeatable development measurements."""

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from merlin.agent.coordination import PHASES, TOPICS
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
            Action("development_team", "Read peer activity and integrations. Provide topic and phase together to update your status.",
                   (), (Param("topic", "str", ", ".join(TOPICS)), Param("phase", "str", ", ".join(PHASES))),
                   job="team", requires_bound=("assignment", "_team")),
            Action("development_guides", "List applicable optimization guides, or read one by its ID.",
                   ("guides",), (Param("id", "str", "guide ID, omitted to list the available guides"),)),
            Action("development_choices", "List legal dispatch choices for a visible full-model capture.",
                   ("choices",), (Param("catalog", "path", "bound development dispatch catalog", required=True),
                                  Param("witness_catalog", "path", "bound public dispatch examples"),
                                  Param("site", "str", "placement site ID, omitted for the summary"),
                                  Param("page", "int", "zero-based page of programs, site choices or residency edges"),
                                  Param("program", "str", "program name from the model or public examples")),
                   requires_bound=("catalog",)),
            Action("development_replay", "Compile one assigned development case, check its output and estimate cycles.",
                   ("replay",), (Param("repo", "path", "compiler checkout (defaults to the workspace)", positional=True),
                                 Param("case", "str", "assigned case ID", required=True),
                                 Param("timing", "path", "bound public timing panel"),
                                 Param("inspect_transfers", "bool", "verify direct window transfers and profile input reuse"),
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
            Action("development_results", "Collect a batch of replay summaries with a shared wait deadline.", (),
                   (Param("jobs", "list", "1 to 12 development job IDs", required=True),
                    Param("wait_s", "int", "total wait in seconds, zero to poll")), job="results",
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
    choices.add_argument("--page", type=int, default=0)
    choices.add_argument("--program")
    choices.set_defaults(func=_choices)
    replay = commands.add_parser("replay")
    replay.add_argument("repo", nargs="?", type=Path, default=Path.cwd())
    replay.add_argument("--case", required=True)
    replay.add_argument("--timing", type=Path)
    replay.add_argument("--out", type=Path)
    replay.add_argument("--inspect-transfers", action="store_true")
    replay.add_argument("--panel", type=Path)
    replay.add_argument("--bundle", type=Path)
    replay.add_argument("--assignment", required=True, type=Path)
    replay.set_defaults(func=_replay)
    witness = commands.add_parser("witness")
    witness.add_argument("repo", nargs="?", type=Path, default=Path.cwd())
    witness.add_argument("--case", required=True)
    witness.add_argument("--timing", type=Path, required=True)
    witness.add_argument("--assignment", type=Path, required=True)
    witness.add_argument("--library", action="store_true")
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


def _distinct_routes(rows):
    """Show one example of each strategy before more windows of the same kind."""
    first, rest = {}, []
    for row in rows:
        params = row.get("signature", row).get("parameters", {})
        key = (row["unit"], row.get("signature", row).get("mapping"), tuple(sorted(params)), params.get("retain"))
        if key in first:
            rest.append(row)
        else:
            first[key] = row
    return [*first.values(), *rest]


def _choices(args):
    from collections import Counter

    from merlin.oot.repository.dispatch_catalog import choices
    from merlin.oot.repository.forms import DIRECT_CONVOLUTION, host_gaps, required_form

    page = getattr(args, "page", 0)
    if page < 0:
        print("Use a nonnegative page.")
        return 2
    routes_page = slice(12 * page, 12 * (page + 1))
    covers_page = slice(4 * page, 4 * (page + 1))
    try:
        witness_catalog = getattr(args, "witness_catalog", None)
        catalogs = [args.catalog, *([witness_catalog] if witness_catalog else [])]
        records = [(path.parent, json.loads(path.read_text())) for path in catalogs]
        programs = {}
        for directory, record in records:
            for name in record["programs"]:
                if name in programs:
                    raise ValueError("ambiguous public program name")
                programs[name] = (directory, record)
        if not args.program and not args.site and len(programs) > 1:
            # The catalog already contains the counts. Avoid loading every
            # search graph or truncating a multi-model JSON response.
            result = {}
            names = list(programs)
            start, stop = 24 * page, 24 * (page + 1)
            for name in names[start:stop]:
                _, record = programs[name]
                entry = record["programs"][name]
                counts = {k: entry[k] for k in ("source_sites", "device_sites", "host_sites",
                                                "candidate_regions", "queued_trials") if k in entry}
                result[name] = {**counts, "page": page, "has_next_page": stop < len(names)}
            print(json.dumps(result))
            return 0
        if page and not (args.program or args.site):
            print("{}")
            return 0
        if args.site and args.program is None and len(programs) > 1:
            print(json.dumps({"detail": "Pass a program name from development_choices() to inspect its site."}))
            return 2
        names = (args.program,) if args.program else tuple(programs)
        prepared = {}
        for name in names:
            directory, record = programs[name]
            entry = record["programs"][name]
            prepared[name] = (entry, *choices(directory, record, name))
    except (OSError, ValueError, RuntimeError, KeyError):
        print("Could not read the prepared development model's dispatch catalog.")
        return 2
    result = {}
    for program, (entry, options, search) in prepared.items():
        rows = search["alternatives"]
        selected = set(search["baseline"])
        blocked = [row for row in search["refusals"] if row["code"] == "backend_capability"]
        routes = [row["signature"] for row in rows if row["unit"] != "host"] + blocked

        edges = [row for row in options if row["kind"] == "residency"]
        report = {
            "blocked_forms": Counter(map(required_form, blocked)),
            "program_key": search["program_key"],
            "sites": entry["source_sites"],
            "baseline_dispatches": sum(row["id"] in selected and row["unit"] != "host" for row in rows),
            "device_alternatives": sum(row["unit"] != "host" for row in rows),
            "grouped_alternatives": Counter(key for row in rows if len(row["sites"]) > 1
                                            for key in row["signature"].get("parameters", {})),
            "refusals": Counter(row["code"] for row in search["refusals"]),
            "complete_for_candidates": all(component["complete_for_candidates"] for component in search["components"]),
            "queued_trials": len(search["trial_queue"]),
            "design_schedule_alternatives": Counter(key for row in routes for key in row.get("parameters", {})
                                                   if key in {"direct_convolution", "retain", "row_stack", "column_stack",
                                                              "batch_products", "row_batches", "scale", "elementwise", "moves"}),
            "tile_residency_count": len(edges),
            "page": page,
        }
        gaps = host_gaps(search, cover="baseline") if not args.site else []
        if gaps:
            report["host_gaps"] = gaps[routes_page]
        paths = [edge for edge in search.get("source_connections", ())
                 if not args.site or any(r["site"] == args.site for r in edge["producers"] + edge["consumers"])]
        report["source_connections"] = len(paths)
        reductions = search.get("host_reductions", ())
        report["host_reductions"] = len(reductions)
        if args.program and not args.site:
            report["reductions_to_check"] = reductions[routes_page]
        if args.program or args.site:
            report["connections_to_check"] = paths[routes_page]
        if not args.site:
            report["tile_residency"] = edges[routes_page]
            report["has_next_page"] = max(len(edges), len(gaps)) > routes_page.stop
        if args.site:
            component = next((row for row in search["components"] if args.site in row["sites"]), None)
            region_choices = {row["region"]: row["choice"] for row in options if row["kind"] == "region"}
            alternative_rows = [row for row in rows if args.site in row["sites"]]
            alternative_rows.sort(key=lambda row: (-len(row["sites"]),
                                                    "row_batches" not in row["signature"].get("parameters", {})))
            report["site_alternatives"] = len(alternative_rows)
            alternative_rows = _distinct_routes(alternative_rows)
            needs_lowering = _distinct_routes([row for row in blocked if args.site in row["sites"]])
            report["blocked_alternatives"] = len(needs_lowering)
            report["has_next_page"] = max(len(alternative_rows), len(needs_lowering)) > routes_page.stop
            report["requires_backend_support"] = [
                {**{key: row[key] for key in ("mapping", "ops", "parameters")},
                 "form": required_form(row),
                 **({"schedule": DIRECT_CONVOLUTION} if DIRECT_CONVOLUTION in row["parameters"] else {})}
                for row in needs_lowering[routes_page]
            ]
            report["alternatives"] = [
                {"id": row["id"], "sites": row["sites"], "unit": row["unit"],
                 **({"choice": region_choices[row["id"]]} if row["id"] in region_choices else {}),
                 "mapping": row["signature"].get("mapping"),
                 **({"work": row["work"]} if "work" in row else {}),
                 **{k: row["signature"][k] for k in ("concat_bytes", "insert_before_first")
                    if k in row["signature"]},
                 "parameters": row["signature"].get("parameters", {})}
                for row in alternative_rows[routes_page]
            ]
            if component:
                sites = component["sites"]
                report["component_first_site"] = sites[0]
                report["component_covers"] = {
                    "listed": len(component["options"]), "total": component.get("total_covers"),
                    "complete": component["complete_for_candidates"],
                }
                key = (component["class"], component["baseline"])
                representative = next(c for c in search["components"] if (c["class"], c["baseline"]) == key)
                choice_ids = {row["option"]: row["choice"] for row in options
                              if (row.get("class"), row.get("baseline")) == key
                              and row.get("sites", representative["sites"]) == sites}
                trials = [row for row in search["trial_queue"] if (row["class"], row["baseline"]) == key]
                report["covers"] = [
                    {**{k: trial[k] for k in ("option", "fusion_modes", "device_dispatch_delta",
                                              "device_op_delta", "concat_bytes") if k in trial},
                     "selection": component["options"][trial["option"]],
                     **({"choice": choice_ids[trial["option"]]} if trial["option"] in choice_ids else {})}
                    for trial in trials[covers_page]
                ]
                report["has_next_page"] |= len(trials) > covers_page.stop
                report["baseline_component"] = component["options"][component["baseline"]]
                if len(search["baseline"]) <= 64:
                    report["baseline"] = search["baseline"]
        report["has_next_page"] |= len(paths) > routes_page.stop
        if args.program and not args.site:
            report["has_next_page"] |= len(reductions) > routes_page.stop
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
    from merlin.compiler.placement.geometry import window_panels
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
        manifest = load(args.repo)
        design = load_design(design_path(manifest.target))
        if functional:
            (_, program, _), = load_cases(functional[0], "functional", design=design, names=[args.case])
        elif timing:
            (_, program, _), = load_cases(args.timing, "performance", design=design, family=timing["family"],
                                          names=[args.case])
        else:
            raise ValueError("choose a public witness from this worker's assignment")
        prepared = FrontendProgram.from_prepared_ir(program.name, program.text, captured=program.captured)
        controls = hooks.load(args.repo, manifest)
        if controls.problems:
            raise ValueError("the compiler hooks could not be read")
        lowered = lower_prepared(prepared, [design], controls.plan, bundle=program.bundle,
                                 outlined=True, supports_region=lambda region: forms.supports_region(manifest, region))
        placed = PlacedProgram(lowered.text, design, dialects=prepared.dialects)
        dispatches = placed.contracts()
        partitions, adapters, panels = {}, {}, {}
        for index, dispatch in enumerate(placed.dispatches):
            if dispatch.schedule == "direct_convolution":
                _, _, tile_k = design.software["mappings"][dispatch.mapping]["tile"]
                conv = dispatch.window()
                partitions[index] = conv.window.channel_partition(tile_k)
                panels[index] = window_panels(design, dispatch.mapping, conv)
                if args.library:
                    from merlin.compiler.target.common.movement.window_groups import window_panels as groups

                    try:
                        choices = groups(design, dispatch.mapping, conv.window, conv.filters)
                    except ValueError as exc:
                        panels[index]["window_group_refusal"] = str(exc)
                    else:
                        panels[index]["groups_after_row_limits"] = [
                            {"m_tiles": p.rows, "n_tiles": p.columns} for p in choices
                        ]
                ports = {}
                for name, value, order in zip(("image", "weight"), dispatch.call.operands[:2],
                                              (conv.image_permutation, conv.weight_permutation), strict=True):
                    shape = value.type.get_shape()
                    ports[name] = {"placed": shape, "adapter_permutation": order,
                                   "device": tuple(shape[i] for i in order) if order else shape}
                adapters[index] = ports
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Could not inspect the public witness. {exc}")
        return 2
    witness = {"case": args.case, "dispatches": dispatches, "mlir": lowered.text}
    if partitions:
        witness["channel_partitions"] = partitions
        witness["window_inputs"] = adapters
        witness["output_panels_per_image"] = panels
        witness["entry_weight_layouts"] = lowered.record["normalized"]["weight_layouts"]
    print(json.dumps(witness))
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
        if getattr(args, "inspect_transfers", False):
            if not timing or timing["family"] != "convolution":
                raise ValueError("choose an assigned public convolution witness")
            timing = {**timing, "require_dispatch": timing.get("require_dispatch") or "direct_convolution"}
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
                       if timing is not None or check["passed"] is None
                       or check["detail"].startswith("dispatch command evidence:") else {})}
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
