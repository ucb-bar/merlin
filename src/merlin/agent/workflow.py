"""Derive compiler work from declared capabilities and evidence, without role tables."""

import dataclasses
import json
from pathlib import Path

from merlin.agent.config import ConfigError, GradeTier
from merlin.agent.priorities import service_window
from merlin.common.digest import sha256_file
from merlin.common.paths import env
from merlin.contracts import load_design


def automatic(value):
    return value == "auto" or value == "auto-fixed"


def inventory(design):
    """Capability discovery never implies a timed or executable implementation."""
    mappings = {}
    for name, spec in design.software["mappings"].items():
        reduction = spec["reduction"]
        mappings[name] = {
            "operation": spec["operation"],
            "tile": spec["tile"],
            "reduction": reduction,
            "retained_inputs": spec.get("retained_inputs", []),
            "readouts": sorted(
                design.software.get("readout_bindings", {}).get(name, {})
            ),
            "operand": design.numerics["reductions"][reduction].get("operand"),
        }
    return {
        "target": design.name,
        "design_sha256": design.sha256,
        "applications": [w["id"] for w in design.application["workloads"]],
        "mappings": mappings,
        "elementwise": sorted(design.software.get("elementwise_mappings", {})),
    }


def compute_evidence(report, path):
    """A matching shape corroborates geometry only. It cannot establish a MAC rate."""
    data = json.loads((path / "facts.json").read_text())
    if data["schema"] != "merlin.circt_facts" or data["design"] != report["target"]:
        raise ConfigError("RTL facts belong to a different design")
    return [
        {
            "id": fact["id"],
            "shape": fact["value"]["shape"],
            "count": fact["value"]["count"],
            "matching_tile_shapes": [
                name
                for name, row in report["mappings"].items()
                if row["tile"][:2] == fact["value"]["shape"]
            ],
        }
        for fact in data["facts"]
        if fact["kind"] == "compute" and "shape" in fact["value"]
    ]


def evidence(public_path, design):
    """Read only the public bundle census. Keep evaluation inputs out of author prompts."""
    from merlin.testgen.workload.study_timing import SCHEMA

    record = json.loads(public_path.read_text())
    if (
        record.get("schema") != SCHEMA
        or record.get("development") is not True
        or record.get("target") != design.name
        or record.get("design_sha256") != design.sha256
    ):
        raise ConfigError("public timing inputs do not describe the selected spec")
    manifest = public_path.parent / "bundle" / "bundle.json"
    if sha256_file(manifest) != record["bundle_sha256"]:
        raise ConfigError("the public timing bundle changed")
    entries = json.loads(manifest.read_text())["programs"]
    programs = {p["name"]: p for p in entries}
    if len(programs) != len(entries):
        raise ConfigError("duplicate public timing program")
    groups = {}
    seen = set()
    for name, cases in sorted(record["families"].items()):
        if (
            not name.isascii()
            or not name.replace("-", "_").isidentifier()
            or name in {"dense", "repair"}
            or not cases
            or len(set(cases)) != len(cases)
            or seen.intersection(cases)
            or set(cases) - programs.keys()
        ):
            raise ConfigError(f"invalid or overlapping public family {name!r}")
        seen.update(cases)
        rows = [programs[c] for c in cases]
        count = record.get("application_occurrences", {}).get(name)
        if count is not None and (type(count) is not int or count < 0):
            raise ConfigError("application frequency must be a nonnegative count")
        groups[name] = {
            "application_occurrences": count,
            "witnesses": len(rows),
            "operators": sorted(
                {
                    op
                    for p in rows
                    for op in p["aten_ops"]
                    if not op.startswith("aten._assert")
                }
            ),
            "ir_families": sorted({op for p in rows for op in p["census"]["families"]}),
            "max_results": max(len(p["results"]) for p in rows),
            "max_contractions": max(
                sum(
                    p["census"].get(k, 0)
                    for k in ("integer_contractions", "float_contractions")
                )
                for p in rows
            ),
        }
    if seen != programs.keys():
        raise ConfigError("public timing roster leaves unassigned programs")
    return groups


def _arg(tier, flag):
    return tier.argv[tier.argv.index(flag) + 1] if flag in tier.argv else None


def _readiness(tiers, families):
    """Only a family's own probes and shared prerequisites can admit provisional work.

    Whole-compiler sweeps test unrelated programs together. Keep them in the
    release ladder and out of worker-local decisions. Custom checks without
    declared coverage stay prerequisites for every family.
    """
    shared, dedicated = [], {}
    for t in tiers:
        if t.measure or t.final or t.advisory or t.exclusive or not t.gate_group:
            continue
        kind = _arg(t, "--kind")
        if kind == "functional":
            variable = _arg(t, "--panel-env")
            if variable and env(variable):
                record = json.loads(Path(env(variable)).read_text())
                names = {row["family"] for row in record["full_cases"].values()}
                if len(names) == 1 and names <= families.keys():
                    dedicated.setdefault(next(iter(names)), []).append(t.name)
        elif kind == "dense":
            dedicated.setdefault(kind, []).append(t.name)
        elif kind == "performance":
            dedicated.setdefault(_arg(t, "--family"), []).append(t.name)
        elif (_arg(t, "merlin.oot") in ("rtl-checks", "offload", "run")
              and (sweep := _arg(t, "--families")) and ("," in sweep or sweep == "layer")):
            # Generated probe sweeps cover compiler-wide paths, unlike the
            # pinned, per-family panels used for provisional tuning.
            continue
        else:
            shared.append(t.name)
    return shared, dedicated


def _public_gate(name, example):
    return GradeTier(
        f"{name}-ready",
        (
            "{python}",
            "-m",
            "merlin.oot",
            "grade-panel",
            "--kind",
            "performance",
            "--family",
            name,
            "--development-family",
            "--fidelity",
            "cycle-approx",
            "--panel-env",
            "MERLIN_DEVELOPMENT_TIMING_WITNESSES",
            "--runtime-evidence",
            "--require-reusable-plan",
            "--timeout",
            "90",
            "--verdict",
        ),
        example.cwd,
        timeout_s=example.timeout_s,
        gate_group="correctness",
    )


def _measurement(name, reference, *, peak):
    """Only speedup studies need a baseline for each discovered family."""
    return GradeTier(
        f"{name}-speed",
        ("{python}", "-m", "merlin.oot", "grade-panel", "--kind", "performance",
         "--family", name, "--runtime-evidence", "--require-reusable-plan",
         *(() if peak else ("--catalog-baseline",)),
         "--fidelity", "cycle-approx", "--timeout", "900", "--verdict"),
        reference.cwd,
        timeout_s=reference.timeout_s,
        measure=True,
    )


def prepared_scores(base, items):
    """Bind one common objective for all levels without granting authors access to the panels."""
    if len(items) != 1 or items[0].get("timing_families") != "prepared":
        raise ConfigError("timing_families requires one construction stage and a prepared panel")
    item = dict(items[0])
    item.pop("timing_families")
    objective = dict(item["objective"])
    if objective.get("metric") != "peak_percent":
        raise ConfigError("prepared timing families require a peak_percent objective")
    public = env("MERLIN_DEVELOPMENT_TIMING_WITNESSES")
    if not public:
        raise ConfigError("prepare MERLIN_DEVELOPMENT_TIMING_WITNESSES for the timing objective")
    design = load_design(base.inputs["DESIGN"])
    groups = evidence(Path(public), design)
    if not groups:
        raise ConfigError("no prepared public timing families")
    # Keep the separate dense proof and application objectives. Replace all
    # inherited family defaults, including any absent from this design.
    tiers = [t for t in base.tiers if not (
        t.measure and "grade-panel" in t.argv and _arg(t, "--kind") == "performance"
    )]
    reference = next((t for t in tiers if t.name == objective["tier"] and t.measure), None)
    if reference is None:
        raise ConfigError("prepared scores need a primary measurement outside the timing panel")
    scores = []
    for name, details in groups.items():
        tier = _measurement(name, reference, peak=True)
        tiers.append(tier)
        scores.append(tier.name)
        details.update(measure=tier.name, evidence_tiers=[])
    objective["also"] = [*objective.get("also", []), *scores]
    item.update(tiers=[*item["tiers"], *scores], objective=objective)
    expanded = dataclasses.replace(base, tiers=tuple(tiers))
    expanded.validate()
    report = dict(target=design.name, design_sha256=design.sha256, families=groups,
                  public_sha256=sha256_file(Path(public)))
    return expanded, [item], report


def _check_dense(design, dense, bundle):
    """A panel may predate a spec edit. Reconcile its actual operand contracts."""
    programs = {
        p["name"]: p
        for p in json.loads((bundle / "bundle.json").read_text())["programs"]
    }
    for name in dense["selected_cases"]:
        row = dense["cases"][name]
        mapping = design.software["mappings"][row["mapping"]]
        reduction = design.numerics["reductions"][mapping["reduction"]]
        m, k, n = row["shape_mkn"]
        program = programs["perf_" + name.replace(":", "_")]
        args, outputs = program["arguments"], program["results"]
        if (
            mapping["operation"] != "matmul"
            or len(args) != 2
            or len(outputs) != 1
            or [v["shape"] for v in args + outputs] != [[m, k], [k, n], [m, n]]
        ):
            raise ConfigError(f"incompatible contraction dimensions for {name}")
        for v, kind in zip(
            args + outputs, ("operand", "operand", "result"), strict=True
        ):
            fmt = design.numerics["formats"][reduction[kind]]
            if fmt["kind"] != "signed_integer" or v["dtype"] != f"i{fmt['bits']}":
                raise ConfigError(f"unsupported dense arithmetic for {name}")


def derive(base, items):
    """Expand the standard three-stage compiler protocol after input binding."""
    if len(items) != 3 or not items[0].get("early_tuning") or not items[1].get("team"):
        raise ConfigError(
            "automatic coordination needs correctness, tuning and application stages"
        )
    functional, team, model = map(dict, items)
    allocation = "fixed" if team.get("specialists") == "auto-fixed" else "adaptive"
    peak = team["objective"].get("metric") == "peak_percent"
    if peak != (model["objective"].get("metric") == "peak_percent"):
        raise ConfigError("team and model stages must use the same scoring protocol")
    inputs = base.bound("development")
    if not base.oot or "timing" not in inputs:
        raise ConfigError("prepare the spec and public development witnesses")
    design = load_design(base.inputs[base.oot.design_input])
    report = inventory(design)
    facts = base.bound("circt").get("facts")
    if facts:
        report["compute_evidence"] = compute_evidence(report, facts)
    groups = {}
    dense = {}
    if "panel" in inputs:
        if "bundle" not in inputs:
            raise ConfigError("dense replay requires its bundle")
        dense = json.loads(inputs["panel"].read_text())
        selected = dense["selected_cases"]
        mappings = sorted({dense["cases"][c]["mapping"] for c in selected})
        if (
            dense["target"] != design.name
            or not selected
            or set(mappings) - report["mappings"].keys()
        ):
            raise ConfigError("unavailable mapping in the dense performance panel")
        _check_dense(design, dense, inputs["bundle"])
        groups = {
            "dense": {
                "witnesses": len(selected),
                "mappings": mappings,
                "application_occurrences": sum(
                    dense["cases"][c].get(
                        "application_occurrences",
                        len(dense["cases"][c]["application_sites"]),
                    )
                    for c in selected
                ),
                "application_sites": sum(
                    len(dense["cases"][c]["application_sites"]) for c in selected
                ),
            }
        }
    groups.update(evidence(inputs["timing"], design))
    if not groups:
        raise ConfigError("no prepared public witnesses")
    public = set(groups)
    measures = {}
    for t in base.tiers:
        if not t.measure or "grade-panel" not in t.argv or t.final or t.advisory:
            continue
        kind = _arg(t, "--kind")
        if kind not in ("performance", "dense"):
            continue
        family = _arg(t, "--family") if kind == "performance" else kind
        if family in measures or family not in public:
            raise ConfigError(
                f"{family!r} needs one scored tier and matching public witnesses"
            )
        measures[family] = t
    if "dense" in groups and "dense" not in measures:
        raise ConfigError("the dense panel needs a score")
    reference = measures.get("dense", base.tiers[0])
    shared, dedicated = _readiness(base.tiers, groups)
    tiers = list(base.tiers)
    roles, early = {}, {}
    for name, details in groups.items():
        if name not in measures or (peak and name != "dense"):
            tier = _measurement(name, reference, peak=peak)
            if name in measures:
                tiers[tiers.index(measures[name])] = tier
            else:
                tiers.append(tier)
            measures[name] = tier
        if name == "dense" and not dedicated.get(name):
            raise ConfigError("a dense readiness gate is required")
        # A functional probe can start tuning, but it cannot certify the
        # public timing panel's layouts, shape range or reusable policy.
        if name != "dense" and not any(
            t.name in dedicated.get(name, ()) and _arg(t, "--kind") == "performance"
            and "--development-family" in t.argv for t in tiers
        ):
            gate = _public_gate(name, reference)
            tiers.append(gate)
            dedicated.setdefault(name, []).append(gate.name)
        early[name] = shared + dedicated[name]
        details.update(
            evidence_tiers=dedicated[name],
            readiness=early[name],
            measure=measures[name].name,
        )
        operators = details.get("operators", details.get("mappings", []))
        focus = ", ".join(operators[:8])
        roles[name] = {
            "goal": f"Optimize reusable {name} lowering for {focus}. Compare useful and padded work, DMA, local and DRAM intensity, host issue and occupancy. A service limit alone does not prove saturation. Preserve every observable result.",
            "measures": [measures[name].name],
        }
    gates = [t.name for t in tiers if t.gate_group]
    scores = [measures[name].name for name in groups]
    for item in (functional, team, model):
        # Preserve every original release obligation, including non-grouped checks.
        gates += [
            t
            for t in item["tiers"]
            if t not in gates
            and any(
                x.name == t and not x.measure and not x.final and not x.advisory
                for x in tiers
            )
        ]

    def objective(item, primary, others):
        declared = item["objective"]
        if peak:
            # Percentage points do not have a neutral value of 1.0 as speedup does.
            return dict(declared, tier=primary, minimums={}, also=others)
        floors = declared.get("minimums", {})
        return dict(declared, tier=primary, minimums={n: floors.get(n, 0.99) for n in others})

    functional.update(tiers=gates, early_specialists=early)
    team.update(
        experiment={**team.get("experiment", {}), "feedback_level": "profile"},
        specialists=roles,
        focus=[],
        tiers=gates + scores,
        objective=objective(team, scores[0], scores[1:]),
    )
    model.update(
        tiers=gates + scores + [model["objective"]["tier"]],
        objective=objective(model, model["objective"]["tier"], scores),
    )
    report.update(
        allocation=allocation,
        release_gates=gates,
        families=groups,
        public_sha256=sha256_file(inputs["timing"]),
        dense_sha256=sha256_file(inputs["panel"]) if dense else None,
        dense_design_sha256=dense.get("design_sha256"),
    )
    expanded = dataclasses.replace(base, tiers=tuple(tiers))
    expanded.validate()
    return expanded, [functional, team, model], report


def protocol(path):
    """A packaged campaign supplies runner and release obligations for a spec."""
    if not path.is_dir():
        return path
    if path.name != "spec" or len(path.parents) < 3:
        raise ConfigError("expected a design spec directory or a study file")
    from merlin.agent.experiments.recipes import _evaluator

    directory = path.parents[2] / "experiments"
    _, _, evaluation = _evaluator("smoke")
    study = directory / ("full/el3-team-no-cca.yaml" if evaluation["suite"] == "compiler-panels"
                         else "pilots/compiler-smoke.yaml")
    if not study.is_file():
        raise ConfigError(
            "no packaged compiler campaign for this spec. Inspect it with agent workflow"
        )
    from merlin.agent.config import load_config

    base = load_config(study.resolve())
    if not base.oot or base.inputs[base.oot.design_input].resolve() != path.resolve():
        raise ConfigError("the packaged campaign uses another spec")
    return study


def _timing_roster(directory, catalog):
    """Bind each case to one family and to its actual MLIR and operand bytes."""
    manifest = directory / "bundle" / "bundle.json"
    if sha256_file(manifest) != catalog.get("bundle_sha256"):
        raise ConfigError("timing manifest changed")
    programs = json.loads(manifest.read_text())["programs"]
    names = [name for rows in catalog["families"].values() for name in rows]
    if (len(names) != len(set(names)) or len(names) != len(programs)
            or set(names) != {row["name"] for row in programs}):
        raise ConfigError("every timing program must belong to exactly one family")
    identities = set()
    for row in programs:
        folder = (manifest.parent / row["dir"]).resolve()
        if not folder.is_relative_to(manifest.parent.resolve()):
            raise ConfigError("timing program outside the pinned bundle")
        identity = []
        for filename in ("model.mlir", "inputs.npz"):
            path = (folder / filename).resolve()
            digest = row["files"][filename]["sha256"]
            if not path.is_relative_to(folder) or sha256_file(path) != digest:
                raise ConfigError(f"timing program {filename} changed")
            identity.append(digest)
        identities.add(tuple(identity))
    if len(identities) != len(names):
        raise ConfigError("duplicate timing program and inputs")
    return set(names), identities


def _timing_split(public_path, directory, scored):
    public = json.loads(public_path.read_text())
    if public.get("study_panel_sha256") != scored.get("study_panel_sha256"):
        raise ConfigError("timing panels derive from different application plans")
    visible, examples = _timing_roster(public_path.parent, public)
    hidden, tests = _timing_roster(directory, scored)
    # A new operand draw still exposes the same compiled program to the author.
    if visible & hidden or {ir for ir, _ in examples} & {ir for ir, _ in tests}:
        raise ConfigError("public and scored timing cases overlap. Regenerate both timing panels.")
    return {name: len(rows) for name, rows in scored["families"].items()}


def _exposure(plan, counts):
    """Describe possible feedback. Only the run logs establish actual exposure."""
    witnesses = {k: row["witnesses"] for k, row in plan.workflow["families"].items()}
    scored = dict(counts)
    if "dense" in witnesses:
        scored["dense"] = witnesses["dense"]
    objectives = {n for stage in plan.stages if stage.objective for n in stage.objective.tiers}
    replays = {f"replay-{n}" for n in objectives} if plan.replay_objective else set()
    return {
        "development_witnesses": witnesses,
        "timing_feedback": scored,
        "selection_objectives": sorted(objectives),
        "selection_confirmations": sorted({n for stage in plan.stages for n in stage.confirm}),
        "frozen_objective_replays": sorted(replays),
        "final_only_tiers": [t.name for t in plan.held_out() if t.name not in replays],
    }


def _gate_overlap(gate):
    """Count exact IR reuse without inferring novelty from different case names."""
    cases = gate["full_cases"]
    selected = set(gate["selected"])
    remaining = cases.keys() - selected
    digests = {n: c["artifacts"].get("interface", {}).get("sha256") for n, c in cases.items()}
    known = {digests[n] for n in selected} - {None}
    return {
        "selected_count": len(selected),
        "additional_count": len(remaining),
        "additional_same_interface": sum(digests[n] in known for n in remaining),
        "missing_interface_digests": sum(not digest for digest in digests.values()),
    }


def pin(config, environment, *, experiment=None):
    """Pin the public plan and validate the corresponding private score ledger."""
    import os
    from unittest.mock import patch

    from merlin.agent import stages
    from merlin.agent.config import load_config, read_run_settings
    from merlin.oot.grading import measurement, panel

    settings = read_run_settings(config.path, variant=config.variant)
    if not any(automatic(row.get("specialists")) or "timing_families" in row
               for row in settings.get("stages", ())):
        return None
    with patch.dict(os.environ, environment):
        base = load_config(config.path, variant=config.variant)
        if experiment is not None:
            # Validate the permissions used at execution, including early tuning.
            base = dataclasses.replace(base, experiment=experiment)
        plan = stages.load(config.path, base)
        report = plan.workflow
        directory = Path(environment["MERLIN_STUDY_TIMING_PANEL"])
        catalog = json.loads((directory / "panel.json").read_text())
        if (
            catalog.get("design_sha256") != report["design_sha256"]
            or catalog.get("target") != report["target"]
            or catalog.get("development")
            or set(catalog["families"]) != set(report["families"]) - {"dense"}
            or any(not isinstance(names, list) or not names for names in catalog["families"].values())
        ):
            raise ConfigError(
                "public and scored timing families must match the selected spec"
            )
        counts = _timing_split(Path(environment["MERLIN_DEVELOPMENT_TIMING_WITNESSES"]), directory, catalog)
        pins = {}
        for name, details in report["families"].items():
            tier = plan.tier(details["measure"])
            if "--catalog-baseline" in tier.argv:
                path = panel.catalog_baseline(directory, name)
                mode = measurement.invocation_protocol(_arg(tier, "--invocation"), default_warm=True)
                panel.check_qualified_baseline(directory, name, path, protocol=mode)
                pins[name] = sha256_file(path)
        result = {"workflow": report, "catalog_baselines": pins, "scored_cases": counts}
        result["exposure"] = _exposure(plan, counts)
        for variable, label in (("MERLIN_FUNCTIONAL_PANEL", "functional_coverage"),
                                ("MERLIN_BIASED_CONVOLUTION_PANEL", "biased_coverage")):
            if variable not in environment:
                continue
            from collections import Counter

            from merlin.testgen.workload.functional_gate import require_complete

            gate = json.loads(Path(environment[variable]).read_text())
            require_complete(gate)
            if gate["target"] != report["target"] or gate.get("design_sha256") != report["design_sha256"]:
                raise ConfigError(f"{variable} does not match the selected spec")
            coverage = {}
            for name in gate["selected"]:
                case = gate["full_cases"][name]
                coverage.setdefault(case["family"], Counter())[case["placement"]] += 1
            result[label] = {
                "design_sha256": gate["design_sha256"],
                "selected": coverage,
                "full_count": len(gate["full_cases"]),
                **_gate_overlap(gate),
            }
        return result


def priority(workflow, metrics):
    """Prefer measured family timings and fall back to dedicated probes for queue hints."""
    result = {}
    for name, details in workflow["families"].items():
        gaps = []
        sensitivities = []
        tiers = details["evidence_tiers"]
        timed = details.get("measure")
        if timed and metrics.get(timed, {}).get("profile_by_program"):
            tiers = [timed]
        for tier in tiers:
            tier_metrics = metrics.get(tier, {})
            cycles = tier_metrics.get("cycles_by_program")
            lost = set(tier_metrics.get("lost_timing", ())) | set(tier_metrics.get("untimed", ()))
            for program, profile in tier_metrics.get("profile_by_program", {}).items():
                if program in lost or profile.get("timing_complete") is False:
                    continue
                row = profile.get("activity") or {}
                elapsed = cycles.get(program) if cycles is not None else row.get("cycles")
                if window := service_window(elapsed, row):
                    gaps.append(window.gap)
                    sensitivities.append(window.sensitivity)
        frequency = details.get("application_occurrences")
        weight = max(1, frequency or 0)
        result[name] = {
            "application_occurrences": frequency,
            "weighted_slack_cycles": weight * sum(gaps) / len(gaps) if gaps else None,
            "weighted_sensitivity_cycles": weight * sum(sensitivities) / len(gaps) if gaps else None,
            "witnesses": len(gaps),
            "mean_slack_cycles": sum(gaps) / len(gaps) if gaps else None,
        }
    return result


def order(names, scores):
    """Unprofiled work gets a discovery slot. Ties keep the declared order."""

    def key(name):
        family = scores[name]
        score = family.get("weighted_slack_cycles", family["mean_slack_cycles"])
        # A family can warrant attention for either reason. Never credit a
        # hypothetical demand reduction as an additional measured saving.
        if score is not None:
            score = max(score, family.get("weighted_sensitivity_cycles") or 0)
        return (score is not None, -(score or 0))

    return sorted(names, key=key)
