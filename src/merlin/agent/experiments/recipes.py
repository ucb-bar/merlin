"""Expand one public study against the selected design's evaluator capabilities."""

from __future__ import annotations

import json
import os
from pathlib import Path

from merlin.agent.config import (
    DEFAULT_FEEDBACK_LEVEL, ConfigError, _merge_settings, _read_settings, _settings_stack, excludes_hardware_control, run_variants, validate_feedback,
)
from merlin.agent.nodes.tools import TOOLS
from merlin.agent.experiments import LEVELS, resolve
from merlin.common.paths import repo_root

_DEFAULTS = Path(__file__).with_name("defaults")
_STARTS = {
    "compiler": "fresh",
    "team": "fresh",
    "levels": "fresh",
    "refinement": "frozen",
    "smoke": "fresh",
    "coordination": "frozen",
    "scheduling": "generated",
    "scheduling-ablation": "generated",
    "library": "generated",
    "convolution-library": "frozen",
}
_CONTROLS = {"configurations", "cpu_budget", "authoring_seconds", "repeats", "output"}


def _validate(raw):
    kind = raw["experiment"]
    if not isinstance(kind, str) or kind not in _STARTS:
        raise ConfigError(f"unknown experiment {kind!r}. Choose from {', '.join(_STARTS)}")
    required = _CONTROLS | {"experiment", "start"}
    if _STARTS[kind] == "generated" or kind == "convolution-library":
        required.update(("development", "held_out"))
    optional = {"team": {"allocation", "score", "max_concurrent_authors"}, "coordination": {"authors"}}.get(kind, set())
    optional.add("compiler")
    if "session_evaluation" in raw:
        value = raw["session_evaluation"]
        if kind not in ("compiler", "team", "levels", "refinement") or (type(value) is not bool and value != "fpga"):
            raise ConfigError("session_evaluation requires a boolean or fpga on a compiler study")
        optional.add("session_evaluation")
    if "historical_comparison" in raw:
        if kind not in ("compiler", "team", "levels", "refinement") or raw["historical_comparison"] != "reference":
            raise ConfigError("historical_comparison requires reference on a compiler study")
        optional.add("historical_comparison")
    excludes_hardware_control(raw)
    if missing := required - raw.keys():
        raise ConfigError(f"missing experiment fields {sorted(missing)}")
    if extra := raw.keys() - required - optional:
        raise ConfigError(f"unknown experiment fields {sorted(extra)}")
    if raw["start"] != _STARTS[kind]:
        raise ConfigError(f"{kind} requires start: {_STARTS[kind]}")
    for field in ("cpu_budget", "authoring_seconds", "repeats"):
        if type(raw[field]) is not int or raw[field] < 1:
            raise ConfigError(f"{field} must be a positive integer")
    if "max_concurrent_authors" in raw:
        limit = raw["max_concurrent_authors"]
        if type(limit) is not int or not 1 <= limit <= raw["cpu_budget"]:
            raise ConfigError("max_concurrent_authors must be a positive integer within cpu_budget")
    if not isinstance(raw["configurations"], list) or not raw["configurations"]:
        raise ConfigError("configurations must be a nonempty list")
    for arm in raw["configurations"]:
        keys = {"level", "with", "without", "run", "feedback", "feedback_level"}
        if not isinstance(arm, dict) or type(arm.get("level")) is not int or arm.keys() - keys:
            raise ConfigError(f"invalid experiment configuration {arm}")
        for field in ("with", "without", "feedback"):
            values = arm.get(field, [])
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ConfigError(f"{field} must be a list of names")
            if len(set(values)) != len(values):
                raise ConfigError(f"duplicate name in configuration.{field}")
        if kind in ("levels", "refinement"):
            if kind == "refinement" and arm["level"] < 3:
                raise ConfigError("refinement requires a shared optimized compiler profile")
            if arm["level"] not in LEVELS:
                raise ConfigError(f"unknown level {arm['level']}")
            if arm["level"] >= 3 and arm.get("run") != "optimized":
                raise ConfigError("EL3 and EL4 require the optimized compiler profile")
            if arm["level"] == 2 and arm.get("run") not in ("framework", "informed", "explorer"):
                raise ConfigError("EL2 requires the framework, informed or explorer compiler profile")
            if arm["level"] == 1 and arm.get("run") is not None:
                raise ConfigError("EL1 requires the native compiler profile")
    if raw.get("authors", "solo") not in ("solo", "delegated", "specialists"):
        raise ConfigError("authors must be solo, delegated or specialists")
    if raw.get("allocation", "adaptive") not in ("fixed", "adaptive"):
        raise ConfigError("allocation must be fixed or adaptive")
    if raw.get("score", "speedup") not in ("speedup", "peak_percent"):
        raise ConfigError("score must be speedup or peak_percent")
    return kind


def _evaluator(kind):
    designs = repo_root() / "examples/designs"
    selected = os.environ.get("MERLIN_EXPERIMENT_DESIGN")
    if selected and (Path(selected).name != selected or selected in (".", "..")):
        raise ConfigError("use --design with a design directory name")
    matches = []
    for file in sorted(designs.glob("*/sims/cycle-approx.json")):
        name = file.parents[1].name
        if selected and selected != name:
            continue
        config = json.loads(file.read_text())
        evaluation = config.get("evaluation", {})
        suite = evaluation.get("suite")
        if suite == "compiler-panels" or (kind == "smoke" and suite in ("image-panels", "profiled-panels")):
            if config["target"] != name:
                raise ConfigError(f"{file} names a different target")
            matches.append((name, file, evaluation))
    if not matches:
        raise ConfigError(f"no compatible evaluator for {kind} on {selected or 'the installed designs'}")
    if len(matches) != 1:
        raise ConfigError("choose --design from " + ", ".join(m[0] for m in matches))
    return matches[0]


def _panel(evaluation, spec):
    image = evaluation["suite"] == "image-panels"
    command, prefix = ("grade-images", "IMAGE") if image else ("grade-rv64-panel", "RV64")
    base = ["{python}", "-m", "merlin.oot"]
    grade = [*base, command, "--design", spec]
    baseline = f"MERLIN_{prefix}_BASELINE"
    held = f"MERLIN_{prefix}_QUALIFICATION"
    tiers = [
        dict(name="format", argv=[*base, "check", "--input", "merlin.placed", "--verdict"]),
        dict(name="functional", argv=[*grade, "--verdict"]),
        dict(name="speed", measure=True, argv=[*grade, "--baseline-env", baseline, "--verdict"]),
        dict(name="heldout", final=True, argv=[*grade, "--panel-env", held + "_PANEL",
                                              "--baseline-env", held + "_BASELINE", "--verdict"]),
    ]
    prep = {key: evaluation[key] for key in ("development", "qualification")}
    prep["files"] = evaluation["inputs"]
    hidden = [prep["development"], prep["qualification"], *prep["files"]]
    return prep, dict(snapshot=True, tiers=tiers, private_inputs=["$" + key for key in hidden])


def _coordination(run, design, authors):
    """Bind the active measures to the same spec probes used by the panel generators."""
    from merlin.testgen.workload.study_geometry import dense_probes, readout_probes

    stage, = run["stages"]
    measures = []
    for tier in run["grader"]["tiers"]:
        if not tier.get("measure") or tier["name"] not in stage["tiers"]:
            continue
        argv = tier["argv"]
        option = "--family" if "--family" in argv else "--kind"
        family = argv[argv.index(option) + 1]
        probes = {"dense": dense_probes, "int8-readout": readout_probes}.get(family)
        if not probes:
            raise ConfigError(f"no coordination probes for {family}")
        names = [key for mapping in sorted(design.software["mappings"]) for key in probes(design, mapping)]
        if not names:
            raise ConfigError(f"{design.name} has no supported {family} coordination probes")
        for name in names:
            argv.extend(["--case", name])
        measures.append(tier["name"])
    if not measures:
        raise ConfigError("coordination requires a measurement tier")
    stage["objective"].update(tier=measures[0], also=measures[1:])
    groups = [[name] for name in measures] if authors == "specialists" else [measures]
    stage.update(arms=len(groups), case_tiers=groups, focus=[f"Improve {', '.join(group)}." for group in groups])


def _configure_authors(run, raw):
    if "allocation" in raw or "max_concurrent_authors" in raw:
        # The normal study admits one independent owner per ready family,
        # bounded by the shared CPU pool. Limit width only in controlled comparisons.
        stage = {"specialists": "auto-fixed" if raw.get("allocation") == "fixed" else "auto"}
        if "max_concurrent_authors" in raw:
            stage["max_concurrent_authors"] = raw["max_concurrent_authors"]
        return _merge_settings(run, {"stages": {"performance": stage}})
    if raw.get("authors") == "delegated":
        run["codex"]["helpers"] = 2
    return run


def _explicit_cases(settings, raw, spec):
    from merlin.agent.case_inputs import case_inputs, validate_cases
    from merlin.contracts import load_design

    kind, cases = case_inputs(settings["preparation"])
    for split in ("development", "held_out"):
        cases[split]["cases"] = raw[split]
    validate_cases(kind, cases, load_design(spec))
    for tier in settings["run"]["grader"]["tiers"]:
        argv = tier["argv"]
        if "@anchor" in argv:
            argv[argv.index("@anchor")] = raw["development"][0]


def treatments(settings):
    """Resolve each configuration against its own task tools before any inputs are materialized."""
    variants = run_variants(settings)
    seen = set()
    for arm in settings["arms"]:
        variant = arm.get("run")
        if "run" in arm and (not isinstance(variant, str) or variant not in variants):
            raise ConfigError(f"expected a built-in run name, got {variant!r}")
        run = variants.get(variant, settings["run"])
        try:
            grant = resolve(
                arm["level"], add=arm.get("with", ()), drop=arm.get("without", ()),
                extra=[TOOLS[name] for name in run["task"].get("tools", ())],
                feedback=arm.get("feedback", ()),
                feedback_level=arm.get("feedback_level", DEFAULT_FEEDBACK_LEVEL),
            )
        except (KeyError, ValueError) as exc:
            raise ConfigError(str(exc)) from exc
        validate_feedback(
            grant.feedback, grant.feedback_level,
            cca_bound="cca" in grant.names,
            design_input=bool(run.get("oot", {}).get("design_input")),
            compiler_profile=run.get("compiler_profile"),
        )
        key = (grant.level.number, frozenset(grant.names), grant.feedback_level, frozenset(grant.feedback))
        if key in seen:
            raise ConfigError(f"duplicate experiment configuration {grant.id}, use repeats for independent trials")
        seen.add(key)
        yield run, grant


def preview(settings):
    """Summarize the effective grants and gates without reading private inputs."""
    configurations = []
    for run, grant in treatments(settings):
        tiers = run["grader"]["tiers"]
        configurations.append({
            "id": grant.id,
            "tools": list(grant.names),
            "stages": {
                s["name"]: [*s["tiers"], *(["<prepared timing families>"] if "timing_families" in s else [])]
                for s in run["stages"]
            },
            "final": [tier["name"] for tier in tiers if tier.get("final")],
            "replay_objective": run["grader"].get("replay_objective", False),
        })
    from merlin.contracts import load_design
    from merlin.contracts.isa.policy import restrictions

    design = load_design(repo_root() / "examples/designs" / settings["design"] / "spec")
    exclude = excludes_hardware_control(settings["run"])
    blocked = {rule.instruction for rule in restrictions(design, exclude_hw_ctrl=exclude)}
    rows = design.isa["instructions"]
    return {
        "compiler_use": {
            "hardware_control": "forbidden" if exclude else "allowed",
            "hw_ctrl": [row["id"] for row in rows if row.get("hw_ctrl")],
            "forbidden": [row["id"] for row in rows if row["id"] in blocked],
            "allowed": [row["id"] for row in rows if row["id"] not in blocked],
        },
        "study": settings["name"], "design": settings["design"], "start": settings["start"],
        "authoring_seconds": settings["authoring_seconds"], "cpu_budget": settings["cpu_budget"],
        "repeats": settings["repeats"], "runs": len(configurations) * settings["repeats"],
        "output": settings["output"], "configurations": configurations,
        "model": settings["run"]["codex"]["model"],
        "effort": settings["run"]["codex"]["effort"],
    }


def expand(path, raw):
    kind = _validate(raw)
    target, file, evaluation = _evaluator(kind)
    template = {"compiler": "full", "refinement": "levels"}.get(kind, kind)
    if evaluation["suite"] != "compiler-panels":
        template = "pilot"
    peak_team = template == "team" and raw.get("score") == "peak_percent"
    name = "team-peak" if peak_team else template
    settings, sources = _settings_stack(_DEFAULTS / f"{name}.yaml")
    if kind == "refinement":
        # Inherit the entire construction objective, including application-derived
        # families. Only the starting compiler and the clock boundary change.
        stage, = settings["run"]["stages"]
        stage.update(name="performance", grade_seed=True)
        settings["qualify_seed_before_authoring"] = True
    if template == "coordination":
        # A focused continuation grades only its declared stage. Inherited full-study
        # tiers would otherwise require unrelated reference compilers and timings.
        grader = settings["run"]["grader"]
        active = set(settings["run"]["stages"][0]["tiers"])
        grader["tiers"] = [tier for tier in grader["tiers"] if tier["name"] in active]
    if peak_team:
        # Both the single-author and team studies use the same peak measurements.
        peak = _DEFAULTS / "peak.yaml"
        overlay = _read_settings(peak)
        overlay.pop("extends")
        settings = _merge_settings(settings, overlay)
        sources = (*sources, peak)
        for stage in settings["run"]["stages"]:
            if "objective" in stage:
                stage["objective"].pop("minimums", None)
    if (template == "levels" or peak_team) and evaluation.get("rtl"):
        # Evidence for a dispatch must be independent of which historical
        # comparisons the evaluator will perform after the compiler is frozen.
        checks = _DEFAULTS / "comparison-checks.yaml"
        overlay = _read_settings(checks)
        settings = _merge_settings(settings, overlay)
        private = settings["run"]["grader"]["private_inputs"]
        private.extend("$" + key for key in overlay["preparation"]["files"] if "$" + key not in private)
        for stage in settings["run"]["stages"]:
            stage["tiers"].extend(name for name in overlay["run"]["grader"]["tiers"] if name not in stage["tiers"])
        sources = (*sources, checks)
    if "historical_comparison" in raw:
        try:
            from merlin.oot.grading.archive import ARCHIVE_PATH
        except (OSError, ValueError) as exc:
            raise ConfigError(f"historical comparison unavailable: {exc}") from exc
        if file.parents[1].resolve() != ARCHIVE_PATH.parents[1]:
            raise ConfigError("the historical archive belongs to a different design")
        historical = _DEFAULTS / "historical.yaml"
        overlay = _read_settings(historical)
        settings = _merge_settings(settings, overlay)
        settings["run"]["grader"]["private_inputs"].extend("$" + key for key in overlay["preparation"]["files"])
        sources = (*sources, historical, ARCHIVE_PATH)
        if template == "levels" and not evaluation.get("rtl"):
            raise ConfigError("the comparison requires an RTL confirmation engine")
    if raw.get("session_evaluation"):
        if template == "pilot":
            raise ConfigError("session evaluation requires the compiler panel evaluator")
        session = _DEFAULTS / "session.yaml"
        overlay = _read_settings(session)
        if raw["session_evaluation"] == "fpga":
            tiers = overlay["run"]["grader"]["tiers"]
            link = tiers.pop("model-session")
            link["argv"] = [*link["argv"], "--link-only"]
            tiers["session-link"] = link
        settings = _merge_settings(settings, overlay)
        settings["run"]["grader"]["private_inputs"].extend("$" + key for key in overlay["preparation"]["files"])
        sources = (*sources, session)
    spec = os.path.relpath(file.parents[1] / "spec", path.parent)
    bindings = {"@spec": spec, "@library": os.path.relpath(repo_root() / "lib/transformations", path.parent),
                "@compiler_interface": os.path.relpath(
                    _DEFAULTS.parent.parent / "prompts/developer/compiler-interface.md", path.parent
                ),
                "@rtl": evaluation.get("rtl")}

    def bind(value):
        if isinstance(value, dict):
            return {key: bind(v) for key, v in value.items()}
        if isinstance(value, list):
            return [bind(v) for v in value]
        if value == "@layer_count" and value not in bindings:
            from merlin.contracts import load_design
            from merlin.oot.grading.families import layer_forms

            count = len(layer_forms(load_design(file.parents[1] / "spec")))
            if not count:
                raise ConfigError("the layer tier requires a supported signed-byte readout")
            bindings[value] = str(count)
        return bindings.get(value, value)

    settings = bind(settings)
    settings.update({key: raw[key] for key in sorted(_CONTROLS)}, name=path.stem, design=target)
    settings["arms"] = settings.pop("configurations")
    # A standalone level exposes only its selected compiler and tool bindings.
    if "runs" in settings and len(raw["configurations"]) == 1:
        (selected, _), = treatments(settings)
        settings["run"] = selected
        settings.pop("runs")
        settings["arms"] = [{k: v for k, v in raw["configurations"][0].items() if k != "run"}]
    run = settings["run"] = _configure_authors(settings["run"], raw)
    if template == "coordination":
        from merlin.contracts import load_design
        from merlin.testgen.workload import study_geometry

        _coordination(run, load_design(file.parents[1] / "spec"), raw.get("authors", "solo"))
        sources = (*sources, Path(study_geometry.__file__))
    if template == "team":
        from merlin.agent.nodes.tools.checkpoint import MAX_REPLAYS

        # One interactive lane alongside a bounded batch of independent public checks.
        run["codex"]["jobs"] = min(raw["cpu_budget"], MAX_REPLAYS + 1)
    hardware_control = "forbidden" if excludes_hardware_control(raw) else "allowed"
    run.update(name=path.stem, design=target, compiler={"hardware_control": hardware_control})
    for variant in (run, *settings.get("runs", {}).values()):
        if "oot" in variant:
            variant["oot"]["target"] = target
    task = run.setdefault("task", {})
    task.setdefault("paths", {})["DESIGN"] = spec
    if template == "pilot":
        settings["preparation"], run["grader"] = _panel(evaluation, spec)
    if "development" in raw:
        _explicit_cases(settings, raw, file.parents[1] / "spec")
    settings["start"] = raw["start"]
    if "rtl" not in evaluation and template in ("team", "full", "smoke", "coordination"):
        raise ConfigError("the evaluator must name an RTL confirmation engine")
    grants_used = [grant for _, grant in treatments(settings)]
    if not any("development" in grant.names for grant in grants_used):
        # An experiment without catalog inspection has no development backend
        # from which to publish choices. Its graders still use the same tests.
        unused = {"MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "MERLIN_DEVELOPMENT_WITNESS_CATALOG"}
        for key in unused:
            settings["preparation"]["files"].pop(key, None)
        grader = run["grader"]
        unused_inputs = {"$" + key for key in unused}
        grader["private_inputs"] = [path for path in grader.get("private_inputs", []) if path not in unused_inputs]
    for grant in grants_used:
        if "design" in grant.names:
            task.setdefault("tool_inputs", {})["design"] = {"spec": spec}
        if "expert_sources" in grant.names:
            task.setdefault("tool_inputs", {})["expert_sources"] = {"collection": "$MERLIN_EXPERT_SOURCES"}
            settings["preparation"]["files"]["MERLIN_EXPERT_SOURCES"] = None
        if "cca" in grant.names:
            inputs = task.setdefault("tool_inputs", {})
            inputs["cca"] = dict(target=spec, facts="$MERLIN_RTL_FACTS", expert_catalog="$MERLIN_EXPERT_CATALOG")
            settings["preparation"]["files"]["MERLIN_EXPERT_CATALOG"] = None
        if "schedule" in grant.names:
            task.setdefault("tool_inputs", {})["schedule"] = {"design": spec}
        if "transformations" in grant.names:
            task.setdefault("tool_inputs", {})["transformations"] = {"spec": spec}
    # A changed grant must invalidate old preparation receipts even when the YAML is unchanged.
    definitions = Path(__file__).parent
    grants = [definitions / "__init__.py", *sorted(definitions.glob("level*.py"))]
    return settings, (path, *sources, file, *grants, Path(__file__))
