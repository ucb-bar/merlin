"""Expand one public study against the selected design's evaluator capabilities."""

from __future__ import annotations

import json
import os
from pathlib import Path

from merlin.agent.config import (
    DEFAULT_FEEDBACK_LEVEL, ConfigError, _merge_settings, _settings_stack, run_variants, validate_feedback,
)
from merlin.agent.nodes.tools import TOOLS
from merlin.agent.experiments import resolve
from merlin.common.paths import repo_root

_DEFAULTS = Path(__file__).with_name("defaults")
_STARTS = {
    "compiler": "fresh",
    "team": "fresh",
    "levels": "fresh",
    "smoke": "fresh",
    "coordination": "frozen",
    "scheduling": "generated",
    "scheduling-ablation": "generated",
    "library": "generated",
}
_CONTROLS = {"arms", "cpu_budget", "authoring_seconds", "repeats", "output"}


def _validate(raw):
    kind = raw["experiment"]
    if not isinstance(kind, str) or kind not in _STARTS:
        raise ConfigError(f"unknown experiment {kind!r}. Choose from {', '.join(_STARTS)}")
    required = _CONTROLS | {"experiment", "start"}
    if _STARTS[kind] == "generated":
        required.update(("development", "held_out"))
    optional = {"team": {"allocation"}, "coordination": {"authors"}}.get(kind, set())
    optional.add("exclude_hw_ctrl")
    if type(raw.get("exclude_hw_ctrl", False)) is not bool:
        raise ConfigError("exclude_hw_ctrl must be true or false")
    if missing := required - raw.keys():
        raise ConfigError(f"missing experiment fields {sorted(missing)}")
    if extra := raw.keys() - required - optional:
        raise ConfigError(f"unknown experiment fields {sorted(extra)}")
    if raw["start"] != _STARTS[kind]:
        raise ConfigError(f"{kind} requires start: {_STARTS[kind]}")
    for field in ("cpu_budget", "authoring_seconds", "repeats"):
        if type(raw[field]) is not int or raw[field] < 1:
            raise ConfigError(f"{field} must be a positive integer")
    if not isinstance(raw["arms"], list) or not raw["arms"]:
        raise ConfigError("arms must be a nonempty list")
    for arm in raw["arms"]:
        keys = {"level", "with", "without", "run", "feedback", "feedback_level"}
        if not isinstance(arm, dict) or type(arm.get("level")) is not int or arm.keys() - keys:
            raise ConfigError(f"invalid experiment arm {arm}")
        for field in ("with", "without", "feedback"):
            values = arm.get(field, [])
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ConfigError(f"{field} must be a list of names")
            if len(set(values)) != len(values):
                raise ConfigError(f"duplicate name in arm.{field}")
    if raw.get("authors", "solo") not in ("solo", "delegated", "specialists"):
        raise ConfigError("authors must be solo, delegated or specialists")
    if raw.get("allocation", "adaptive") not in ("fixed", "adaptive"):
        raise ConfigError("allocation must be fixed or adaptive")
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


def _configure_authors(run, raw):
    if "allocation" in raw:
        policy = "auto-fixed" if raw["allocation"] == "fixed" else "auto"
        stage = {"specialists": policy, "max_concurrent_authors": 3}
    elif raw.get("authors") == "delegated":
        run["codex"]["helpers"] = 2
        return run
    elif raw.get("authors") == "specialists":
        run["budget"]["max_total_tokens"] //= 2
        stage = {"arms": 2, "focus": ["Improve dense contraction.", "Improve scaled readout."],
                 "case_tiers": [["dense-speed"], ["int8-readout-speed"]]}
    else:
        return run
    return _merge_settings(run, {"stages": {"performance": stage}})


def _dense(settings, raw, spec):
    from merlin.agent.dense_inputs import validate_dense_inputs
    from merlin.contracts import load_design

    cases = settings["preparation"]["dense_cases"]
    for split in ("development", "held_out"):
        cases[split]["cases"] = raw[split]
    validate_dense_inputs(cases, load_design(spec))
    for tier in settings["run"]["grader"]["tiers"]:
        argv = tier["argv"]
        if "@anchor" in argv:
            argv[argv.index("@anchor")] = raw["development"][0]


def treatments(settings):
    """Resolve each arm against its own task tools before any inputs are materialized."""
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
            raise ConfigError(f"duplicate experiment arm {grant.id}, use repeats for independent trials")
        seen.add(key)
        yield run, grant


def preview(settings):
    """Summarize the effective grants and gates without reading private inputs."""
    arms = []
    for run, grant in treatments(settings):
        tiers = run["grader"]["tiers"]
        arms.append({
            "id": grant.id,
            "tools": list(grant.names),
            "stages": {s["name"]: s["tiers"] for s in run["stages"]},
            "final": [tier["name"] for tier in tiers if tier.get("final")],
        })
    from merlin.contracts import load_design
    from merlin.contracts.isa.policy import restrictions

    design = load_design(repo_root() / "examples/designs" / settings["design"] / "spec")
    exclude = settings["run"].get("exclude_hw_ctrl", False)
    blocked = {rule.instruction for rule in restrictions(design, exclude_hw_ctrl=exclude)}
    rows = design.isa["instructions"]
    return {
        "compiler_use": {
            "exclude_hw_ctrl": exclude,
            "hw_ctrl": [row["id"] for row in rows if row.get("hw_ctrl")],
            "forbidden": [row["id"] for row in rows if row["id"] in blocked],
            "allowed": [row["id"] for row in rows if row["id"] not in blocked],
        },
        "study": settings["name"], "design": settings["design"], "start": settings["start"],
        "authoring_seconds": settings["authoring_seconds"], "cpu_budget": settings["cpu_budget"],
        "repeats": settings["repeats"], "runs": len(arms) * settings["repeats"],
        "output": settings["output"], "arms": arms,
        "model": settings["run"]["codex"]["model"],
        "effort": settings["run"]["codex"]["effort"],
    }


def expand(path, raw):
    kind = _validate(raw)
    target, file, evaluation = _evaluator(kind)
    template = "full" if kind == "compiler" else kind
    if evaluation["suite"] != "compiler-panels":
        template = "pilot"
    settings, sources = _settings_stack(_DEFAULTS / f"{template}.yaml")
    spec = os.path.relpath(file.parents[1] / "spec", path.parent)
    bindings = {"@spec": spec, "@library": os.path.relpath(repo_root() / "lib/transformations", path.parent),
                "@rtl": evaluation.get("rtl")}

    def bind(value):
        if isinstance(value, dict):
            return {key: bind(v) for key, v in value.items()}
        if isinstance(value, list):
            return [bind(v) for v in value]
        return bindings.get(value, value)

    settings = bind(settings)
    settings.update({key: raw[key] for key in sorted(_CONTROLS)}, name=path.stem, design=target)
    # A standalone level exposes only its selected compiler and tool bindings.
    if kind == "levels" and len(raw["arms"]) == 1:
        (selected, _), = treatments(settings)
        settings["run"] = selected
        settings.pop("runs")
        settings["arms"] = [{k: v for k, v in raw["arms"][0].items() if k != "run"}]
    run = settings["run"] = _configure_authors(settings["run"], raw)
    run.update(name=path.stem, design=target, exclude_hw_ctrl=raw.get("exclude_hw_ctrl", False))
    for variant in (run, *settings.get("runs", {}).values()):
        if "oot" in variant:
            variant["oot"]["target"] = target
    task = run.setdefault("task", {})
    task.setdefault("paths", {})["DESIGN"] = spec
    if template == "pilot":
        settings["preparation"], run["grader"] = _panel(evaluation, spec)
    if raw["start"] == "generated":
        _dense(settings, raw, file.parents[1] / "spec")
    settings["start"] = raw["start"]
    if "rtl" not in evaluation and template in ("team", "full", "smoke", "coordination"):
        raise ConfigError("the evaluator must name an RTL confirmation engine")
    for _, grant in treatments(settings):
        if "cca" in grant.names:
            inputs = task.setdefault("tool_inputs", {})
            inputs["cca"] = dict(target=spec, facts="$MERLIN_RTL_FACTS", expert_catalog="$MERLIN_EXPERT_CATALOG")
            settings["preparation"]["files"]["MERLIN_EXPERT_CATALOG"] = None
        if "schedule" in grant.names:
            task.setdefault("tool_inputs", {})["schedule"] = {"design": spec}
        if "transformations" in grant.names:
            task.setdefault("tool_inputs", {})["transformations"] = {"spec": spec}
    return settings, (path, *sources, file, Path(__file__))
