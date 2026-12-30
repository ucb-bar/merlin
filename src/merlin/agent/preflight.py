"""Pin and validate the inputs to a prepared compiler study."""

import json
import os
from pathlib import Path
from string import ascii_uppercase
from unittest.mock import patch

from merlin.agent.config import ConfigError, read_run_settings, read_settings, settings_base, settings_digest
from merlin.agent.study import load_study
from merlin.api import load_bundle
from merlin.common import paths
from merlin.common.digest import sha256_bytes, sha256_file
from merlin.common.text import identifier
from merlin.verification.numerical import phase_inputs as _phase_inputs

BUNDLE_VARIABLES = ("MERLIN_DEVELOPMENT_BUNDLE", "MERLIN_QUALIFY_BUNDLE")
PANEL_VARIABLES = {
    "MERLIN_FUNCTIONAL_PANEL": None,
    "MERLIN_BIASED_CONVOLUTION_PANEL": None,
    "MERLIN_PERFORMANCE_PANEL": None,
    "MERLIN_DENSE_PANEL_BUNDLE": "bundle.json",
    "MERLIN_STUDY_TIMING_PANEL": "panel.json",
    "MERLIN_DEVELOPMENT_TIMING_WITNESSES": None,
    "MERLIN_CONVOLUTION_TIMING_BASELINE": None,
    "MERLIN_PUBLIC_PHASE_TIMING_BASELINE": None,
    "MERLIN_DENSE_TIMING_BASELINE": None,
    "MERLIN_INT8_READOUT_TIMING_BASELINE": None,
    "MERLIN_SHARED_PROJECTION_TIMING_BASELINE": None,
    "MERLIN_MODEL_BLOCK_TIMING_BASELINE": None,
    "MERLIN_DEVELOPMENT_DISPATCH_CATALOG": None,
    "MERLIN_DEVELOPMENT_WITNESS_CATALOG": None,
}
# A receipt may explicitly pin these inputs. Never discover them from the environment.
HISTORICAL_VARIABLES = {
    "MERLIN_HISTORICAL_FIXTURES": "cases.json",
    "MERLIN_HISTORICAL_TIMING_REFERENCE": None,
    "MERLIN_HISTORICAL_CAPTURES": "summary.json",
}
PREPARATION_SCHEMA = "merlin.study_preflight.v2"


def declared_inputs(study):
    """Input roles from a study's preparation section, independent of its target."""
    roles = read_settings(study).get("preparation")
    if roles is None:
        return None
    optional = {"dense_cases", "window_cases"}
    if not isinstance(roles, dict) or roles.keys() - optional not in ({"files"}, {"development", "qualification", "files"}):
        raise ValueError("preparation needs files and may also declare development and qualification bundles")
    files = roles["files"]
    if not isinstance(files, dict):
        raise ValueError("preparation.files must map environment variables to relative filenames")
    files = {name: value for name, value in files.items() if value is not False}  # false drops an inherited input
    from merlin.agent.case_inputs import case_inputs

    if cases := case_inputs(roles):
        from merlin.agent.case_inputs import generated_files

        generated = generated_files(*cases)
        if generated.keys() & files.keys():
            raise ValueError("preparation.files cannot override a generated input role")
        files = files | generated
    names = [*_bundle_roles(roles), *files]
    if (not names or any(not isinstance(k, str) or not identifier(k, first=ascii_uppercase) for k in names)
            or len(set(names)) != len(names)):
        raise ValueError("preparation roles must name distinct environment variables")
    for filename in files.values():
        if filename is not None and (not isinstance(filename, str) or not filename
                                     or Path(filename).is_absolute() or ".." in Path(filename).parts):
            raise ValueError("preparation filenames must stay within their input directory")
    return roles | {"files": files}


def _bundle_roles(roles):
    return tuple(roles[key] for key in ("development", "qualification") if key in roles)


def reusable_inputs(study, receipt):
    """Reuse only declared paths. Regenerate any derived panels of the new study."""
    roles = declared_inputs(study)
    if roles is None:
        raise ValueError("study does not declare preparation inputs")
    names = set(_bundle_roles(roles)) | roles["files"].keys()
    from merlin.agent.case_inputs import case_inputs

    if cases := case_inputs(roles):
        from merlin.agent.case_inputs import generated_files

        names -= generated_files(*cases).keys()
    saved = json.loads(receipt.read_text())["environment"]
    return {name: str(receipt.parent / value) for name, value in saved.items() if name in names}


def resolve_inputs(study, supplied):
    roles = declared_inputs(study)
    if roles is None:
        raise ValueError("study does not declare preparation inputs")
    names = (*_bundle_roles(roles), *roles["files"])
    if unknown := supplied.keys() - set(names):
        raise ValueError(f"undeclared study inputs: {', '.join(sorted(unknown))}")
    resolved = {}
    for name in names:
        value = supplied.get(name) or paths.env(name)
        if not value:
            raise ValueError(f"missing study input {name}")
        resolved[name] = str(Path(value).expanduser().resolve(strict=True))
    return resolved


def _prepared_panels(environment, *, development, qualification):
    from merlin.oot.grading import image_panel, rv64_panel

    groups = (
        (image_panel.IMAGE_PANEL, "MERLIN_IMAGE_PANEL", "MERLIN_IMAGE_QUALIFICATION_PANEL", image_panel),
        (image_panel.RV64_PANEL, "MERLIN_RV64_PANEL", "MERLIN_RV64_QUALIFICATION_PANEL", rv64_panel),
    )
    for schema, public, held, verifier in groups:
        if {public, held} <= environment.keys():
            for panel, bundle in ((public, development), (held, qualification)):
                _, cases = image_panel.load_panel(environment[panel], schema=schema)
                if Path(environment[bundle]) not in {path for _, path, _ in cases.values()}:
                    raise ValueError(f"{panel} does not use the declared {bundle} capture")
            with patch.dict(os.environ, environment):
                verifier.check_study_panels(environment)


def publish_dispatch_catalogs(study, supplied, destination):
    """Generate public choices from the same fresh backend profile used for authoring."""
    from merlin.agent.config import _oot, excludes_hardware_control
    from merlin.contracts import load_design
    from merlin.oot.repository import dispatch_catalog, scaffold

    roles = declared_inputs(study)
    profiles = set()
    for config in load_study(study).run_configs:
        raw = read_run_settings(config.path, variant=config.variant)
        if "development" in raw.get("task", {}).get("tool_inputs", {}):
            profiles.add((_oot(raw.get("oot"), Path), excludes_hardware_control(raw)))
    if len(profiles) != 1:
        raise ConfigError("catalog generation requires one shared development compiler profile")
    ((profile, exclude_hw_ctrl),) = profiles
    if not profile or profile.extends or not profile.author_lowering:
        raise ConfigError("catalog generation requires a fresh author-lowered compiler")
    from merlin.oot.grading.input import design_path

    spec = design_path(profile.target)
    design = load_design(spec)
    sources = {
        "MERLIN_DEVELOPMENT_DISPATCH_CATALOG": ("model", roles["development"]),
        "MERLIN_DEVELOPMENT_WITNESS_CATALOG": ("witnesses", "MERLIN_PUBLIC_FRONTEND_BUNDLE"),
    }
    scaffold.create(destination, design=spec, target=profile.target, flavor=profile.flavor,
                    levels=list(profile.levels), unit=profile.unit, input=profile.input,
                    accepts=profile.accepts, dispatch_schedules=profile.dispatch_schedules,
                    exclude_hw_ctrl=exclude_hw_ctrl,
                    author_lowering=True, host_compilation=profile.host_compilation,
                    outlined_dispatches=profile.outlined_dispatches, split_pipeline=profile.split_pipeline,
                    output=profile.output)
    generated = {}
    for variable, (name, source) in sources.items():
        if variable in roles["files"]:
            bundle = supplied.get(source) or paths.env(source)
            if not bundle:
                raise ConfigError(f"catalog generation requires {source}")
            directory, _ = dispatch_catalog.publish(bundle, design, destination, catalog=name)
            generated[variable] = directory / "catalog.json"
    return generated


def _initial_forms(run):
    from merlin.agent.config import excludes_hardware_control
    from merlin.contracts import load_design
    from merlin.oot.grading.input import design_path
    from merlin.oot.repository.manifest import PLACED_INPUTS
    from merlin.oot.repository.scaffold import legal_tile_mappings

    oot = run["oot"]
    forms = set(oot.get("accepts", ()))
    if "tile" in oot.get("levels", ()) and oot.get("input") in PLACED_INPUTS:
        design = load_design(design_path(oot["target"]))
        if legal_tile_mappings(design, exclude_hw_ctrl=excludes_hardware_control(run)):
            forms.add("dispatch_tile")
    return forms


def _check_public_catalogs(environment, configs):
    """Bind the proposed regions to the public programs and the initial backend."""
    timing = environment.get("MERLIN_DEVELOPMENT_TIMING_WITNESSES")
    public = json.loads(Path(timing).read_text()) if timing else None
    frontend = environment.get("MERLIN_PUBLIC_FRONTEND_BUNDLE")
    if public and frontend and sha256_file(Path(frontend) / "bundle.json") != public["bundle_sha256"]:
        raise ValueError("public frontend and development timing bundles differ")
    for key in ("MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "MERLIN_DEVELOPMENT_WITNESS_CATALOG"):
        if key not in environment:
            continue
        record = json.loads(Path(environment[key]).read_text())
        if public and key == "MERLIN_DEVELOPMENT_WITNESS_CATALOG":
            names = {name for cases in public["families"].values() for name in cases}
            if record["bundle_sha256"] != public["bundle_sha256"] or set(record["programs"]) != names:
                raise ValueError(f"{key} must cover the current development timing bundle")
        for config in configs:
            run = read_run_settings(config.path, variant=config.variant)
            oot = run.get("oot", {})
            if "development" not in run.get("task", {}).get("tool_inputs", {}) or not oot.get("author_lowering"):
                continue
            if (_initial_forms(run) != set(record.get("scaffold_accepts", ()))
                    or set(oot.get("dispatch_schedules", ())) != set(record.get("scaffold_schedules", ()))):
                raise ValueError(f"{key} must match the initial dispatch forms and schedules of {config.name}")


def prepare_receipt(study, environment, *, doctor_exit, free_bytes, minimum):
    roles = declared_inputs(study)
    loaded = load_study(study)
    configs = loaded.run_configs
    bundles = _bundle_roles(roles)
    from merlin.agent.case_inputs import case_inputs

    if cases := case_inputs(roles):
        from merlin.agent.case_inputs import check_inputs

        check_inputs(*cases, study, environment)
    phase_inputs = {name: _phase_inputs(load_bundle(environment[name])) for name in bundles}
    bundle_digests = {name: sha256_file(Path(environment[name]) / "bundle.json") for name in bundles}
    target = read_settings(study).get("design")
    files = {}
    for name, filename in roles["files"].items():
        path = Path(environment[name])
        member = (path / filename).resolve(strict=True) if filename else path
        if filename is not None and not member.is_relative_to(path):
            raise ValueError(f"{name}: declared input file escapes {path}")
        if name == "MERLIN_PUBLIC_STUDY_TESTS":
            from merlin.testgen.workload.public_tests import validate

            validate(path)
        if name == "MERLIN_EVALUATION_SESSION":
            from merlin.oot.grading.session import read_case

            read_case(path)
        if name in PANEL_VARIABLES and PANEL_VARIABLES[name] == filename:
            files[name] = _panel_digest(name, path, bundle_digests.get(roles.get("development")), target=target)
        elif filename is None and path.is_dir():
            from merlin.common.cache import tree_digest

            files[name] = tree_digest(path)
        else:
            files[name] = sha256_file(member)
    _check_public_catalogs(environment, configs)
    distinct = None
    if bundles:
        training, held = bundles
        _prepared_panels(environment, development=training, qualification=held)
        distinct = _distinct_inputs(phase_inputs, bundles)
    from merlin.agent.workflow import pin

    workflows = {}
    for config in configs:
        require_timing_baselines(config.path, environment, variant=config.variant)
        for experiment in loaded.arms:
            if loaded.config_for(experiment) != config:
                continue
            if derived := pin(config, environment, experiment=experiment):
                if workflows.setdefault(config.name, derived) != derived:
                    raise ConfigError(f"{config.name} has inconsistent workflows across grants")
    run_pins = {
        config.name: {"sha256": settings_digest(config.path, variant=config.variant),
                      "prompts": _prompt_digests(config.path, variant=config.variant)}
        for config in configs
    }
    if len(configs) == 1 and configs[0].variant is None:
        pin = run_pins[configs[0].name]
        pins = {"run_config_sha256": pin["sha256"], "prompt_sha256s": pin["prompts"]}
    else:
        pins = {"run_configs": run_pins}
    if workflows:
        pins["derived_workflows"] = workflows
    return {"schema": PREPARATION_SCHEMA, "study_sha256": settings_digest(study), **pins,
            "bundle_sha256s": bundle_digests, "phase_input_sha256s": phase_inputs, "file_sha256s": files,
            "environment": environment, "distinct_development_and_held_out_captures": distinct,
            "doctor_exit": doctor_exit, "disk": {"free_bytes": free_bytes, "minimum_bytes": minimum},
            "compiler_preflight_passed": doctor_exit == 0 and free_bytes >= minimum and distinct is not False}


def _panel_digest(variable, path, development_bundle, *, target=None):
    leaf = (PANEL_VARIABLES | HISTORICAL_VARIABLES)[variable]
    catalog = path / leaf if leaf else path
    digest = sha256_file(catalog)
    if variable in {"MERLIN_FUNCTIONAL_PANEL", "MERLIN_BIASED_CONVOLUTION_PANEL"}:
        from merlin.testgen.workload.functional_gate import require_complete

        gate = json.loads(catalog.read_text())
        require_complete(gate)
        if target:
            from merlin.contracts import load_design
            from merlin.oot.grading.input import design_path

            if gate.get("target") != target or gate.get("design_sha256") != load_design(design_path(target)).sha256:
                raise ValueError(f"{variable} does not match the selected spec")
    if variable in {"MERLIN_STUDY_TIMING_PANEL", "MERLIN_DEVELOPMENT_TIMING_WITNESSES"}:
        from merlin.oot.grading.panel import pinned
        from merlin.testgen.workload.study_timing import SCHEMA

        panel = json.loads(catalog.read_text())
        if panel.get("schema") != SCHEMA or not panel.get("families"):
            raise ValueError("expected a prepared study timing panel")
        if target:
            from merlin.contracts import load_design
            from merlin.oot.grading.input import design_path

            if panel.get("target") != target or panel.get("design_sha256") != load_design(design_path(target)).sha256:
                raise ValueError(f"{variable} does not match the selected design spec. Regenerate the timing panel.")
        public = variable == "MERLIN_DEVELOPMENT_TIMING_WITNESSES"
        if bool(panel.get("development")) != public:
            raise ValueError(f"{variable}: timing panel has the wrong development status")
        pinned(catalog.parent, {"path": "bundle/bundle.json", "sha256": panel["bundle_sha256"]})
    if variable not in {"MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "MERLIN_DEVELOPMENT_WITNESS_CATALOG"}:
        return digest
    from merlin.oot.repository.dispatch_catalog import SCHEMA, check_discovery, choices

    record = json.loads(path.read_text())
    if record.get("schema") != SCHEMA or not record.get("programs"):
        raise ValueError("expected a published development dispatch catalog")
    check_discovery(record)
    if record.get("validation", {}).get("cpu_checked") is not True:
        raise ValueError("the development dispatch catalog needs a CPU-checked baseline")
    if target:
        from merlin.contracts import load_design
        from merlin.oot.grading.input import design_path

        if record.get("design") != target or record.get("design_sha256") != load_design(design_path(target)).sha256:
            raise ValueError(f"{variable} does not match the selected design spec. Regenerate the catalog.")
    if variable == "MERLIN_DEVELOPMENT_DISPATCH_CATALOG" and record.get("bundle_sha256") != development_bundle:
        raise ValueError("development dispatch catalog names a different model capture")
    for program, entry in record["programs"].items():
        if not entry.get("sha256", {}).get("search"):
            raise ValueError(f"{program}: development dispatch catalog has no search digest")
        _, search = choices(path.parent, record, program)
        if target and any("total_covers" not in component for component in search["components"]):
            raise ValueError(f"{program}: refresh the dispatch catalog with --refresh-dispatch")
        if search["selected"] != search["baseline"] or search.get("comparisons"):
            raise ValueError(f"{program}: development dispatch catalog must start from the untuned baseline")
    return digest


def _distinct_inputs(phase_inputs, names=BUNDLE_VARIABLES):
    training, held = map(phase_inputs.get, names)
    return bool(training and held and training.keys() == held.keys()
                and all(training.values()) and all(held.values())
                and set(map(tuple, training.values())).isdisjoint(map(tuple, held.values())))


def _prompt_digests(path, *, variant=None):
    """Pin the authored task, instructions and guide library used by the broker."""
    from .prompts import text

    raw = read_run_settings(path, variant=variant)
    settings = raw.get("task", {})
    files = {key: sha256_file(settings_base(path) / settings[key])
             for key in ("prompt_file", "instructions_file") if key in settings}
    if raw.get("loop") == "compiler" and not (settings.get("prompt") or settings.get("prompt_file")):
        files["compiler"] = sha256_bytes(text("turns/compiler").encode())
    from .config import excludes_hardware_control

    if excludes_hardware_control(raw):
        files["controller_policy"] = sha256_bytes(text("developer/controller-policy").encode())
    if "development" in settings.get("tools", ()):
        from merlin.agent.nodes.tools.development import guides_for

        name = raw.get("oot", {}).get("design_input")
        spec = settings.get("paths", {}).get(name)
        if spec is None:
            raise ConfigError("development guides require an OOT design input")
        files.update({name: sha256_file(guide.path) for name, guide in guides_for(settings_base(path) / spec).items()})
    return files


def select_study_inputs(fact_path, *, target=None, development=None, qualification=None, selected=None):
    """Use supplied captures or a recipe pair backed by passing holdout receipts."""
    source = "explicit" if qualification is not None else None
    if selected is not None and qualification is None:
        selected = Path(selected)
        capture, held = selected / "capture", selected / "qualification"
        manifests = [bundle / "bundle.json" for bundle in (capture, held)]
        reports = [selected / name for name in ("held-out-host.json", "held-out-interface.json")]
        if any(path.is_file() for path in reports):
            # Once a qualification exists, require the complete check rather
            # than silently dropping a missing or stale result.
            host, interface = [json.loads(path.read_text()) for path in reports]
            capture_hash = sha256_file(manifests[0])
            recipe_hashes = [json.loads(path.read_text())["quantization"]["recipe"]["sha256"]
                             for path in manifests]
            if (host["sha256"]["capture"] != capture_hash or interface["sha256"]["capture"] != capture_hash
                    or host["sha256"]["pt2e"] != interface["sha256"]["pt2e"]
                    or host["sha256"]["cohort"] != interface["sha256"]["cohort"]
                    or host["sample_count"] != interface["sample_count"] or host["sample_count"] < 1
                    or recipe_hashes[0] != recipe_hashes[1]):
                raise ValueError(f"{selected}: holdout receipts or capture recipes disagree")
            if host.get("schema") == "merlin.reference_quality.v1" and any(
                host[key] != interface.get(key) for key in ("design_sha256", "split", "workload")
            ):
                raise ValueError(f"{selected}: the host and interface checks used different workload contracts")
            if host["passed"] is True and interface["passed"] is True:
                development, qualification = capture, held
                source = "selected_recipe_second_seed"

    facts = str(Path(fact_path).resolve(strict=True))
    requested = {"MERLIN_RTL_FACTS": facts}
    if target is not None:
        requested[paths.target_env_name(target, "FACTS")] = facts
    for name, bundle in zip(BUNDLE_VARIABLES, (development, qualification), strict=True):
        if bundle is not None:
            directory = Path(bundle).resolve()
            if not (directory / "bundle.json").is_file():
                raise FileNotFoundError(f"{name}: expected bundle.json in {directory}")
            requested[name] = str(directory)
    return requested, source


def check_study_inputs(study, requested, fact_path, qualification_source, doctor_exit, free_bytes, minimum):
    """Check distinct input bytes and pin the exact configuration used by the doctor."""
    requested = dict(requested)
    for variable in PANEL_VARIABLES:
        if value := requested.get(variable) or paths.env(variable):
            requested[variable] = str(Path(value).resolve())
    study = Path(study).resolve()
    loaded = load_study(study)
    if any(config.variant is not None for config in loaded.run_configs):
        raise ConfigError("prepare studies with named runs using agent prepare")
    run_config = loaded.run_config
    bundle_digests = {
        key: sha256_file(Path(requested[key]) / "bundle.json")
        for key in BUNDLE_VARIABLES if key in requested
    }
    phase_inputs = {key: _phase_inputs(load_bundle(requested[key])) for key in bundle_digests}
    distinct = _distinct_inputs(phase_inputs)
    _check_timing_baseline(requested)
    readiness = {
        "schema": "merlin.study_preflight.v1",
        "study_sha256": settings_digest(study),
        "run_config_sha256": settings_digest(run_config),
        "prompt_sha256s": _prompt_digests(run_config),
        "facts_sha256": sha256_file(fact_path / "facts.json"),
        "bundle_sha256s": bundle_digests,
        "environment": requested,
        "phase_input_sha256s": phase_inputs,
        "qualification_source": qualification_source if phase_inputs.get(BUNDLE_VARIABLES[1]) else None,
        "distinct_development_and_held_out_captures": distinct,
        "doctor_exit": doctor_exit,
        "disk": {"free_bytes": free_bytes, "minimum_bytes": minimum, "meets_minimum": free_bytes >= minimum},
        "compiler_preflight_passed": doctor_exit == 0 and free_bytes >= minimum and distinct,
    }
    if panels := {key: _panel_digest(key, Path(requested[key]), bundle_digests.get(BUNDLE_VARIABLES[0]))
                  for key in (PANEL_VARIABLES | HISTORICAL_VARIABLES) if key in requested}:
        readiness["panel_sha256s"] = panels
    return readiness


def _check_timing_baseline(environment):
    if baseline := environment.get("MERLIN_CONVOLUTION_TIMING_BASELINE"):
        from merlin.oot.grading.panel import check_qualified_baseline

        panel = environment.get("MERLIN_STUDY_TIMING_PANEL")
        if not panel:
            raise ValueError("a convolution timing baseline requires the prepared timing panel")
        # At input pinning the tier is not selected yet. Validate the supplied
        # mode here, then require the precise configured mode at launch.
        protocol = json.loads(Path(baseline).read_text()).get("protocol")
        from merlin.oot.grading import measurement
        if protocol not in (measurement.FIRST_PROTOCOL, measurement.WARM_PROTOCOL):
            raise ValueError("unknown convolution invocation protocol")
        check_qualified_baseline(Path(panel), "convolution", Path(baseline), protocol=protocol)


def require_timing_baselines(run_config, environment, *, variant=None):
    """Refuse a new performance study if its declared fixed comparator is absent."""
    from merlin.oot.grading import blocks, measurement, panel, phase, run

    def option(argv, key, default=None):
        return argv[argv.index(key) + 1] if key in argv else default

    settings = read_run_settings(run_config, variant=variant)
    for tier in settings["grader"].get("tiers", ()):
        argv = tier.get("argv", ())
        if name := option(argv, "--historical-reference-env"):
            from merlin.oot.grading import historical_cases

            for key in (name, panel.PANEL_ENV["historical"], panel.CAPTURES_ENV):
                if not environment.get(key):
                    raise ConfigError(f"prepare and pin {key} with the historical panel")
            target = settings.get("oot", {}).get("target") or settings["design"]
            engine = run.select(target, fidelity="cycle-approx").engine_build
            historical_cases.timed_reference(Path(environment[name]), Path(environment[panel.PANEL_ENV["historical"]]) / "cases.json", engine)
        kind = option(argv, "--kind")
        if "grade-panel" in argv and "--case" in argv and kind in {"dense", "performance"}:
            role = option(argv, "--panel-env", panel.PANEL_ENV[kind])
            path = option(argv, "--panel") or environment.get(role)
            if not path:
                raise ConfigError(f"{tier['name']} requires the prepared {role} panel")
            catalog = settings_base(run_config) / tier.get("cwd", ".") / path
            if kind == "performance":
                catalog /= "panel.json"
            record = json.loads(catalog.read_text())
            roster = (record.get("selected_cases", []) if kind == "dense"
                      else record.get("families", {}).get(option(argv, "--family"), []))
            requested = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--case"}
            if missing := requested.difference(roster):
                raise ConfigError(f"{tier['name']}: regenerate {role}, missing cases {sorted(missing)}")
        if "--qualified-baseline-env" not in argv:
            continue
        protocol = measurement.invocation_protocol(option(argv, "--invocation"), default_warm=True)
        name = option(argv, "--qualified-baseline-env")
        if name not in environment:
            raise ConfigError(f"prepare and pin {name} before starting this study")
        cwd = settings_base(run_config) / tier.get("cwd", ".")
        design = cwd / option(argv, "--design") if "--design" in argv else None
        target = settings.get("oot", {}).get("target") or settings["design"]
        if "grade-panel" in argv:
            kind = option(argv, "--kind")
            family = option(argv, "--family", kind)
            roster = option(argv, "--panel") or environment.get(option(argv, "--panel-env", panel.PANEL_ENV[kind]))
            if not roster:
                raise ConfigError(f"{name} requires the prepared timing panel")
            cases = panel.check_qualified_baseline(cwd / roster, family, Path(environment[name]), design=design,
                                                   target=target if family == "dense" else None, protocol=protocol)
            if "--require-weight-reuse" in argv and any(type(row.get("weight_loads")) is not int
                                                         or row["weight_loads"] <= 0 for row in cases.values()):
                raise ConfigError(f"{name} requires observed weight loads on every case")
        elif "qualify" in argv and ("--whole-phase" in argv or "--blocks" in argv):
            bundle = option(argv, "--bundle") or environment.get(option(argv, "--bundle-env", "MERLIN_QUALIFY_BUNDLE"))
            if not bundle:
                raise ConfigError(f"{name} requires a captured bundle")
            if "--blocks" in argv:
                limit = option(argv, "--max-macs")
                count = option(argv, "--sites", "3")
                blocks.check_qualified_baseline(cwd / bundle, Path(environment[name]), design=design,
                                                count=None if count == "all" else int(count),
                                                seed=int(option(argv, "--seed")), program=option(argv, "--program"), target=target,
                                                max_macs=int(limit) if limit is not None else None, protocol=protocol)
            else:
                phase.check_qualified_baseline(cwd / bundle, Path(environment[name]), target=target, design=design,
                                               protocol=protocol)
        else:
            raise ConfigError(f"{tier['name']}: unsupported qualified timing command")


def prepared_environment(study, receipt):
    """Resolve a checked study environment and reject stale inputs before planning."""
    try:
        return _prepared_environment(Path(study), Path(receipt))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ConfigError(f"{receipt}: {error}") from error


def _prepared_environment(study, receipt):
    record = json.loads(receipt.read_text())
    if declared_inputs(study) is not None:
        if record.get("schema") != PREPARATION_SCHEMA or record.get("compiler_preflight_passed") is not True:
            raise ValueError("expected a passing declared-input preflight")
        environment = {name: str((receipt.parent / path).resolve()) for name, path in record["environment"].items()}
        environment = resolve_inputs(study, environment)
        if environment.keys() != record["environment"].keys():
            raise ValueError("the receipt is missing a declared study input")
        disk = record["disk"]
        checked = prepare_receipt(study, environment, doctor_exit=record["doctor_exit"],
                                  free_bytes=disk["free_bytes"], minimum=disk["minimum_bytes"])
        if not checked["compiler_preflight_passed"] or checked != (record | {"environment": environment}):
            raise ValueError("prepared study inputs or study configuration changed")
        return environment
    if record.get("schema") != "merlin.study_preflight.v1" or not (
        record.get("compiler_preflight_passed") is True
        and record.get("distinct_development_and_held_out_captures") is True
    ):
        raise ValueError("expected a passing compiler preflight")
    loaded = load_study(study)
    if any(config.variant is not None for config in loaded.run_configs):
        raise ConfigError("named runs require a declared-input receipt from agent prepare")
    run_config = loaded.run_config
    if record["study_sha256"] != settings_digest(study) or record["run_config_sha256"] != settings_digest(run_config):
        raise ValueError("study or run configuration changed after preparation")
    if record["bundle_sha256s"].keys() != set(BUNDLE_VARIABLES):
        raise ValueError("expected development and qualification bundles")
    env = {}
    phase_inputs = {}
    for variable, digest in record["bundle_sha256s"].items():
        bundle = (receipt.parent / record["environment"][variable]).resolve()
        if sha256_file(bundle / "bundle.json") != digest:
            raise ValueError(f"{variable} bundle changed after preparation")
        # Admission verifies the individual files against that pinned manifest.
        phase_inputs[variable] = _phase_inputs(load_bundle(bundle))
        env[variable] = str(bundle)
    if phase_inputs != record["phase_input_sha256s"] or not _distinct_inputs(phase_inputs):
        raise ValueError("development and qualification phase inputs differ from the checked split")
    for variable in (name for name in record["environment"] if name.endswith("_FACTS")):
        facts = (receipt.parent / record["environment"][variable]).resolve()
        if sha256_file(facts / "facts.json") != record["facts_sha256"]:
            raise ValueError(f"{variable} changed after preparation")
        env[variable] = str(facts)
    for variable, digest in record.get("panel_sha256s", {}).items():
        path = (receipt.parent / record["environment"][variable]).resolve()
        if _panel_digest(variable, path, record["bundle_sha256s"][BUNDLE_VARIABLES[0]]) != digest:
            raise ValueError(f"{variable} changed after preparation")
        env[variable] = str(path)
    _check_timing_baseline(env)
    if "prompt_sha256s" in record and record["prompt_sha256s"] != _prompt_digests(run_config):
        raise ValueError("task, instructions or optimization guides changed after preparation")
    return env
