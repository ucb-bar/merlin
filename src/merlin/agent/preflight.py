"""Pin and validate the inputs to a prepared compiler study."""

import json
import os
from pathlib import Path
from string import ascii_uppercase
from unittest.mock import patch

from merlin.agent.config import ConfigError, read_settings, settings_digest
from merlin.agent.study import load_study
from merlin.api import load_bundle
from merlin.common import paths
from merlin.common.digest import sha256_bytes, sha256_file
from merlin.common.text import identifier
from merlin.verification.numerical import load_arguments

BUNDLE_VARIABLES = ("MERLIN_BUNDLE_RESNET50", "MERLIN_QUALIFY_BUNDLE")
FACT_VARIABLES = ("MERLIN_GEMMINI_FACTS", "MERLIN_RTL_FACTS")
PANEL_VARIABLES = {
    "MERLIN_FUNCTIONAL_PANEL": None,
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
    "MERLIN_PAPER_FIXTURES": "cases.json",
    "MERLIN_PAPER_CAPTURES": "summary.json",
}
PREPARATION_SCHEMA = "merlin.study_preflight.v2"


def declared_inputs(study):
    """Input roles from a study's preparation section, independent of its target."""
    roles = read_settings(study).get("preparation")
    if roles is None:
        return None
    if not isinstance(roles, dict) or set(roles) != {"development", "qualification", "files"}:
        raise ValueError("preparation needs development, qualification and files roles")
    files = roles["files"]
    if not isinstance(files, dict):
        raise ValueError("preparation.files must map environment variables to relative filenames")
    names = [roles["development"], roles["qualification"], *files]
    if (any(not isinstance(k, str) or not identifier(k, first=ascii_uppercase) for k in names)
            or len(set(names)) != len(names)):
        raise ValueError("preparation roles must name distinct environment variables")
    for filename in files.values():
        if filename is not None and (not isinstance(filename, str) or not filename
                                     or Path(filename).is_absolute() or ".." in Path(filename).parts):
            raise ValueError("preparation filenames must stay within their input directory")
    return roles


def resolve_inputs(study, supplied):
    roles = declared_inputs(study)
    if roles is None:
        raise ValueError("study does not declare preparation inputs")
    names = (roles["development"], roles["qualification"], *roles["files"])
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


def prepare_receipt(study, environment, *, doctor_exit, free_bytes, minimum):
    roles = declared_inputs(study)
    configs = load_study(study).run_configs
    training, held = roles["development"], roles["qualification"]
    phase_inputs = {name: _phase_inputs(load_bundle(environment[name])) for name in (training, held)}
    bundle_digests = {name: sha256_file(Path(environment[name]) / "bundle.json") for name in (training, held)}
    files = {}
    for name, filename in roles["files"].items():
        path = Path(environment[name])
        member = (path / filename).resolve(strict=True) if filename else path
        if filename is not None and not member.is_relative_to(path):
            raise ValueError(f"{name}: declared input file escapes {path}")
        if name == "MERLIN_PUBLIC_STUDY_TESTS":
            from merlin.testgen.workload.public_tests import validate

            validate(path)
        if name in PANEL_VARIABLES and PANEL_VARIABLES[name] == filename:
            files[name] = _panel_digest(name, path, bundle_digests[training])
        elif filename is None and path.is_dir():
            from merlin.common.cache import tree_digest

            files[name] = tree_digest(path)
        else:
            files[name] = sha256_file(member)
    _prepared_panels(environment, development=training, qualification=held)
    for config in configs:
        require_timing_baselines(config, environment)
    distinct = _distinct_inputs(phase_inputs, (training, held)) and not set(
        map(tuple, phase_inputs[training].values())
    ).intersection(map(tuple, phase_inputs[held].values()))
    pins = ({"run_config_sha256": settings_digest(configs[0]), "prompt_sha256s": _prompt_digests(configs[0])}
            if len(configs) == 1 else
            {"run_configs": {config.name: {"sha256": settings_digest(config), "prompts": _prompt_digests(config)}
                             for config in configs}})
    return {"schema": PREPARATION_SCHEMA, "study_sha256": settings_digest(study), **pins,
            "bundle_sha256s": bundle_digests, "phase_input_sha256s": phase_inputs, "file_sha256s": files,
            "environment": environment, "distinct_development_and_held_out_captures": distinct,
            "doctor_exit": doctor_exit, "disk": {"free_bytes": free_bytes, "minimum_bytes": minimum},
            "compiler_preflight_passed": doctor_exit == 0 and free_bytes >= minimum and distinct}


def _panel_digest(variable, path, development_bundle):
    leaf = PANEL_VARIABLES[variable]
    catalog = path / leaf if leaf else path
    digest = sha256_file(catalog)
    if variable in {"MERLIN_STUDY_TIMING_PANEL", "MERLIN_DEVELOPMENT_TIMING_WITNESSES"}:
        from merlin.oot.grading.panel import pinned
        from merlin.testgen.workload.study_timing import SCHEMA

        panel = json.loads(catalog.read_text())
        if panel.get("schema") != SCHEMA or not panel.get("families"):
            raise ValueError("expected a prepared study timing panel")
        public = variable == "MERLIN_DEVELOPMENT_TIMING_WITNESSES"
        if bool(panel.get("development")) != public:
            raise ValueError(f"{variable}: timing panel has the wrong development status")
        pinned(catalog.parent, {"path": "bundle/bundle.json", "sha256": panel["bundle_sha256"]})
    if variable not in {"MERLIN_DEVELOPMENT_DISPATCH_CATALOG", "MERLIN_DEVELOPMENT_WITNESS_CATALOG"}:
        return digest
    from merlin.oot.repository.dispatch_catalog import SCHEMA, choices

    record = json.loads(path.read_text())
    if record.get("schema") != SCHEMA or not record.get("programs"):
        raise ValueError("expected a published development dispatch catalog")
    if record.get("validation", {}).get("cpu_checked") is False:
        raise ValueError("the development dispatch catalog needs a CPU-checked baseline")
    if variable == "MERLIN_DEVELOPMENT_DISPATCH_CATALOG" and record.get("bundle_sha256") != development_bundle:
        raise ValueError("development dispatch catalog names a different model capture")
    for program, entry in record["programs"].items():
        if not entry.get("sha256", {}).get("search"):
            raise ValueError(f"{program}: development dispatch catalog has no search digest")
        _, search = choices(path.parent, record, program)
        if search["selected"] != search["baseline"] or search.get("comparisons"):
            raise ValueError(f"{program}: development dispatch catalog must start from the untuned baseline")
    return digest


def _phase_inputs(bundle):
    return {program.name: [sha256_bytes(tensor.tobytes()) for arg, tensor in
                           zip(program.arguments, load_arguments(program), strict=True) if arg.kind == "input"]
            for program in bundle.programs}


def _distinct_inputs(phase_inputs, names=BUNDLE_VARIABLES):
    training, held = map(phase_inputs.get, names)
    return bool(training and held and training.keys() == held.keys()
                and all(training[name] and held[name] and training[name] != held[name] for name in training))


def _prompt_digests(path):
    """Pin the authored task, instructions and guide library used by the broker."""
    raw = read_settings(path)
    settings = raw.get("task", {})
    files = {key: sha256_file(path.parent / settings[key])
             for key in ("prompt_file", "instructions_file") if key in settings}
    if "development" in settings.get("tools", ()):
        from merlin.agent.nodes.tools.development import guides_for

        name = raw.get("oot", {}).get("design_input")
        spec = settings.get("paths", {}).get(name)
        if spec is None:
            raise ConfigError("development guides require an OOT design input")
        files.update({name: sha256_file(guide.path) for name, guide in guides_for(path.parent / spec).items()})
    return files


def select_study_inputs(fact_path, *, development=None, qualification=None, selected=None):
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
    requested = dict.fromkeys(FACT_VARIABLES, facts)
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
    run_config = load_study(study).run_config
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
                  for key in PANEL_VARIABLES if key in requested}:
        readiness["panel_sha256s"] = panels
    return readiness


def _check_timing_baseline(environment):
    if baseline := environment.get("MERLIN_CONVOLUTION_TIMING_BASELINE"):
        from merlin.oot.grading.panel import check_qualified_baseline

        panel = environment.get("MERLIN_STUDY_TIMING_PANEL")
        if not panel:
            raise ValueError("a convolution timing baseline requires the prepared timing panel")
        check_qualified_baseline(Path(panel), "convolution", Path(baseline))


def require_timing_baselines(run_config, environment):
    """Refuse a new performance study if its declared fixed comparator is absent."""
    from merlin.oot.grading import blocks, panel, paper, phase, run

    def option(argv, key, default=None):
        return argv[argv.index(key) + 1] if key in argv else default

    settings = read_settings(run_config)
    for tier in settings["grader"].get("tiers", ()):
        argv = tier.get("argv", ())
        if name := option(argv, "--paper-reference-env"):
            if not environment.get(name) or not environment.get(panel.PANEL_ENV["paper"]):
                raise ConfigError(f"prepare and pin {name} with the paper panel")
            target = settings.get("oot", {}).get("target") or settings["design"]
            engine = run.select(target, fidelity="cycle-approx").engine_build
            paper.timed_reference(Path(environment[name]), Path(environment[panel.PANEL_ENV["paper"]]) / "cases.json", engine)
        if "--qualified-baseline-env" not in argv:
            continue
        name = option(argv, "--qualified-baseline-env")
        if name not in environment:
            raise ConfigError(f"prepare and pin {name} before starting this study")
        cwd = run_config.parent / tier.get("cwd", ".")
        design = cwd / option(argv, "--design") if "--design" in argv else None
        if "grade-panel" in argv:
            kind = option(argv, "--kind")
            family = option(argv, "--family", kind)
            roster = option(argv, "--panel") or environment.get(option(argv, "--panel-env", panel.PANEL_ENV[kind]))
            if not roster:
                raise ConfigError(f"{name} requires the prepared timing panel")
            target = (settings.get("oot", {}).get("target") or settings["design"]) if family == "dense" else None
            cases = panel.check_qualified_baseline(cwd / roster, family, Path(environment[name]), design=design,
                                                   target=target)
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
                                                seed=int(option(argv, "--seed")), program=option(argv, "--program"),
                                                max_macs=int(limit) if limit is not None else None)
            else:
                phase.check_qualified_baseline(cwd / bundle, Path(environment[name]), design=design)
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
    if record.get("schema") not in (None, "merlin.study_preflight.v1") or not (
        record.get("compiler_preflight_passed") is True
        and record.get("distinct_development_and_held_out_captures") is True
    ):
        raise ValueError("expected a passing compiler preflight")
    run_config = load_study(study).run_config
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
    for variable in FACT_VARIABLES:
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
