"""Pin and validate the inputs to a prepared compiler study."""

import json
from pathlib import Path

from merlin.agent.config import ConfigError
from merlin.agent.study import load_study
from merlin.api import load_bundle
from merlin.common.digest import sha256_bytes, sha256_file
from merlin.verification.numerical import load_arguments


BUNDLE_VARIABLES = ("MERLIN_BUNDLE_RESNET50", "MERLIN_QUALIFY_BUNDLE")
FACT_VARIABLES = ("MERLIN_GEMMINI_FACTS", "MERLIN_RTL_FACTS")


def _phase_inputs(bundle):
    return {program.name: [sha256_bytes(tensor.tobytes()) for arg, tensor in
                           zip(program.arguments, load_arguments(program), strict=True) if arg.kind == "input"]
            for program in bundle.programs}


def _distinct_inputs(phase_inputs):
    training, held = map(phase_inputs.get, BUNDLE_VARIABLES)
    return bool(training and held and training.keys() == held.keys()
                and all(training[name] and held[name] and training[name] != held[name] for name in training))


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
    study = Path(study).resolve()
    run_config = load_study(study).run_config
    bundle_digests = {
        key: sha256_file(Path(requested[key]) / "bundle.json")
        for key in BUNDLE_VARIABLES if key in requested
    }
    phase_inputs = {key: _phase_inputs(load_bundle(requested[key])) for key in bundle_digests}
    distinct = _distinct_inputs(phase_inputs)
    readiness = {
        "schema": "merlin.study_preflight.v1",
        "study_sha256": sha256_file(study),
        "run_config_sha256": sha256_file(run_config),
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
    return readiness


def prepared_environment(study, receipt):
    """Resolve a checked study environment and reject stale inputs before planning."""
    try:
        return _prepared_environment(Path(study), Path(receipt))
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ConfigError(f"{receipt}: {error}") from error


def _prepared_environment(study, receipt):
    record = json.loads(receipt.read_text())
    if record.get("schema") not in (None, "merlin.study_preflight.v1") or not (
        record.get("compiler_preflight_passed") is True
        and record.get("distinct_development_and_held_out_captures") is True
    ):
        raise ValueError("expected a passing compiler preflight")
    if (record["study_sha256"] != sha256_file(study)
            or record["run_config_sha256"] != sha256_file(load_study(study).run_config)):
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
    return env
