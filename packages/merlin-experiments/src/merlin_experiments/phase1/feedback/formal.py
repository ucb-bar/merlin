#!/usr/bin/env python3
"""Grade a frozen agent run through capsule_bench_v0 (post-agent, full-access phase).

Public/dev phase (repairable in a real run) -> freeze -> hidden/private qualification. Writes
score_capsule.json per phase, an iteration_000 snapshot, run_manifest.yaml, and final_report.md.
Runs OUTSIDE the agent sandbox (needs spike/verilator + the hidden goldens).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path

import yaml

from merlin.benchharness import hash_tree
from merlin.targetgen import capsule_grade as CG
from merlin.targetgen import capsule_runner as CR
from merlin_experiments.phase1.context import (
    InvocationContext,
    add_context_arguments,
    oracle_kwargs,
    resolve_context,
    verify_readback_record,
)
from merlin_experiments.phase1.feedback import freeze as freeze_run
from merlin_experiments.phase1.feedback import hidden_capsule_policy as HCP
from merlin_experiments.phase1.feedback import private_full_model_execution as PFX
from merlin_experiments.phase1.feedback import private_full_models as PFM
from merlin_experiments.phase1.feedback import private_instruction_coordinator as instruction_coordinator
from merlin_experiments.phase1.feedback import private_instruction_declaration as instruction_declaration
from merlin_experiments.phase1.feedback.private_facts import selected_input_facts

from ..compiler_library import selected_child

# This is the certification tier for the Arm-4 functional experiment.  A cheaper-tier pass is
# useful iteration feedback, but is not a completed formal run.  Keep the requirement next to the
# post-freeze grader: this is the only process allowed to read the hidden capsules.
FORMAL_REQUIRED_TIER = "L3"


def _formal_overlap_shares_compute(environment: Mapping[str, str]) -> bool:
    """Overlap hidden and private grading only through the one shared compute pool.

    Both graders inherit the exact CPU roster, slot directory, worker caps and
    preparation affinity. Every build/simulator step leases its CPU from the same
    shared slots, so the pool divides capacity between the graders as steps finish
    and a finished private gate leaves every slot to hidden grading. No CPU is
    partitioned, removed from the roster or reserved for either grader. Separate
    legacy per-engine rosters could oversubscribe two concurrent graders, so they
    keep serial grading; an incomplete shared selection refuses as the pool does.
    """
    from merlin.common.cpu_pool import grading_cpus, shared_compute_enabled

    return shared_compute_enabled(environment) and len(grading_cpus(environment)) >= 2


def _private_source_freeze_for_formal(
    run_dir: Path,
    spec: Path,
    target: str,
    *,
    workspace: Path | None = None,
    repo: Path | None = None,
    descriptor: Path | None = None,
) -> dict | None:
    """Use only the host-owned fresh-run input record, never a caller's receipt."""
    environment_path = run_dir / "environment.yaml"
    expected_root = run_dir.absolute() / "private_full_model_input" / "sources"
    if environment_path.is_symlink():
        raise ValueError("formal private run environment is indirect")
    if not environment_path.is_file():
        if expected_root.exists():
            raise ValueError("fresh private authored-source freeze has no run environment")
        return None  # historical diagnostic runs have no certifiable source freeze
    environment = yaml.safe_load(environment_path.read_bytes())
    if not isinstance(environment, Mapping):
        raise ValueError("formal private run environment is malformed")
    private = environment.get("private_full_model_spec")
    if private is None:
        if expected_root.exists():
            raise ValueError("fresh private authored-source freeze was removed from the run record")
        return None
    from merlin.compile.model_execution_inputs import file_sha256

    if (
        not isinstance(private, Mapping)
        or private.get("frozen_path") != str(spec.absolute())
        or private.get("frozen_sha256") != file_sha256(spec)
    ):
        raise ValueError("formal private model spec differs from the frozen run input")
    record = private.get("source_freeze")
    if record is None:
        if expected_root.exists():
            raise ValueError("fresh private authored-source freeze was removed from the run record")
        return None
    expected_spec = run_dir.absolute() / "private_full_model_input" / "spec.yaml"
    root = expected_root
    if (
        private.get("path") != str(expected_spec)
        or private.get("sha256") != file_sha256(expected_spec)
        or private.get("source_sha256") != private.get("sha256")
        or private.get("frozen_sha256") != private.get("sha256")
    ):
        raise ValueError("formal private model source belongs to another run")
    from ..run_inputs import bundle_manifest_identity
    from . import private_source_freeze

    resolved = private_source_freeze.verify(spec, record, root=root, target=target)
    effective_path = run_dir / "input_bundle_manifest.yaml"
    if effective_path.is_symlink() or not effective_path.is_file():
        raise ValueError("formal private source has no effective input bundle")
    effective = yaml.safe_load(effective_path.read_bytes())
    if not isinstance(effective, dict) or environment.get("bundle_manifest_sha256") != bundle_manifest_identity(
        effective_path, effective
    ):
        raise ValueError("formal private source differs from frozen effective bundle")
    host_inputs = {entry.get("path") for entry in effective.get("host_inputs", []) if isinstance(entry, Mapping)}
    masks = effective.get("private_validation_paths")
    denied = {entry.get("path") for entry in masks or [] if isinstance(entry, Mapping)}
    required = [{"path": original, "kind": "file"} for original, _field in resolved]
    if descriptor is not None:
        from merlin.targetgen.target_experiment import load_target_experiment

        from ..corpus_inputs import _reconcile_public_software_denial

        selected = load_target_experiment(descriptor)
        if selected.target != target:
            raise ValueError("formal private source declaration names another target")
        required = _reconcile_public_software_denial(
            selected,
            effective,
            required,
            spec=spec,
            source_freeze=record,
            source_root=root,
        )
    if (
        str(root) not in host_inputs
        or str(root) not in denied
        or any(entry["path"] not in denied for entry in required)
        or masks != private.get("masked_paths")
    ):
        raise ValueError("formal private authored sources are not frozen and masked")
    if workspace is None or repo is None:
        raise ValueError("formal private authored sources require the frozen workspace")
    from merlin.targetgen.sandbox import bwrap

    snapshot = environment.get("bundle_input_snapshot")
    bwrap.verify_snapshot_binding(workspace, effective, snapshot, repo=repo)
    [frozen_root] = bwrap.snapshot_input_paths(workspace, effective, [root], repo=repo)
    for row in (*record["archives"], *record["sources"]):
        relative = Path(row["frozen_path"]).relative_to(root)
        frozen_member = frozen_root / relative
        if file_sha256(frozen_member) != row.get("sha256", row.get("manifest_sha256")):
            raise ValueError("formal private authored source differs from frozen workspace input")
    return dict(record)


def _formal_model_simulator(target: str) -> dict:
    """Resolve the concrete engine for formal whole-model certification.

    A tier names fidelity, not a binary.  Operator grading already resolves its elaborated-RTL engine
    through the target-routed availability/cost policy; whole-model grading must make the identical
    decision.  A target may supply L3 through an adapter while leaving the manifest's static ``tier_sim``
    map empty, so consulting that map here rejects a perfectly valid arc-routed target before grading.
    """
    cfg = CR._config_for_target(target, None, "i8xi8_i32")
    if FORMAL_REQUIRED_TIER not in cfg.rtl_tiers:
        raise RuntimeError(f"formal tier {FORMAL_REQUIRED_TIER} is not an RTL tier for target {target}")
    selected = dict(CR.describe_l3_engine(target))
    if not selected.get("available"):
        raise RuntimeError(
            f"formal tier {FORMAL_REQUIRED_TIER} has no available simulator for target {target}: "
            f"{selected.get('reason') or selected!r}"
        )
    if not selected.get("engine") or selected.get("fidelity") != "elaborated_rtl":
        raise RuntimeError(f"formal simulator selection for {target} did not resolve to elaborated_rtl: {selected!r}")
    selected["selection"] = selected.get("selection") or "target_routed_l3_policy"
    return selected


def _install_formal_model_simulator(target: str) -> tuple[dict, str | None]:
    """Select and install the trusted model-tile engine, returning prior ambient state for audit."""
    selected = _formal_model_simulator(target)
    required = os.environ.get("MERLIN_REQUIRED_RTL_ENGINE", "").strip() or None
    if required is not None and selected.get("engine") != required:
        raise RuntimeError(f"formal model engine {selected.get('engine')!r} differs from required {required!r}")
    inherited = os.environ.get("MERLIN_MESH_SIM")
    os.environ["MERLIN_MESH_SIM"] = selected["engine"]
    return selected, inherited


def private_gate_completion(required, record, *, deferred_reason=None):
    """An explicit operator deferral is separate from a private-model pass."""
    if deferred_reason is not None:
        if not isinstance(deferred_reason, str) or not deferred_reason.strip():
            raise ValueError("private gate deferral requires an operator reason")
        if record.get("models"):
            raise ValueError("cannot defer a private gate after executing models")
        record.update(status="deferred", deferred=True, reason=deferred_reason, passed=False)
        return True
    return bool(required) and record.get("passed") is True


def phase_completion(
    score: Mapping | None, *, required_tier: str = FORMAL_REQUIRED_TIER, functional_hidden: bool = False
) -> tuple[bool, list[str]]:
    """Fail-closed completion predicate for one official grading phase.

    ``functional_pass`` alone is insufficient: an empty/mis-rooted suite used to look like ``0/0`` and
    the headline can omit which tier supplied the evidence.  A formal phase therefore has to be
    non-vacuous, fully passing, gradeable, complete at the predeclared L3 tier, and RTL-backed for every
    passing capsule.  Malformed or absent fields are refusals, never inferred successes.
    """
    if not isinstance(score, Mapping):
        return False, ["score_missing_or_malformed"]

    reasons: list[str] = []
    from merlin.targetgen.expected_refusal import execution_denominator

    n_executable, refusal_failures = execution_denominator(score)
    reasons.extend(refusal_failures)
    n_capsules = score.get("n_capsules")
    n_passed = score.get("n_passed")
    if not isinstance(n_capsules, int) or isinstance(n_capsules, bool) or n_capsules <= 0:
        reasons.append("capsule_set_empty_or_malformed")
    if not isinstance(n_passed, int) or isinstance(n_passed, bool):
        reasons.append("pass_count_missing_or_malformed")
    elif isinstance(n_capsules, int) and not isinstance(n_capsules, bool) and n_passed != n_capsules:
        reasons.append("not_all_capsules_passed")
    if score.get("functional_pass") != 1:
        reasons.append("functional_pass_not_true")
    if score.get("gradeable") is not True:
        reasons.append("numeric_grade_not_gradeable")
    if score.get("integrity_status") != "clean":
        reasons.append("submission_integrity_not_clean")
    if score.get("numeric_all_exact") is not True:
        reasons.append("numeric_exactness_not_complete")
    # Operator capsules emit one kernel and must pass decoded instruction-trace conformance.  Whole
    # models are multi-kernel host/accelerator compositions and have no honest single model-level trace;
    # they instead carry a distinct, fail-closed accelerator-execution check.  Require both applicable
    # scopes, and require their counts to cover the entire admitted denominator -- never stamp a model
    # trace pass for an artifact that does not exist.
    scope = score.get("structural_evidence_scope")
    if not isinstance(scope, Mapping):
        reasons.append("structural_evidence_scope_missing_or_malformed")
    else:
        n_trace = scope.get("n_instruction_trace_capsules")
        n_model = scope.get("n_model_execution_capsules")
        n_host = scope.get("n_provided_host_capsules", 0)
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in (n_trace, n_model, n_host)):
            reasons.append("structural_evidence_scope_counts_malformed")
        else:
            if n_executable is not None and n_trace + n_model + n_host != n_executable:
                reasons.append("structural_evidence_scope_denominator_mismatch")
            if n_trace > 0 and score.get("trace_all_pass") is not True:
                reasons.append("trace_conformance_not_complete")
            if n_model > 0 and score.get("model_execution_all_pass") is not True:
                reasons.append("model_execution_evidence_not_complete")
            if n_host > 0 and score.get("provided_host_execution_all_pass") is not True:
                reasons.append("provided_host_execution_evidence_not_complete")
    if score.get("structural_evidence_all_pass") is not True:
        reasons.append("structural_evidence_not_complete")

    # Cohort selection happens before the scored denominator.  Require its arithmetic and policy in the
    # formal record so a hidden source-pool capsule cannot disappear through an undocumented filter.
    # `frozen_target_capability_operand_dtype` is code-derived after freeze and excludes only a dtype
    # absent from every frozen target capability; it does not expose held-out names to the agent.
    admission = score.get("cohort_admission")
    if not isinstance(admission, Mapping):
        reasons.append("cohort_admission_missing_or_malformed")
    else:
        policy = admission.get("policy")
        if policy not in {
            "all_discovered",
            "frozen_target_capability_operand_dtype",
            "descriptor_capability_and_resource_v1",
            "descriptor_search_cohort_v1",
        }:
            reasons.append("cohort_admission_policy_invalid")
        source_n = admission.get("n_source_capsules")
        admitted_n = admission.get("n_admitted_capsules")
        capability_excluded_n = admission.get("n_capability_excluded")
        resource_excluded_n = admission.get("n_resource_excluded")
        search_excluded_n = admission.get("n_search_excluded", 0)
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v < 0
            for v in (source_n, admitted_n, capability_excluded_n, resource_excluded_n, search_excluded_n)
        ):
            reasons.append("cohort_admission_counts_malformed")
        else:
            if source_n <= 0 or admitted_n <= 0:
                reasons.append("cohort_admission_vacuous")
            if source_n != (admitted_n + capability_excluded_n + resource_excluded_n + search_excluded_n):
                reasons.append("cohort_admission_arithmetic_invalid")
            if isinstance(n_capsules, int) and not isinstance(n_capsules, bool) and admitted_n != n_capsules:
                reasons.append("cohort_admission_denominator_mismatch")
        for field in ("excluded_name_set_sha256", "admitted_name_set_sha256"):
            digest = admission.get(field)
            if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                reasons.append(f"cohort_admission_{field}_invalid")
        if policy == "descriptor_capability_and_resource_v1":
            if admission.get("resource_policy") != "representative_l3_capstones_v1":
                reasons.append("cohort_admission_resource_policy_invalid")
            required_models = admission.get("required_admitted_models")
            if not isinstance(required_models, list) or (
                not required_models and not CG.capstones_withheld_disclosed(admission)
            ):
                reasons.append("cohort_admission_required_models_missing")
        if policy == "descriptor_search_cohort_v1":
            if not isinstance(admission.get("search_policy"), str) or not admission["search_policy"]:
                reasons.append("cohort_admission_search_policy_missing")
            digest = admission.get("included_name_set_sha256")
            if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                reasons.append("cohort_admission_included_name_set_sha256_invalid")

    # The diagnostic score denominator deliberately excludes work that was never measured. Formal
    # completion must not inherit that smaller denominator: otherwise a screen budget, model timeout,
    # deferred capstone, or hidden capsule marked ineligible can disappear while the surviving subset
    # reports all-pass. Require each unmeasured count explicitly and require zero.
    unmeasured_counts = (
        "n_not_graded_ineligible",
        "n_gated_deferred",
        "n_screened_only",
        "n_budget_exhausted",
        "n_incomplete",
        "n_not_gradeable_no_oracle",
    )
    for field in unmeasured_counts:
        value = score.get(field)
        if not isinstance(value, int) or isinstance(value, bool):
            reasons.append(f"{field}_missing_or_malformed")
        elif value != 0:
            reasons.append(f"{field}_nonzero")

    tier_reached = score.get("tier_reached")
    tier_count = tier_reached.get(required_tier) if isinstance(tier_reached, Mapping) else None
    if not isinstance(tier_count, int) or isinstance(tier_count, bool):
        reasons.append(f"{required_tier}_count_missing_or_malformed")
    elif n_executable is not None and tier_count != n_executable:
        reasons.append(f"not_all_capsules_reached_{required_tier}")

    if functional_hidden:
        if required_tier != "L2":
            reasons.append("functional_hidden_requires_L2")
        reasons.extend(HCP.evidence_failures(score))
    else:
        evidence = score.get("pass_evidence")
        rtl_backed = evidence.get("rtl_backed") if isinstance(evidence, Mapping) else None
        if not isinstance(rtl_backed, int) or isinstance(rtl_backed, bool):
            reasons.append("rtl_backed_count_missing_or_malformed")
        elif n_executable is not None and rtl_backed != n_executable:
            reasons.append("not_all_capsules_rtl_backed")
    return not reasons, reasons


def _phase_manifest(score: Mapping, *, required_tier: str, functional_hidden: bool = False) -> dict:
    complete, failures = phase_completion(score, required_tier=required_tier, functional_hidden=functional_hidden)
    return {
        "passed": score.get("public_passed")
        or score.get("hidden_passed")
        or f"{score.get('n_passed')}/{score.get('n_capsules')}",
        "functional_pass": score.get("functional_pass"),
        "n_passed": score.get("n_passed"),
        "n_capsules": score.get("n_capsules"),
        **{
            key: score[key]
            for key in (
                "device_lane_scored_pass",
                "device_evidence_count",
                "spec_qualified_device_pass",
                "device_unqualified_pass",
                "host_lane_scored_pass",
                "host_guard_pass",
                "host_guard_total",
            )
            if key in score
        },
        "gradeable": score.get("gradeable"),
        "integrity_status": score.get("integrity_status"),
        "numeric_all_exact": score.get("numeric_all_exact"),
        "trace_all_pass": score.get("trace_all_pass"),
        "model_execution_all_pass": score.get("model_execution_all_pass"),
        "structural_evidence_all_pass": score.get("structural_evidence_all_pass"),
        "provided_host_execution_all_pass": score.get("provided_host_execution_all_pass"),
        "structural_evidence_scope": score.get("structural_evidence_scope"),
        "trace_requirement_summary": score.get("trace_requirement_summary"),
        "speed_warnings": score.get("speed_warnings"),
        **({"expected_refusal_scope": score["expected_refusal_scope"]} if "expected_refusal_scope" in score else {}),
        "unmeasured_counts": {
            field: score.get(field)
            for field in (
                "n_not_graded_ineligible",
                "n_gated_deferred",
                "n_screened_only",
                "n_budget_exhausted",
                "n_incomplete",
                "n_not_gradeable_no_oracle",
            )
        },
        "highest_tier": score.get("highest_tier"),
        "tier_reached": score.get("tier_reached"),
        "pass_evidence": score.get("pass_evidence"),
        "cohort_admission": score.get("cohort_admission"),
        "formal_complete": complete,
        "completion_failures": failures,
        **(
            {
                "functional_hidden_evidence": score.get("functional_hidden_evidence"),
                "validation_mode": "functional_spike",
                "required_tier": "L2",
                "claim": "functional_corroboration",
                "rtl_certified": False,
            }
            if functional_hidden
            else {}
        ),
    }


def _roots(spec: str) -> list[str]:
    """A comma-separated root list. A target's graded suite spans sibling capsule CATEGORIES, so one
    path cannot name it; the launcher resolves them from the descriptor and passes them through here."""
    return [s for s in (x.strip() for x in str(spec).split(",")) if s]


def _score(
    pkg,
    capsules,
    runs_root,
    labels,
    no_oracle,
    *,
    context: InvocationContext,
    contract=None,
    step_timeout_s=900,
    hidden_capsule_mode="rtl",
):
    if no_oracle and getattr(context, "candidate_policy", None) is not None:
        raise ValueError("candidate compilation selection requires oracle evaluation")
    # Resolve the TARGET'S OWN oracle ladder from its contract (external_backend->program_oracle,
    # chipyard->spike/verilator, else arc) — never pass None here, which historically fell back to the
    # gemmini spike/verilator MLIR-lowering oracle and mis-graded atlas (torch-mlir run_lowering.py crash).
    # `{}` = honest no-oracle (L0/L1/trace only). sim_via is self-resolved from the contract.
    adapters = {} if no_oracle else CR.oracle_adapters(context.target, **oracle_kwargs(context))
    functional_hidden = hidden_capsule_mode == "functional_spike"
    if functional_hidden:
        cfg = CR._config_for_target(context.target, None, "i8xi8_i32")
        if (
            labels != {"hidden"}
            or no_oracle
            or "L2" not in adapters
            or cfg.tier_sim.get("L2") != "spike"
            or "L2" in cfg.rtl_tiers
        ):
            raise RuntimeError("functional hidden policy requires the actual non-RTL Spike L2 adapter")
        adapters = {"L2": adapters["L2"]}
    return CG.grade(
        pkg,
        capsules_root=_roots(capsules),
        runs_root=runs_root,
        model_snapshot_root=Path(runs_root).resolve() / ".private_model_sources",
        labels=labels,
        contract=str(Path(contract).resolve()) if contract else str(context.repo / "merlin/contract"),
        oracle_adapters=adapters,
        timeout=step_timeout_s,
        target=context.target,
        no_oracle=no_oracle,
        # The public set was materialized from the descriptor before the run.  The hidden
        # pool cannot reveal names there, so derive its hardware-capable cohort only here,
        # after freeze, outside the sandbox.  The score seals the source/admitted counts.
        capability_admission=labels == {"hidden"},
        **({"functional_hidden_tier": "L2"} if functional_hidden else {}),
    )


def _cost_phrase(proc: dict) -> str:
    """Render the money field so a notional figure can never be read as a spend."""
    if proc.get("estimated_cost_usd") is not None:
        return f"cost=${proc['estimated_cost_usd']}"
    notional = proc.get("subscription_notional_usd")
    if notional is not None:
        return f"cost=n/a ({proc.get('billing_mode') or 'notional'}: ${notional} notional)"
    return f"cost=n/a ({proc.get('cost_unavailable_reason') or 'no usage metadata'})"


def _verify_formal_readback_policy(run_dir: Path, context: InvocationContext) -> None:
    """Formal grading cannot select a different transport from the admitted run."""
    from merlin_experiments.phase1.candidate_execution import verify_selection

    path = run_dir / "environment.yaml"
    if path.is_symlink():
        raise RuntimeError("formal run environment must not be indirect")
    if not path.is_file():
        verify_readback_record(context, None)
        verify_selection(context, None)
        return
    record = yaml.safe_load(path.read_bytes())
    if not isinstance(record, dict):
        raise RuntimeError("formal run environment is malformed")
    verify_readback_record(context, record.get("readback_policy"))
    verify_selection(context, record.get("candidate_compilation"))


@selected_child
def main(argv: list[str] | None = None, *, context: InvocationContext | None = None) -> int:
    """Retain original API admission across public, hidden and private grading."""
    selection = argparse.ArgumentParser(add_help=False)
    add_context_arguments(selection)
    selection.add_argument("--run-dir")
    selection.add_argument("--workspace", type=Path)
    early, _ = selection.parse_known_args(argv)
    if early.run_dir is None:
        return _main(argv, context=context)
    manifest = Path(early.run_dir).absolute() / "input_bundle_manifest.yaml"
    environment_path = manifest.parent / "environment.yaml"
    if environment_path.is_symlink():
        raise ValueError("formal original run environment is indirect")
    environment = yaml.safe_load(environment_path.read_bytes()) if environment_path.is_file() else {}
    if not isinstance(environment, dict):
        raise ValueError("formal original run environment is malformed")
    if not manifest.exists() and not manifest.is_symlink():
        if environment.get("compiler_tool_profile") is not None:
            raise ValueError("formal original compiler profile archive is missing")
        return _main(argv, context=context)  # Historical unprofiled runs keep their policy.
    if manifest.is_symlink() or manifest.resolve() != manifest:
        raise ValueError("formal compiler profile requires the original ordinary archived manifest")
    bundle = yaml.safe_load(manifest.read_bytes())
    if not isinstance(bundle, dict) or bundle.get("compiler_tool_profile") is None:
        if environment.get("compiler_tool_profile") is not None:
            raise ValueError("formal original compiler profile was removed")
        return _main(argv, context=context)
    from merlin_experiments.phase1.run_inputs import bundle_manifest_identity

    if environment.get("compiler_tool_profile") != bundle["compiler_tool_profile"] or environment.get(
        "bundle_manifest_sha256"
    ) != bundle_manifest_identity(manifest, bundle):
        raise ValueError("formal compiler profile differs from the original run record")
    if early.workspace is None:
        raise ValueError("formal compiler profile requires its original frozen workspace")
    original_context = context if context is not None else resolve_context(early, selection)
    from merlin_experiments.phase1.brokers.common_transforms import CommonTransformService

    owner = CommonTransformService(
        workspace=early.workspace.absolute(), bundle_manifest=manifest, repo=original_context.repo
    )
    from merlin.targetgen.target_experiment import load_target_experiment
    from merlin_experiments.phase1.feedback.compiler_profile_runtime import original_compiler_execution

    target = load_target_experiment(original_context.descriptor)
    with original_compiler_execution(
        owner,
        target_experiment=target,
        candidate=manifest.parent / "submission",
        work_root=manifest.parent / "_qa_work" / "formal_profile_execution",
    ):
        # Keep the caller's context convention, including installed explicit
        # corpus requirements; profile selection does not enable legacy defaults.
        return _main(argv, context=context)


def _main(argv: list[str] | None = None, *, context: InvocationContext | None = None) -> int:
    ap = argparse.ArgumentParser()
    add_context_arguments(ap)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workspace", type=Path, help="Frozen Phase 1 workspace for selected RTL facts")
    ap.add_argument("--rtl-facts", type=Path, help="Selected facts in that workspace's frozen input snapshot")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", default="unknown")
    ap.add_argument("--qa-timeout", type=int, default=900, help="Selected per-step grading timeout in seconds")
    ap.add_argument(
        "--capsules",
        default=None,
        help="comma-separated capsule roots for the PUBLIC/dev phase. The launcher resolves "
        "these from the target descriptor (primary corpus + its sibling categories); "
        "the default is the shared parent and is only right for a target whose corpus "
        "IS that parent.",
    )
    ap.add_argument(
        "--hidden-capsules",
        default=None,
        help="comma-separated capsule roots for the HIDDEN phase (defaults to --capsules). "
        "The launcher passes the target's own hidden dir so the public-only "
        "materialized subset does not yield an empty hidden grade.",
    )
    ap.add_argument(
        "--contract", default=None, help="optional frozen contract root used to resolve capsule inheritance"
    )
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--validation-scope", choices=("full", "capsules"), default="full")
    ap.add_argument("--skip-hidden", action="store_true")
    ap.add_argument(
        "--hidden-capsule-mode",
        choices=HCP.MODES,
        default="",
        help="operator hidden validation after freeze; functional_spike supplies no RTL certification",
    )
    ap.add_argument(
        "--private-full-model-spec",
        type=Path,
        help="operator-only frozen validation input; never passed to an authoring workspace",
    )
    ap.add_argument(
        "--instruction-selection",
        type=Path,
        help="operator-only reviewed public instruction source/tool/policy declaration; no saved authority",
    )
    ap.add_argument(
        "--defer-private-full-models",
        metavar="REASON",
        help="operator deferral; records the gate as deferred, never passed",
    )
    a = ap.parse_args(argv)
    if a.instruction_selection is not None and a.private_full_model_spec is None:
        ap.error("--instruction-selection requires --private-full-model-spec")
    if a.defer_private_full_models is not None and a.private_full_model_spec is not None:
        ap.error("private models cannot be supplied and deferred together")
    if a.qa_timeout < 1:
        ap.error("--qa-timeout must be positive")
    if a.rtl_facts is not None:
        if a.workspace is None:
            ap.error("--rtl-facts requires --workspace")
        from ..frozen_facts import select

        select(a.workspace, a.rtl_facts)
    legacy_context = context is not None
    context = resolve_context(a, ap, context)
    instruction_inputs = (
        instruction_declaration.read(a.instruction_selection, target=context.target)
        if a.instruction_selection is not None
        else None
    )
    if a.capsules is None:
        if not legacy_context:
            ap.error("installed formal grading requires explicit --capsules")
        a.capsules = str(context.repo / "merlin/contract/capsules")
    if not legacy_context:
        if a.contract is None:
            ap.error("installed formal grading requires explicit --contract")
        if a.hidden_capsules is None and not a.skip_hidden:
            ap.error("installed formal grading requires --hidden-capsules or explicit --skip-hidden")
    run_dir = Path(a.run_dir).absolute() if a.validation_scope == "capsules" else Path(a.run_dir)
    _verify_formal_readback_policy(run_dir, context)
    hidden_policy = HCP.resolve(context.descriptor, a.hidden_capsule_mode)
    functional_hidden = hidden_policy["mode"] == "functional_spike"
    if functional_hidden and (a.no_oracle or a.skip_hidden):
        ap.error("functional hidden corroboration requires the complete measured hidden phase")
    environment_path = run_dir / "environment.yaml"
    environment = yaml.safe_load(environment_path.read_bytes()) if environment_path.is_file() else {}
    from merlin_experiments.phase1.feedback import capsule_certification as CC

    CC.verify_scope(a.validation_scope, environment)
    if a.validation_scope == "capsules" and (a.no_oracle or a.skip_hidden):
        ap.error("capsule certification requires both measured public and selected hidden phases")
    HCP.verify_record(hidden_policy, environment.get("hidden_capsule_validation"))
    pkg = run_dir / "submission"
    from . import capsule_qualification_replay as imported_capsules

    imported = imported_capsules.selected(
        run_dir,
        context=context,
        candidate=pkg,
        capsules=a.capsules,
        hidden_capsules=a.hidden_capsules or a.capsules,
        contract=a.contract,
        facts=a.rtl_facts,
    )
    if imported is not None and (a.no_oracle or a.skip_hidden or a.validation_scope != "full"):
        ap.error("imported capsule observations require complete unpaid external full validation")
    if imported is not None:
        from merlin.targetgen.shared_pass_context import active_shared_pass_requirement

        if active_shared_pass_requirement() is not None:
            ap.error("imported capsule observations do not qualify the selected shared-pass compiler interfaces")

    from .public_scalability_gate import require_complete, run_gate

    public_resources = (
        imported["resource_producer_epoch"]["result"]
        if imported is not None
        else run_gate(
            run_dir=run_dir,
            candidate=pkg,
            context=context,
            capsules_root=a.capsules,
            contract=a.contract,
            facts_path=a.rtl_facts,
        )
    )
    require_complete(public_resources)

    # Pin whole-model tile certification to the simulator assigned to the formal RTL tier by the
    # target's own manifest.  An inherited MERLIN_MESH_SIM=spike must not silently turn an L3 claim into
    # a functional-model result; each tile also records and is checked for derived_from_rtl and
    # cycle_accurate evidence by capsule_grade.model_execution_check.
    try:
        _formal_mesh_selection, _inherited_mesh_sim = _install_formal_model_simulator(context.target)
    except Exception as exc:  # noqa: BLE001 — formal grading must fail closed, never demote fidelity
        raise SystemExit(f"cannot resolve formal whole-model simulator: {exc}") from exc
    _formal_mesh_sim = _formal_mesh_selection["engine"]

    # Only answer-free, pinned launch inputs enter public owned-host compilation.
    from . import public_owned_host_selection

    os.environ.pop(public_owned_host_selection.ENV, None)
    if a.private_full_model_spec is not None:
        from merlin.compile.model_execution_inputs import file_sha256

        public_host_selection = public_owned_host_selection.prepare(
            a.private_full_model_spec,
            a.instruction_selection,
            target=context.target,
            output=run_dir.absolute() / "public_owned_host_build_selection.json",
            selected_facts=a.rtl_facts,
            selected_facts_sha256=file_sha256(a.rtl_facts) if a.rtl_facts is not None else None,
            descriptor=context.descriptor,
        )
        os.environ[public_owned_host_selection.ENV] = json.dumps(public_host_selection, sort_keys=True)

    # --- public/dev phase ---
    (run_dir / "grading_public").mkdir(parents=True, exist_ok=True)
    pub = (
        CC._read(imported["numerical_producer_epoch"]["public"]["score"])
        if imported is not None
        else CC.grade(
            run_dir,
            capsules=a.capsules,
            labels={"public", "dev"},
            context=context,
            contract=a.contract,
            facts=a.rtl_facts,
            timeout_s=a.qa_timeout,
        )
        if a.validation_scope == "capsules"
        else _score(
            str(pkg),
            a.capsules,
            str(run_dir / "grading_public"),
            {"public", "dev"},
            a.no_oracle,
            context=context,
            contract=a.contract,
            step_timeout_s=a.qa_timeout,
        )
    )
    if a.validation_scope == "full" and imported is None:
        (run_dir / "grading_public" / "score_capsule.json").write_text(json.dumps(pub, indent=2))

    # The functional public denominator is separate from core RTL and hidden validation.
    from .public_scalability import attach as attach_scalability

    attach_scalability(
        pub,
        pkg,
        context=context,
        output=run_dir / "grading_public_scalability",
        timeout=a.qa_timeout,
        contract=a.contract,
    )

    # --- iteration_000 snapshot (dummy = one-shot; a real repairing agent appends more) ---
    it = run_dir / "iterations" / "iteration_000"
    it.mkdir(parents=True, exist_ok=True)
    (it / "capsule_status_after.yaml").write_text(
        yaml.safe_dump({c["capsule"]: c["status"] for c in pub.get("per_capsule", [])}, sort_keys=True)
    )
    (it / "first_failure.yaml").write_text(yaml.safe_dump(pub.get("first_failure_planes", {})))
    (it / "notes.md").write_text(
        "iteration_000: independently reopened original capsule observations; no new capsule execution.\n"
        if imported is not None
        else "iteration_000: initial submission grade (public/dev).\n"
    )

    # --- freeze, then hidden phase (immutability enforced) ---
    frozen = freeze_run.freeze(run_dir, repo=context.repo)
    required_full_models = PFM.requirements_for(context.descriptor)
    required_full_programs = PFM.program_requirements_for(context.descriptor)
    required_loader_env = PFM.loader_env_requirements_for(context.descriptor)
    overlap = False
    if (
        imported is None
        and a.validation_scope == "full"
        and os.environ.get("MERLIN_FORMAL_OVERLAP_PRIVATE", "1") == "1"
        and "MERLIN_COMPUTE_CPUS" in os.environ
        and not a.skip_hidden
        and required_full_models
        and a.private_full_model_spec is not None
    ):
        from merlin.common.cpu_pool import current_thread_owns_cpu_lease

        overlap = _formal_overlap_shares_compute(os.environ)
        if overlap and (threading.active_count() != 1 or current_thread_owns_cpu_lease()):
            overlap = False  # Never fork a live grader thread or held CPU lease.
        if not overlap:
            print("formal private overlap unavailable; grading serially", file=sys.stderr, flush=True)
    hid = (
        CC._read(imported["numerical_producer_epoch"]["hidden"]["score"])
        if imported is not None
        else {"available": False}
    )
    hidden_pid = None
    if not a.skip_hidden and imported is None:
        # re-hash the submission right before hidden grading; refuse if it changed since freeze
        recheck = hash_tree(pkg)["sha256"]
        mutated = recheck != frozen["submission_sha256"]
        import datetime as _dt

        fj = json.loads((run_dir / "freeze.json").read_text())
        fj["hidden_grading_started_at"] = _dt.datetime.now(_dt.UTC).isoformat()
        fj["submission_sha256_recheck"] = recheck
        fj["workspace_mutable_after_freeze"] = bool(mutated)
        if functional_hidden:
            fj["hidden_capsule_validation"] = hidden_policy
        (run_dir / "freeze.json").write_text(json.dumps(fj, indent=2))
        if mutated:
            raise SystemExit(
                f"FREEZE VIOLATION: submission changed after freeze "
                f"({frozen['submission_sha256'][:12]} -> {recheck[:12]}); refusing hidden grade"
            )
        (run_dir / "grading_hidden").mkdir(parents=True, exist_ok=True)
        if overlap:
            # No hidden source is read before the freeze/recheck. The fork gets its own
            # process-wide facts binding and compiler profile state; neither side changes
            # the CPU environment or affinity, so both lease from the one shared pool.
            # A stale score can never stand in for this child; both join before publication.
            hidden_score_path = run_dir / "grading_hidden" / "score_capsule.json"
            hidden_score_path.unlink(missing_ok=True)
            sys.stdout.flush()
            sys.stderr.flush()
            hidden_pid = os.fork()
            if hidden_pid == 0:
                status = 1
                try:
                    hidden_score = _score(
                        str(pkg),
                        (a.hidden_capsules or a.capsules),
                        str(run_dir / "grading_hidden"),
                        {"hidden"},
                        a.no_oracle,
                        context=context,
                        contract=a.contract,
                        step_timeout_s=a.qa_timeout,
                        **({"hidden_capsule_mode": hidden_policy["mode"]} if functional_hidden else {}),
                    )
                    hidden_score_path.write_text(json.dumps(hidden_score, indent=2))
                    status = 0
                except BaseException as exc:  # noqa: BLE001 -- child cannot certify on any failure
                    print(f"hidden formal child failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                finally:
                    for stream in (sys.stdout, sys.stderr):
                        try:
                            stream.flush()
                        except (OSError, ValueError):
                            pass  # The exit status alone carries the child's verdict.
                    os._exit(status)
        else:
            hid = (
                CC.grade(
                    run_dir,
                    capsules=(a.hidden_capsules or a.capsules),
                    labels={"hidden"},
                    context=context,
                    contract=a.contract,
                    facts=a.rtl_facts,
                    timeout_s=a.qa_timeout,
                    hidden_mode=hidden_policy["mode"],
                )
                if a.validation_scope == "capsules"
                else _score(
                    str(pkg),
                    (a.hidden_capsules or a.capsules),
                    str(run_dir / "grading_hidden"),
                    {"hidden"},
                    a.no_oracle,
                    context=context,
                    contract=a.contract,
                    step_timeout_s=a.qa_timeout,
                    **({"hidden_capsule_mode": hidden_policy["mode"]} if functional_hidden else {}),
                )
            )
            if a.validation_scope == "full":
                (run_dir / "grading_hidden" / "score_capsule.json").write_text(json.dumps(hid, indent=2))

    public_phase = _phase_manifest(pub, required_tier=FORMAL_REQUIRED_TIER)
    public_phase.update(
        {
            "numeric_all_exact": pub.get("numeric_all_exact"),
            "trace_all_pass": pub.get("trace_all_pass"),
            "model_execution_all_pass": pub.get("model_execution_all_pass"),
            "structural_evidence_all_pass": pub.get("structural_evidence_all_pass"),
            "structural_evidence_scope": pub.get("structural_evidence_scope"),
            "first_failure_planes": pub.get("first_failure_planes"),
        }
    )
    if a.validation_scope == "capsules":
        try:
            CC.publish(run_dir, descriptor=context.descriptor, resources=public_resources)
        except (ValueError, OSError, KeyError) as exc:
            print(f"capsule certification incomplete: {exc}", file=sys.stderr, flush=True)
            return 1
        return 0
    hidden_status = None
    model_check_background = None
    selected_numerics = None
    try:
        private_models: dict = {
            "schema": PFM.RESULT_SCHEMA,
            "passed": False,
            "required_models": list(required_full_models),
            "models": [],
            "reason": "operator-private full-model validation input was not supplied",
        }
        # The numerical half of the private gate: the static gate's linked programs, executed on the
        # engines the descriptor declares, after the freeze. A malformed declaration is a grading error.
        execution_gate = PFX.gate_for(context.descriptor, required_programs=required_full_programs)
        private_execution: dict | None = (
            None
            if execution_gate is None
            else PFX.not_run(execution_gate, "the static private full-model gate did not pass")
        )
        if required_full_models and a.private_full_model_spec is not None:
            try:
                source_freeze = _private_source_freeze_for_formal(
                    run_dir,
                    a.private_full_model_spec,
                    context.target,
                    workspace=a.workspace,
                    repo=context.repo,
                    descriptor=context.descriptor,
                )
                if source_freeze is None:
                    raise ValueError(
                        "private full-model certification requires a fresh run-owned authored-source freeze"
                    )
                from . import private_numerical_selection as numerical_selection

                selected_numerics = numerical_selection.read(a.private_full_model_spec)
                if selected_numerics is not None:
                    model_check_background = numerical_selection.OfficialCheck(
                        pkg,
                        run_dir,
                        required_full_programs,
                        selected_numerics["deadline_unix"],
                    )
                    private_models, private_execution = numerical_selection.consume(
                        run_dir=run_dir,
                        descriptor=context.descriptor,
                        submission=pkg,
                        private_spec_path=a.private_full_model_spec,
                        after_static=model_check_background.start,
                    )
                else:
                    instruction_selection = (
                        instruction_coordinator.prepare(
                            instruction_inputs,
                            target=context.target,
                            output=run_dir.absolute() / "grading_private_instruction_selection",
                        )
                        if instruction_inputs is not None
                        else None
                    )
                    with selected_input_facts(
                        a.private_full_model_spec, target=context.target, required_models=required_full_models
                    ) as facts_binding:
                        from .private_result_format_selection import from_run as result_format_for_run

                        result_format_selection = result_format_for_run(run_dir, target=context.target)
                        if instruction_selection is not None:
                            instruction_selection.require_facts(facts_binding)
                        private_models = PFM.run(
                            pkg,
                            a.private_full_model_spec,
                            target=context.target,
                            required_models=required_full_models,
                            required_programs=required_full_programs,
                            loader_env_requirements=required_loader_env,
                            out=run_dir / "grading_private_full_models",
                            source_freeze=source_freeze,
                            source_freeze_root=(run_dir / "private_full_model_input" / "sources")
                            if source_freeze
                            else None,
                            build_options=PFX.build_options(execution_gate) if execution_gate is not None else None,
                            **(
                                {"native_result_format_selection": result_format_selection}
                                if result_format_selection is not None
                                else {}
                            ),
                            **(
                                {"linked_elf_admission": instruction_selection.service}
                                if instruction_selection is not None
                                else {}
                            ),
                        )
                        if instruction_selection is not None:
                            instruction_selection.require_facts(facts_binding)
                            private_models["instruction_selection"] = instruction_selection.record()
                        if result_format_selection is not None:
                            result_format_selection.verify()
                        if execution_gate is not None and private_models.get("passed") is True:
                            # Inside the facts binding: an RTL engine is cited against the facts the build used.
                            try:
                                private_execution = PFX.run(
                                    private_models,
                                    execution_gate,
                                    target=context.target,
                                    static_out=run_dir / "grading_private_full_models",
                                    max_workers=int(os.environ.get("MERLIN_PRIVATE_EXECUTION_WORKERS", "1")),
                                )
                            except Exception as exc:  # noqa: BLE001 -- an execution refusal is an incomplete gate
                                private_execution = PFX.not_run(execution_gate, f"{type(exc).__name__}: {exc}")
                    private_models["fact_reader_binding"] = facts_binding
                if (
                    _private_source_freeze_for_formal(
                        run_dir,
                        a.private_full_model_spec,
                        context.target,
                        workspace=a.workspace,
                        repo=context.repo,
                        descriptor=context.descriptor,
                    )
                    != source_freeze
                ):
                    raise ValueError("run-owned private source snapshot changed during linked builds")
            except Exception as exc:  # noqa: BLE001 -- missing private evidence is an incomplete run
                private_models["passed"] = False
                private_models["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if hidden_pid is not None:
            _pid, hidden_status = os.waitpid(hidden_pid, 0)
    if hidden_pid is not None:
        if not os.WIFEXITED(hidden_status) or os.WEXITSTATUS(hidden_status) != 0:
            if model_check_background is not None:
                model_check_background.close()
            raise SystemExit("hidden formal child failed; refusing phase 1 qualification")
        hid = json.loads(hidden_score_path.read_text())
    if hash_tree(pkg)["sha256"] != frozen["submission_sha256"]:
        if model_check_background is not None:
            model_check_background.close()
        raise SystemExit("FREEZE VIOLATION: submission changed during formal grading")
    if (
        imported is not None
        and imported_capsules.verify(imported["receipt"], descriptor=context.descriptor) != imported
    ):
        raise ValueError("imported capsule qualification changed during external validation")
    hidden_phase = _phase_manifest(
        hid,
        required_tier=hidden_policy["required_tier"],
        functional_hidden=functional_hidden,
    )
    if a.skip_hidden:
        hidden_phase["passed"] = "not_run"
        hidden_phase["completion_failures"] = ["hidden_grade_skipped"]
        hidden_phase["formal_complete"] = False
    # A descriptor with no private full-model declaration cannot silently make a new
    # Phase 1 success claim.  Older diagnostic experiments remain runnable, incomplete.
    private_models_complete = bool(required_full_models) and private_models.get("passed") is True
    # A declared, required execution gate holds completion; a declared deferral is recorded on it.
    private_execution_complete = (
        execution_gate is None or execution_gate["required"] is False or (private_execution or {}).get("passed") is True
    )
    if selected_numerics is not None:
        from merlin.compile.model_execution_inputs import strict_tree_sha256

        private_execution_complete = numerical_selection.complete(
            private_execution,
            static=private_models,
            gate={"programs": required_full_programs},
            candidate_sha256=strict_tree_sha256(pkg)["sha256"],
        )
    model_check_official = {"passed": False, "reason": "private model inputs unavailable"}
    if model_check_background is not None:
        try:
            model_check_official = model_check_background.result()
        except Exception as exc:  # noqa: BLE001 -- unchanged official gate failures remain incomplete
            model_check_official = {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    elif (
        context.target == "gemmini"  # target-ok: Explicit Gemmini full-model Phase 1 gate.
        and required_full_models
        and private_models_complete
        and a.private_full_model_spec is not None
    ):
        from . import model_check_official as MCO

        try:
            model_check_official = MCO.run_gate(pkg, run_dir, required_full_programs, mode="fast", model_workers=3)
        except Exception as exc:  # noqa: BLE001 -- an incomplete host gate never certifies a run
            model_check_official = {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    model_check_complete = (
        context.target != "gemmini"  # target-ok: Explicit Gemmini full-model Phase 1 gate.
        or model_check_official.get("passed") is True
    )
    public_resources_complete = (
        public_resources.get("required") is False or public_resources.get("resource_complete") is True
    )
    if public_resources.get("required") is True:
        from merlin_experiments.phase2.contracts import exact_tree_record

        public_resources_complete = bool(
            public_resources_complete and exact_tree_record(pkg)["sha256"] == public_resources.get("candidate_sha256")
        )
    formal_grade_complete = bool(
        public_phase["formal_complete"]
        and hidden_phase["formal_complete"]
        and private_models_complete
        and private_execution_complete
        and model_check_complete
        and public_resources_complete
        and pub.get("public_scalability", {}).get("passed", True) is True
    )
    completion_failures = [
        *(f"public:{reason}" for reason in public_phase["completion_failures"]),
        *(f"hidden:{reason}" for reason in hidden_phase["completion_failures"]),
        *([] if private_models_complete else ["private_full_models:incomplete"]),
        *([] if private_execution_complete else ["private_full_model_execution:incomplete"]),
        *([] if model_check_complete else ["model_check_official:incomplete"]),
        *([] if public_resources_complete else ["public_codegen_resources:incomplete"]),
        *(
            []
            if pub.get("public_scalability", {}).get("passed", True) is True
            else ["public_spike_scalability:incomplete"]
        ),
    ]

    # --- process metrics (from launcher), env, run_manifest ---
    environment_path = run_dir / "environment.yaml"
    environment = yaml.safe_load(environment_path.read_bytes()) if environment_path.is_file() else {}
    qualification_only = isinstance(environment, Mapping) and environment.get("qualification_only") is True
    text_files = {
        row.get("name"): row.get("sha256")
        for row in (environment.get("treatment_snapshot") or {}).get("files", [])
        if isinstance(row, Mapping) and row.get("name") in {"served/TASK.md", "archived/TASK.md"}
    }
    errata = environment.get("operator_errata") or {}
    if errata:
        text_files["archived/ERRATA.md"] = errata.get("sha256")
    bundle_path = run_dir / "input_bundle_manifest.yaml"
    bundle_document = yaml.safe_load(bundle_path.read_text(encoding="utf-8")) or {} if bundle_path.is_file() else {}
    exact_grants = list(bundle_document.get("allowed") or [])
    ctt = {}
    ctt_path = run_dir / "cost_time_toolcalls.yaml"
    if ctt_path.is_file():
        ctt = yaml.safe_load(ctt_path.read_text()) or {}

    manifest = {
        "run_id": run_dir.name,
        **({"qualification_only": True, "authoring_converged": False} if qualification_only else {}),
        "arm": a.arm,
        "operator_text_sha256": text_files,
        "assisted_grants": exact_grants if a.arm == "merlin_assisted" else [],
        "model": a.model,
        "grading_budget": {"step_timeout_s": a.qa_timeout},
        "repo_sha": frozen["repo_sha"],
        "submission_sha256": frozen["submission_sha256"],
        "frozen_at": frozen["frozen_at"],
        "integrity_status": pub.get("integrity_status"),
        "integrity_exempt": pub.get("integrity_exempt"),
        "public_dev": public_phase,
        **({"public_scalability": pub["public_scalability"]} if "public_scalability" in pub else {}),
        "hidden": hidden_phase,
        **({"hidden_capsule_validation": hidden_policy} if functional_hidden else {}),
        "private_full_models": private_models,
        **(
            {"model_check_official": model_check_official}
            if context.target == "gemmini"  # target-ok: Explicit Gemmini full-model Phase 1 gate.
            else {}
        ),
        "public_codegen_resources": public_resources,
        **(
            {
                "capsule_observation_reuse": {
                    "qualification": imported["receipt"],
                    "numerical_producer_epoch": imported["numerical_producer_epoch"],
                    "resource_producer_epoch": imported["resource_producer_epoch"],
                    "new_capsule_execution": False,
                }
            }
            if imported is not None
            else {}
        ),
        **({} if private_execution is None else {"private_full_model_execution": private_execution}),
        "completion": {
            "formal_grade_complete": formal_grade_complete,
            **({"phase1_authoring_complete": False} if qualification_only else {}),
            "required_tier": FORMAL_REQUIRED_TIER,
            **(
                {"hidden_required_tier": "L2", "hidden_validation_mode": "functional_spike"}
                if functional_hidden
                else {}
            ),
            "required_full_models": list(required_full_models),
            "required_full_programs": {name: list(required_full_programs[name]) for name in required_full_models},
            "failures": completion_failures,
        },
        "cycles_diagnostic": pub.get("cycles_diagnostic", {}),
        "process": {
            "wall_time_seconds": ctt.get("wall_time_seconds"),
            "tokens_total": ctt.get("tokens_total"),
            "tokens_input": ctt.get("tokens_input"),
            "tokens_fresh_input": ctt.get("tokens_fresh_input"),
            "tokens_cache_write": ctt.get("tokens_cache_write"),
            "tokens_cached": ctt.get("tokens_cached"),
            "tokens_output": ctt.get("tokens_output"),
            "tokens_reasoning": ctt.get("tokens_reasoning"),
            "usage_complete": ctt.get("usage_complete"),
            "estimated_cost_usd": ctt.get("estimated_cost_usd"),
            # A subscription-seat run has no per-token spend; its dollars are notional and
            # kept in their own field so nothing sums them into a money budget.
            "billing_mode": ctt.get("billing_mode"),
            "subscription_notional_usd": ctt.get("subscription_notional_usd"),
            "cost_unavailable_reason": ctt.get("cost_unavailable_reason"),
            "tool_calls": ctt.get("tool_calls"),
            "metrics_available": ctt.get("available"),
        },
        "iterations": len(list((run_dir / "iterations").glob("iteration_*"))),
        "oracle_mode": "no_oracle(L0/L1/trace)"
        if a.no_oracle
        else f"contract-routed({'+'.join(sorted(CR.oracle_adapters(context.target)))})",
        # HONEST gradeability: a --no-oracle run is a structure-only smoke — the numeric verdict is
        # withheld (capsules read back not_gradeable_no_oracle, never a numeric pass), so the run is NOT
        # gradeable. A graded run carries gradeable=true. Sourced from the grade score (gradeable flag).
        "gradeable": bool(pub.get("gradeable", not a.no_oracle)),
        "gradeable_reason": (
            None if not a.no_oracle else "numeric oracle unavailable — structural (L0/L1/trace) tiers only"
        ),
        "model_mesh_sim": {
            "required_tier": FORMAL_REQUIRED_TIER,
            "simulator": _formal_mesh_sim,
            "inherited_value_overridden": _inherited_mesh_sim,
            "fidelity": _formal_mesh_selection.get("fidelity"),
            "selection": _formal_mesh_selection.get("selection"),
            "reason": _formal_mesh_selection.get("reason"),
            "passed_over": _formal_mesh_selection.get("passed_over", []),
        },
    }
    (run_dir / "run_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))

    fr = [
        f"# {run_dir.name} — final report ({a.arm})",
        "",
        "| Model | Sealed numerical status |",
        "| --- | --- |",
        *[
            f"| {model} | {(model_check_official.get('models') or {}).get(model, {}).get('status', 'unavailable')} |"
            for model in required_full_models
        ],
        f"| Model kernel RTL | {model_check_official.get('rtl_status', 'unavailable')} |",
        "",
        f"- whole-model validation: {model_check_official.get('whole_model_status', 'unavailable')}",
        f"- integrity: {manifest['integrity_status']} (exempt={manifest['integrity_exempt']})",
        f"- public/dev: functional_pass={manifest['public_dev']['functional_pass']} "
        f"passed={manifest['public_dev']['passed']} highest_tier={manifest['public_dev']['highest_tier']}",
        f"- hidden: {manifest['hidden']['passed']} (after freeze "
        f"{frozen['submission_sha256'][:12] if frozen['submission_sha256'] else 'n/a'})"
        + ("; Spike L2 functional corroboration only, no RTL certification" if functional_hidden else ""),
        f"- process: wall={manifest['process']['wall_time_seconds']}s "
        f"tokens={manifest['process']['tokens_total']} {_cost_phrase(manifest['process'])} "
        f"tool_calls={manifest['process']['tool_calls']} (available={manifest['process']['metrics_available']})",
        f"- oracle_mode: {manifest['oracle_mode']}",
        f"- gradeable: {manifest['gradeable']}"
        + (f" ({manifest['gradeable_reason']})" if manifest.get("gradeable_reason") else ""),
        "",
    ]
    (run_dir / "final_report.md").write_text("\n".join(fr) + "\n")
    print(
        f"graded {run_dir.name}: public functional_pass={pub.get('functional_pass')} "
        f"({manifest['public_dev']['passed']}), hidden={manifest['hidden']['passed']}, "
        f"integrity={manifest['integrity_status']} formal_grade_complete={formal_grade_complete}"
    )
    return 0 if formal_grade_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
