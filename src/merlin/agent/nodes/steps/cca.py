"""Bounded public objective feedback. Never inspect a final-tier measurement."""

import json
import logging
from subprocess import SubprocessError
from time import monotonic

from xdsl.utils.exceptions import ParseError

from merlin.common.digest import canonical_sha256, sha256_file

log = logging.getLogger(__name__)
MAX_REVIEWS = 3
MAX_SECONDS = 45


def _measure(verdict, tier):
    result = verdict.get("measured", {}).get(tier, {})
    if (verdict.get("passed") and result.get("passed") and not result.get("error")
            and result.get("metrics", {}).get("profile_by_program")):
        return result
    return None


def _fingerprint(grade, case):
    # Grading the same binary again changes the output paths. Do not pay again.
    profiles = grade["metrics"]["profile_by_program"]
    selected = profiles.get(case, {}) if case else None
    if isinstance(selected, dict):
        for key in ("executed_command_schedule", "dispatch_commands"):
            proof = selected.get(key)
            if isinstance(proof, dict) and proof.get("elf_sha256"):
                return canonical_sha256({k: proof.get(k) for k in (
                    "elf_sha256", "commands_sha256", "lowering_sha256", "interface_sha256")})
    return canonical_sha256(profiles)


def _schedule_key(grade, case):
    """Suppress relinks. A genuinely new schedule may justify another diagnosis."""
    profile = grade["metrics"]["profile_by_program"].get(case, {})
    if not isinstance(profile, dict):
        return None
    direct = profile.get("dispatch_commands")
    if isinstance(direct, dict) and direct.get("lowering_sha256") and direct.get("interface_sha256"):
        return canonical_sha256([direct["interface_sha256"], direct["lowering_sha256"]])
    executed = profile.get("executed_command_schedule")
    return executed.get("commands_sha256") if isinstance(executed, dict) else None


def _timing(grade, case, record):
    """Use only matched public calls. Failure to establish identity leaves the budget unchanged."""
    from pathlib import Path
    from merlin.tools.cca import feedback

    try:
        metrics = grade["metrics"]
        folder = Path(metrics["profile_by_program"][case]["report"]).parent
        timing = feedback._timing(folder, metrics, {"name": case}, grade["panel_sha256"], record["elf"])
        return {"domain": canonical_sha256([timing["domain"], record["contract"]]),
                "cycles": timing["modeled_cycles"]}
    except (ValueError, TypeError, KeyError, OSError, RuntimeError):
        return None


def _no_checked_gain(record):
    """Stop only after a complete negative result on the selected matrix schedule."""
    probes = record.get("probes")
    return bool(record.get("admission") and record.get("contract", {}).get("operation") == "matmul"
                and probes and all(p.get("status") == "checked" and p.get("effect") == "not_observed"
                                   for p in probes))


def automatic(ctx):
    from merlin.tools.cca import advice, api, phase

    cfg, state = ctx.config, ctx.state
    tier = cfg.objective.tier
    if not any(t.name == tier and t.measure and not t.final for t in cfg.tiers):
        return None
    inputs = cfg.bound("cca")
    admission = "cca-admission" in cfg.experiment.feedback
    seed = _measure((state.seed or {}).get("verdict", {}), tier)
    if not seed:
        return None
    label, grade = "seed", seed
    for r in reversed(state.rounds):
        if not r.pending and r.audit.get("clean") and (recent := _measure(r.verdict, tier)):
            label, grade = f"round {r.index}", recent
            break

    start = monotonic()
    try:
        catalog = inputs["expert_catalog"]
        key = canonical_sha256({"seed": seed, "catalog": sha256_file(catalog), "tier": tier,
                                "admission": admission, "version": advice.SCHEMA})
        root = ctx.run_dir / "broker" / "cca-advice"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{key}.json"
        # Keep the policy of a resumed experiment, including sessions that only limit time and count.
        session = json.loads(path.read_bytes()) if path.exists() else {"reviews": [], "stop_on_no_gain": True}
        reviews = session["reviews"]
        index = getattr(ctx, "index", len(state.rounds))
        if reviews and reviews[-1]["round"] == index:
            return reviews[-1]["text"]
        schedule = _schedule_key(grade, session.get("case"))
        if session.get("stopped"):
            if session["stopped"] != "no_observed_probe_effect" or not schedule or not reviews[-1].get("schedule"):
                return None
        if schedule and any(row.get("schedule") == schedule for row in reviews):
            return None
        remaining = MAX_REVIEWS - sum(max(1, len(row.get("attempts", ()))) for row in reviews)
        spent = sum(row["seconds"] for row in reviews)
        if remaining <= 0 or spent >= MAX_SECONDS:
            return None
        fingerprint = _fingerprint(grade, session.get("case"))
        if any(row["fingerprint"] == fingerprint for row in reviews):
            return None
        attempts = []
        delivery = {"status": "unavailable"}
        try:
            first = "case" not in session
            if first:
                ids = api.expert_ids(catalog)
                if len(ids) != 1:
                    raise ValueError("automatic feedback needs one designated expert")
                session["expert_id"] = ids[0]
                case = advice.focus(seed, inputs["target"], inputs["facts"])
            else:
                case = session["case"]
            # Only the initial selection may advance. Later reviews must compare
            # the same workload. Charge every diagnosis to the original budget.
            profiles = seed["metrics"]["profile_by_program"]
            alternatives = iter(())
            if first and admission and len(profiles) > 1:
                alternatives = advice.review_cases(seed, inputs["target"], inputs["facts"], exclude={case})
            while True:
                fingerprint = _fingerprint(grade, case)
                folder = root / canonical_sha256([key, case, fingerprint])
                attempts.append({"case": case, "status": "unavailable"})
                folder.mkdir(exist_ok=True)
                record = advice.diagnose(grade=grade, case=case, expert_id=session["expert_id"], out=folder,
                                         admission=admission, **inputs)
                attempts[-1] = advice.review_evidence(record, folder)
                if (not _no_checked_gain(record) or len(attempts) >= remaining
                        or spent + monotonic() - start >= MAX_SECONDS):
                    break
                other = next(alternatives, None)
                if other is None:
                    break
                case = other
            text = f"## CCA evidence for {label} on the seed's selected development case\n\n{advice.render(record)}\n"
            if (folder / "phase.json").is_file():
                costs = json.loads((folder / "phase.json").read_bytes())["costs"]
                text += phase.describe(costs) + "\n"
                if reviews and "initial" in session:
                    text += "Issue counts relative to the first review " + json.dumps(
                        phase.difference(session["initial"], costs), sort_keys=True) + "\n"
                session.setdefault("initial", costs)
            schedule = _schedule_key(grade, case)
            measured = _timing(grade, case, record)
            session.pop("stopped", None)
            initial = reviews[0].get("measurement") if reviews else None
            delta = None
            if initial and measured and measured["domain"] == initial["domain"]:
                delta = measured["cycles"] - initial["cycles"]
                text += f"Matched public call changed by {delta:+d} modeled cycles since the first review.\n"
            if delta is not None and delta >= 0:
                session["stopped"] = "no_measured_gain"
                text += ("Automatic reviews have stopped because the revised schedule did not improve "
                         "the matched public call. Interactive CCA remains available.\n")
            elif session.get("stop_on_no_gain") and _no_checked_gain(record):
                session["stopped"] = "no_observed_probe_effect"
                text += ("No checked probe demonstrated its expected effect on this case. "
                         "Automatic reviews have stopped for this schedule. Interactive CCA remains available.\n")
            elif len(attempts) == remaining:
                session["stopped"] = "review_budget"
                text += "Automatic review budget reached. Interactive CCA remains available.\n"
            else:
                text += "Automatic feedback is limited to three diagnoses. Interactive CCA remains available.\n"
            (folder / "brief.md").write_text(text)
            session["case"] = case
            delivery = {"status": "delivered", "schedule": schedule, "measurement": measured, **attempts[-1]}
        except (OSError, SubprocessError, ParseError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
            log.warning("CCA feedback unavailable on %s (%s)", label, exc)
            text = f"## CCA evidence for {label}\n\nNo verified compiler comparison was available for this grade.\n"
        reviews.append(dict(round=index, fingerprint=fingerprint, text=text, seconds=monotonic() - start,
                            attempts=attempts, **delivery))
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(session, indent=2))
        pending.replace(path)
        return text
    except (OSError, SubprocessError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
        log.warning("CCA feedback unavailable on %s (%s)", label, exc)
        return None


def qualified_feedback(config):
    """Select the automatic default only for a checked, public, retained dense or convolution grade."""
    experiment = config.experiment
    if ("cca" in experiment.drop or (experiment.level != 3 and "cca" not in experiment.add)
            or experiment.feedback_level == "verdict"):
        return ()
    inputs = config.bound("cca")
    if set(inputs) != {"facts", "target", "expert_catalog"}:
        return ()
    for tier in config.tiers:
        if tier.name != config.objective.tier or not tier.measure or tier.final or tier.advisory:
            continue
        args = tier.argv
        pairs = set(zip(args, args[1:]))
        matrix = ("--kind", "dense") in pairs and "--verify-command-schedule" in args
        window = {("--kind", "performance"), ("--family", "convolution"),
                  ("--require-dispatch", "direct_convolution")} <= pairs
        if (matrix or window) and {"grade-panel", "--keep-artifacts"} <= set(args):
            try:
                experts = json.loads(inputs["expert_catalog"].read_bytes())["experts"]
            except (KeyError, ValueError, OSError, TypeError):
                return ()
            if isinstance(experts, dict) and len(experts) == 1:
                return ("cca-brief", "cca-admission") if "transformations" in experiment.add else ("cca-brief",)
    return ()
