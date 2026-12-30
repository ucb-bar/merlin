"""Measure substitutions in the complete program, then validate their composition against baseline."""

from __future__ import annotations

import json
import statistics
import subprocess
import tempfile
from pathlib import Path

from merlin.common.digest import canonical_sha256, is_sha256, sha256_file, sha256_text
from .policy import FEATURES


def _trial_queue(representatives, groups, alternatives, priority):
    if priority == "device_first" and alternatives is None:
        raise ValueError("device_first priority needs the legal dispatch alternatives")

    def device_work(ids):
        rows = [alternatives[id_] for id_ in ids if alternatives[id_]["unit"] != "host"]
        return len({op for row in rows for op in row["ops"]}), len(rows)

    queue = []
    for rep in representatives:
        key = rep["class"], rep["baseline"]
        options = groups[key][0]["options"]
        if alternatives is not None:
            incumbent_ops, incumbent_dispatches = device_work(options[key[1]])
        for rank, option in enumerate(rep["alternatives"]):
            row = {"class": key[0], "baseline": key[1], "option": option, "rank_in_component": rank}
            if alternatives is not None:
                ops, dispatches = device_work(options[option])
                modes = {
                    mode for key_id in options[option] for mode in FEATURES
                    if mode in alternatives[key_id].get("signature", {}).get("parameters", {})
                }
                # Compare complete policies before cheaper partial substitutions.
                whole_policy = any(all(
                    mode in alternatives[i].get("signature", {}).get("parameters", {}) for i in options[option]
                ) for mode in modes)
                row.update(
                    partial_fusion=bool(modes) and not whole_policy,
                    device_op_delta=ops - incumbent_ops,
                    device_dispatch_delta=dispatches - incumbent_dispatches,
                    fusion_modes=sorted(modes),
                    concat_bytes=sum(
                        sum(alternatives[i].get("signature", {}).get("concat_bytes", {}).values())
                        for i in options[option]
                    ),
                )
            queue.append(row)
    if priority == "device_first":
        queue.sort(key=lambda row: (
            -row["device_op_delta"], row["partial_fusion"], row["concat_bytes"],
            row["device_dispatch_delta"], row["rank_in_component"],
        ))
        # A large batch can have hundreds of near-identical subranges. Sample
        # each strategy before spending the budget on another such subrange.
        seen = set()
        for row in queue:
            key = (row["class"], row["baseline"], row["device_op_delta"], tuple(row["fusion_modes"]))
            row["repeated_fusion"] = bool(row["fusion_modes"]) and key in seen
            seen.add(key)
        queue.sort(key=lambda row: (-row["device_op_delta"], row["repeated_fusion"]))
    else:
        queue.sort(key=lambda row: row["rank_in_component"])
    return queue


def compare_choices(components, baseline, measure, budget, repeats, *, model_proposal=None,
                    alternatives=None, priority="round_robin"):
    """measure(ids) times one whole forward. Alternate order and use fresh runs for final acceptance."""
    if type(budget) is not int or budget < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("dispatch comparison budget must be nonnegative and repeats positive")
    groups = {}
    for component in components:
        key = component["class"], component["baseline"]
        groups.setdefault(key, []).append(component)
    representatives = []
    for group in groups.values():
        first = group[0]
        representatives.append(
            {
                "class": first["class"],
                "sites": first["sites"],
                "occurrences": len(group),
                "baseline": first["baseline"],
                "alternatives": [key for key in first["options"] if key != first["baseline"]],
            }
        )
    queue = _trial_queue(representatives, groups, alternatives, priority)
    report = {
        "representatives": representatives,
        "priority": priority,
        "trial_queue": queue,
        "comparisons": [],
        "comparison_count": len(queue),
        "status": "awaiting_measurements",
        "repeats": repeats,
        "budget": budget,
        "confirmation": None,
    }
    if not report["comparison_count"] and all(c["complete_for_candidates"] for c in components):
        report["status"] = "only_legal_cover"
    if measure is None:
        return list(baseline), report

    def compare(candidate, *, incumbent=baseline):
        samples = {"baseline": [], "candidate": []}
        for repeat in range(repeats):
            order = ("candidate", "baseline") if repeat % 2 else ("baseline", "candidate")
            for arm in order:
                try:
                    receipt = measure(incumbent if arm == "baseline" else candidate)
                except (TrialUnavailable, subprocess.TimeoutExpired) as exc:
                    return {"samples": samples, "refusal": str(exc)}
                samples[arm].append(receipt)
        ratios = [
            c["cycles"] / b["cycles"] for b, c in zip(samples["baseline"], samples["candidate"], strict=True)
        ]
        return {"samples": samples, "median_ratio": statistics.median(ratios)}

    def substitute(changes):
        removed = {rid for component, _ in changes for rid in component["options"][component["baseline"]]}
        return [rid for rid in baseline if rid not in removed] + [
            rid for component, option in changes for rid in component["options"][option]
        ]

    winners = {}
    for row in queue[:budget]:
        key = row["class"], row["baseline"]
        option = row["option"]
        first = groups[key][0]
        trial = compare(substitute([(first, option)]))
        report["comparisons"].append({"class": key[0], "baseline": key[1], "option": option, **trial})
        if trial.get("median_ratio", 1) < winners.get(key, (1, None))[0]:
            winners[key] = trial["median_ratio"], option
    changed = [
        (component, option)
        for key, (_, option) in winners.items()
        for component in groups[key]
        if option in component["options"]
    ]
    if report["comparison_count"]:
        report["status"] = ("baseline_retained" if any("median_ratio" in trial for trial in report["comparisons"])
                            else "no_comparable_measurement")
    selected = list(baseline)
    proposals = [substitute(changed)] if changed else []
    if model_proposal is not None and all(set(model_proposal) != set(p) for p in [baseline, *proposals]):
        proposals.append(model_proposal)
    report["confirmations"] = []
    for proposed in proposals:
        result = compare(proposed, incumbent=selected)
        confirmation = {"proposed": proposed, "incumbent": selected, **result}
        report["confirmations"].append(confirmation)
        report["confirmation"] = confirmation
        if result.get("median_ratio", 1) < 1:
            report["status"] = "confirmed_on_runner"
            selected = proposed
    return selected, report


class TrialUnavailable(ValueError):
    """The backend could not execute this candidate exactly within the measurement protocol."""


def compare_residency(options, measure, budget, repeats):
    """Compare each legal retention edge, then confirm the combined requests."""
    baseline = [f"separate:{row['id']}" for row in options]
    components = [
        {"class": row["id"], "baseline": old, "sites": [row["producer"], row["consumer"]],
         "options": {old: [old], row["id"]: [row["id"]]}, "complete_for_candidates": True}
        for row, old in zip(options, baseline, strict=True)
    ]
    ids = {row["id"] for row in options}

    def selected(choices):
        return [key for key in choices if key in ids]

    def run(choices):
        return measure(selected(choices))

    choices, report = compare_choices(components, baseline, run if measure is not None else None,
                                      budget, repeats)
    return selected(choices), report


class DispatchRunner:
    """Adapter protocol: executable REQUEST.json -> one JSON measurement on stdout."""

    def __init__(self, executable, *, budget=16, repeats=3, timeout=300, environment=None):
        self.path = Path(executable).resolve(strict=True)
        self.command = [str(self.path)]
        self.identity = sha256_file(self.path)
        self.budget, self.repeats, self.timeout = budget, repeats, timeout
        self.context = None
        self.invocation = None
        self.environment = environment

    @classmethod
    def rv64(cls, *, repository=None, engine=None, invocation=None, **options):
        """Run the built-in OOT RV64 harness through the adapter protocol."""
        import os
        import sys

        from merlin.oot.grading import dispatch_measurement

        if invocation not in (None, "first", "warm"):
            raise ValueError("expected first or warm invocation")
        environment = os.environ.copy()
        if repository is not None:
            environment["MERLIN_DISPATCH_OOT"] = str(Path(repository).resolve(strict=True))
        if engine is not None:
            environment["MERLIN_DISPATCH_ENGINE"] = engine
        runner = cls(dispatch_measurement.__file__, environment=environment, **options)
        runner.command = [sys.executable, "-m", dispatch_measurement.__name__]
        runner.invocation = invocation
        return runner

    def measure(self, bundle, program, units, text, normalized, prepared_text, regions, *, tile_reuse=None,
                trace_weights=False):
        with tempfile.TemporaryDirectory(prefix="merlin-dispatch-") as temp:
            directory = Path(temp)
            interface = directory / "interface.mlir"
            interface.write_text(text)
            prepared = directory / "prepared.mlir"
            prepared.write_text(prepared_text)
            selected = [{"unit": unit, "sites": sites, "region": region} for unit, region, sites in regions]
            pin = sha256_text(text)
            request = {
                "schema": "merlin.dispatch_trial.v1",
                "scope": "whole_program",
                "designs": units,
                "normalized": normalized,
                "bundle": str(bundle.resolve()),
                "bundle_sha256": sha256_file(bundle / "bundle.json"),
                "program": program,
                "interface": str(interface),
                "interface_sha256": pin,
                "prepared": str(prepared),
                "prepared_sha256": sha256_text(prepared_text),
                "regions": selected,
            }
            if self.invocation is not None:
                request["invocation"] = self.invocation
            if tile_reuse is not None:
                request["tile_reuse"] = tile_reuse
            if trace_weights:
                request["trace_weights"] = True
            request["trial_sha256"] = canonical_sha256(
                {k: v for k, v in request.items() if k not in ("bundle", "interface", "prepared")}
            )
            path = directory / "request.json"
            path.write_text(json.dumps(request))
            process = subprocess.run(
                [*self.command, str(path)], capture_output=True, text=True, timeout=self.timeout,
                check=False, env=self.environment,
            )
            if process.returncode:
                raise TrialUnavailable(
                    f"dispatch runner exited {process.returncode}: {process.stderr[-1000:]}"
                )
            receipt = json.loads(process.stdout)
        if (
            isinstance(receipt, dict)
            and receipt.get("exact") is False
            and receipt.get("trial_sha256") == request["trial_sha256"]
        ):
            raise TrialUnavailable("backend output disagreed with the reference")
        if (
            not isinstance(receipt, dict)
            or receipt.get("schema") != "merlin.dispatch_measurement.v1"
            or receipt.get("trial_sha256") != request["trial_sha256"]
            or receipt.get("exact") is not True
            or type(receipt.get("cycles")) is not int
            or receipt["cycles"] <= 0
            or not is_sha256(receipt.get("context_sha256"))
        ):
            raise ValueError("dispatch runner returned a mismatched or invalid whole-program measurement")
        if self.invocation is not None:
            from merlin.oot.grading.measurement import invocation_protocol

            expected = invocation_protocol(self.invocation, default_warm=False)
            if receipt.get("protocol") != expected:
                raise ValueError("dispatch benchmark used a different invocation protocol")
        context = (receipt["context_sha256"], receipt.get("protocol"))
        if self.context is not None and self.context != context:
            raise ValueError("dispatch benchmark execution context changed between measurements")
        self.context = context
        return {**receipt, "interface_sha256": pin, "runner_sha256": self.identity}
