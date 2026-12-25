"""Extract public-safe abstraction-use witnesses from completed author commands.

These are witnesses, not dynamic API invocation counts. A brokered tool is seen by
its answer in the output, a library call by the Python text that ran; both use the
Phase 1 conformance scanner. An ISA debug run has no key of its own, so it is not split out.

Categories overlap. A call in the text need not have executed, and a successful
outer shell does not prove that every composed subcommand succeeded. Missing
witnesses do not prove non-use. A use/progress timeline is observational evidence,
not a causal ablation. No raw command, output or source-file path is exported;
``agent_path`` must be the caller's public actor identity, not a filesystem path.
"""

from __future__ import annotations

import shlex
from dataclasses import replace
from typing import Any

from merlin_experiments.phase1 import conformance, conformance_sources

#: The keys that only the answer of each ISA tool action has.
_ISA_ANSWERS = {"asm": "mlir", "disasm": "instructions", "lint": "class_histogram"}


def _direct_facts_read(call: conformance.ToolCall) -> bool:
    """Keep direct frozen-facts inspection separate from the load_facts API."""
    return call.succeeded and "rtl_facts/" in call.input["command"] and "facts.json" in call.input["command"]


def abstraction_markers(metrics: dict[str, Any], agent_path: str) -> list[dict[str, Any]]:
    """Return category/start/end/outer-success/actor for retained completed commands.

    ``metrics`` is a per-thread metrics record from ``author_agents.threads``;
    the caller must exclude inherited parent history before passing it here.
    Failed outer commands remain visible and can be filtered by the consumer.
    Times are retained Unix wall seconds, not CPU time or provider thinking time.
    """
    markers = []
    for command in metrics.get("commands", []):
        item = command["item"]
        raw = item.get("command")
        text = shlex.join(raw) if isinstance(raw, list) else str(raw or "")
        succeeded = item.get("exit_code") == 0 and item.get("status") != "failed"
        call = conformance.ToolCall(
            "Bash",
            {"command": text},
            str(item.get("id") or ""),
            True,
            succeeded,
            str(item.get("aggregated_output") or ""),
        )
        call = replace(call, python=conformance_sources.python_text([call])[0])
        evidence = {
            "cca_bijection": conformance.used(call, "bijection"),
            "cca_escalation_ladder": conformance.used(call, "ladder"),
            "derived_levers": conformance.used(call, "levers"),
            "rtl_facts": conformance.used(call, "facts"),
            "scaffold": conformance.used(call, "scaffold"),
            "direct_facts_file_inspection": _direct_facts_read(call),
        }
        if conformance.used(call, "isa"):
            evidence.update({f"isa_{kind}": f'"{key}"' in call.result_text for kind, key in _ISA_ANSWERS.items()})
        markers.extend(
            {
                "category": category,
                "start": command["start"],
                "end": command["end"],
                "outer_command_succeeded": succeeded,
                "agent_path": agent_path,
            }
            for category, present in evidence.items()
            if present
        )
    return markers
