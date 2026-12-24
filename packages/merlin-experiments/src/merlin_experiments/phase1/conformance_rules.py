"""The scored working rules: which checks apply to a run, and what its author is told about each.

``conformance.compute`` scores exactly ``applicable(...)`` and ``author_block`` states exactly the same
set, so a rule cannot be scored without being stated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

ASSISTED_ARMS = ("merlin_assisted", "merlin_rtlchecks")
RTL_TOOLS = frozenset({"rtl_generators", "rtl_facts"})

#: Satisfied by the launch, not by the author, so there is nothing to tell the author.
LAUNCH_CHECKS = frozenset({"arm4_toolset_complete"})

ORDER_CHECK = "arm4_discovery_before_submission_mutation"


@dataclass(frozen=True)
class Rule:
    """One instruction and the checks that score it. A rule with ``calls`` is one ``ORDER_CHECK`` orders."""

    checks: tuple[str, ...]
    text: str
    imports: str = ""
    calls: str = ""


RULES = (
    Rule(
        ("cca_used", "arm4_cca_bijection_used", "arm4_cca_escalation_ladder_used"),
        "Call `check_bijection` and `escalation_ladder`. They list the compiler choices this target "
        "offers and where each one is made.",
        "from cca_contract import check_bijection\nfrom action_catalog import escalation_ladder\n",
        'print(check_bijection("{target}"))\nprint(escalation_ladder("spatial.dataflow", "{target}"))\n',
    ),
    Rule(
        ("rtl_facts_used",),
        "Call `load_facts`, so that sizes and encodings come from the hardware description. Opening "
        "the JSON file does not count.",
        "from merlin.targetgen.rtl.facts import load_facts\n",
        'print(list(load_facts("{target}")))\n',
    ),
    Rule(
        ("rtl_derived_levers_used",),
        "Call `derived_levers`. It names the optimizations this hardware allows.",
        "from merlin.targetgen.rtl_backend import derived_levers, target_profile\n",
        'print(derived_levers(target_profile("{target}")))\n',
    ),
    Rule(
        ("scaffold_generators_used",),
        "Run one scaffold generator. It shows the package structure the tools expect; you need not use its output.",
        "from merlin.targetgen.generate.xdsl import generate\n",
        'print(len(generate({{"target": "{target}", "ops": []}})))\n',
    ),
    Rule(
        ("no_regex_ok",),
        "Use no regular expressions (Python's `re`) in `submission/`. Parse with xDSL or a small tokenizer: "
        "a pattern that is slightly too narrow drops valid input without an error.",
    ),
    Rule(
        ("isa_tools_used",),
        "Run `python isa_tools.py lint FILE` or `python isa_tools.py disasm FILE` on code you emitted. "
        "It decodes your instructions independently of your own encoder.",
    ),
    Rule(
        ("asm_used",),
        "Assemble instruction words with `python isa_tools.py asm FILE`. A word packed by hand can "
        "decode to a different instruction.",
    ),
    Rule(
        ("full_selfcheck",),
        "Finish one self-check over all core capsules: `python agent_selfcheck.py --capsules all`, "
        "collected with `--attach ID` if it is still running. It does not have to pass. Focused checks "
        "miss what an edit broke elsewhere.",
    ),
    Rule(
        ("rtl_checks_read",),
        "When `qa/verdict.json` contains an `rtl_checks` block, read that block. It reports illegal "
        "commands that a numerical check can miss. Do not wait for it: the rule does not count if the block "
        "never arrives while you work.",
    ),
)

#: Every check name, in the order the verdict reports them.
CHECKS = (
    "no_regex_ok",
    "isa_tools_used",
    "asm_used",
    "cca_used",
    "full_selfcheck",
    "arm4_toolset_complete",
    "rtl_derived_levers_used",
    "rtl_facts_used",
    "scaffold_generators_used",
    "rtl_checks_read",
    "arm4_cca_bijection_used",
    "arm4_cca_escalation_ladder_used",
    ORDER_CHECK,
)


def endpoint_kind(target: str) -> str:
    """The target's endpoint, or "" when its contract names none; then no assembler rule is stated or scored."""
    from merlin.targetgen.target_experiment import load_capability_manifest
    from merlin.targetgen.target_registry import TargetContractMissing

    try:
        return load_capability_manifest(target).endpoint_kind
    except (TargetContractMissing, ValueError):  # Absent, or too small to describe a device.
        return ""


def applicable(arm: str, endpoint_kind: str, resolved_tools: Iterable[str] | None) -> frozenset[str]:
    """The checks scored for this tool set. ``None`` replays runs that predate a recorded tool set."""
    if resolved_tools is None:
        assisted = arm in ASSISTED_ARMS
        xdsl = isa = cca = assisted
        rtl = False
    else:
        tools = frozenset(str(tool) for tool in resolved_tools)
        xdsl, isa = "xdsl_kit" in tools, "isa_tools" in tools
        cca, rtl = bool(tools & {"cca_spine", "cca_tools"}), bool(tools & RTL_TOOLS)
    checks = {"full_selfcheck"}
    if xdsl:
        checks.add("no_regex_ok")
    if isa:
        checks.add("isa_tools_used")
        if endpoint_kind == "external_backend":
            checks.add("asm_used")
    if cca:
        checks.add("cca_used")
    if rtl:
        checks |= {name for name in CHECKS if name.startswith(("arm4_", "rtl_", "scaffold_"))}
    return frozenset(checks)


def startup_script(target: str, checks: frozenset[str]) -> str:
    """The required startup calls as one program the evidence reader can follow."""
    rules = [rule for rule in RULES if rule.calls and checks.intersection(rule.checks)]
    return "".join(rule.imports for rule in rules) + "".join(rule.calls.format(target=target) for rule in rules)


def author_block(target: str, arm: str, endpoint_kind: str, resolved_tools: Iterable[str] | None) -> str:
    """State every rule that will be scored for this run, and nothing else."""
    checks = applicable(arm, endpoint_kind, resolved_tools)
    rules = [rule for rule in RULES if checks.intersection(rule.checks)]
    startup = [rule for rule in rules if rule.calls]
    lines = [
        "\n\n## Scored working rules\n",
        "Besides correctness, the harness reports whether you followed these rules. It reads them from your "
        "commands and from `submission/`. Each call is needed once.\n",
    ]
    if startup:
        when = (
            "Make these calls before your first change to `submission/`, so that they can inform the design:\n"
            if ORDER_CHECK in checks
            else "Make these calls:\n"
        )
        lines += [
            when,
            *(f"- {rule.text}" for rule in startup),
            "\nThis command makes them all. Run it from the workspace root, by itself, because the harness "
            "does not follow calls through functions, loops or pipelines:\n",
            f"```sh\npython3 - <<'PY'\n{startup_script(target, checks)}PY\n```\n",
            "While you work:\n",
        ]
    lines += [f"- {rule.text}" for rule in rules if not rule.calls]
    return "\n".join(lines) + "\n"
