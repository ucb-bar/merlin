"""Inspect the shared transformations available to a compiler author."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("transformations", "Inspect selectable library passes and target schedule families",
             Transport.BROKER, module="merlin.library", actions=(
                 Action("transformations_list",
                        "List shared passes, options, implementation digests and design schedule family eligibility.",
                        ("transforms",),
                        (Param("spec", "path", "Design description directory", required=True, positional=True),
                         Param("strategies", "str", "Also list reviewed entry points for this family"))),
             )),
)
