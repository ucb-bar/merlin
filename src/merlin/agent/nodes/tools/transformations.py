"""Inspect the shared transformations available to a compiler author."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("transformations", "Inspect selectable library passes and target schedule families",
             Transport.BROKER, module="merlin.library", actions=(
                 Action("transformations_list",
                        "List shared passes, family eligibility and the library catalog: applicable entries and why the rest are refused.",
                        ("transforms",),
                        (Param("spec", "path", "Design directory or its spec/ subdirectory", required=True, positional=True),
                         Param("strategies", "str", "Narrow to a family, subpackage, module or entry and list its entry points"))),
             )),
)
