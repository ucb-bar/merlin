"""The out-of-tree repository format: check the layout and probe the compiler (``merlin oot``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec(
        name="oot",
        summary="Check the merlin.oot.v1 layout of the compiler repository and compile unseen programs through it.",
        transport=Transport.BROKER,
        module="merlin.oot.cli",
        actions=(
            Action(
                "oot_check",
                "Check the repository layout, the dialect-level chain and the compiler-not-library rules.",
                ("check",),
                (Param("repo", "path", "repository root (default: the workspace)", positional=True),),
            ),
            Action(
                "oot_probe",
                "Compile freshly drawn programs through every dialect level and report what failed.",
                ("probe",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("count", "int", "number of programs (default 6)"),
                    Param("seed", "int", "fix the random programs, to reproduce a failure"),
                ),
            ),
        ),
    ),
)
