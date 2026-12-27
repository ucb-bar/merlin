"""Public design descriptions: validate them and generate bounded-exact matrix tests (``merlin design``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

SPEC = Param("spec", "path", "design spec directory containing isa.py, nums.py, sw.py and app.py", required=True, positional=True)

TOOLS = (
    ToolSpec(
        name="design",
        summary="Validate a public design description and generate exact integer matrix tests from it.",
        transport=Transport.BROKER,
        module="merlin.contracts.cli",
        actions=(
            Action("design_inspect", "Validate and summarize the selected design.", ("inspect",), (SPEC,)),
            Action(
                "design_generate",
                "Construct one bounded-exact integer matrix test for a named case.",
                ("generate",),
                (
                    SPEC,
                    Param("case", "str", "case name from the design's test requirements", required=True),
                    Param("out", "out", "directory to write the test into", required=True),
                ),
            ),
        ),
    ),
)
