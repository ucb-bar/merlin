"""Lower a bundle under a plan the agent writes (``merlin lower``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec(
        name="lower",
        summary="Lower a model2MLIR bundle to placed MLIR for a design, steered by a merlin.plan plan.",
        transport=Transport.BROKER,
        module="merlin.compiler.pipeline.cli",
        actions=(
            Action(
                "lower_bundle",
                "Run Merlin's fixed phases with the plan's transforms and placement choices; writes interface.mlir, "
                "placement.json and lowering.json per program, checked bit for bit against the prepared program.",
                (),
                (
                    Param("bundle", "path", "model2MLIR capture bundle", required=True, positional=True),
                    Param("design", "path", "the unit's design description directory", required=True),
                    Param("plan", "path", "merlin.plan JSON (default: no transforms, default placement)"),
                    Param("out", "out", "output directory", required=True),
                    Param("check", "str", "final (default), each (also after every transform) or none"),
                    Param("stages", "bool", "also write normalized.mlir and transformed.mlir"),
                    Param("outlined_dispatches", "bool", "use standard placed functions and calls"),
                ),
            ),
        ),
    ),
)
