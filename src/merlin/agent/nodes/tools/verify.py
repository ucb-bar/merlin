"""Independent numerical checks of prepared programs against their captured reference (``merlin verify``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec(
        name="verify",
        summary="Check a bundle's prepared programs numerically against the captured reference.",
        transport=Transport.BROKER,
        module="merlin.compiler.frontend.verify_command",
        actions=(
            Action(
                "verify_bundle",
                "Run the independent numerical checks on a model2MLIR bundle.",
                (),
                (
                    Param("bundle", "path", "model2MLIR capture bundle", required=True, positional=True),
                    Param("min_cosine", "float", "minimum cosine similarity (default 0.9999)"),
                    Param("max_rel_l2", "float", "maximum relative L2 error (default 1e-3)"),
                    Param("json", "out", "write the full report here"),
                ),
            ),
        ),
    ),
)
