"""model2MLIR capture bundles: admit, inspect and prepare them (``merlin frontend``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

BUNDLE = Param("bundle", "path", "model2MLIR capture bundle", required=True, positional=True)

TOOLS = (
    ToolSpec(
        name="frontend",
        summary="Inspect a model2MLIR capture bundle and write each program's prepared MLIR.",
        transport=Transport.BROKER,
        module="merlin.compiler.frontend.cli",
        actions=(
            Action(
                "frontend_inspect",
                "Write the received, validated and prepared artifacts of a bundle with a REPORT.md.",
                ("inspect",),
                (
                    BUNDLE,
                    Param("out", "out", "output directory"),
                    Param("no_snapshots", "bool", "omit the received and prepared MLIR copies"),
                ),
            ),
            Action(
                "frontend_prepare",
                "Write each program's prepared MLIR.",
                ("prepare",),
                (BUNDLE, Param("out", "out", "output directory", required=True)),
            ),
        ),
    ),
)
