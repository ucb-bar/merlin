"""Verify device decisions and inspect scheduling over a placed program."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("schedule", "Inspect a placed program's schedule and verify device decisions",
             Transport.BROKER, module="merlin.compiler.schedule.cli", actions=(
        Action("schedule_verify", "Parse and verify an authored dense schedule.", ("verify",),
               (Param("schedule", "path", "MLIR schedule from the workspace", positional=True, required=True),)),
        Action("schedule_program", "Derive a schedule for placed MLIR or verify a saved schedule against it.",
               ("program",), (
                   Param("source", "path", "Placed MLIR with outlined dispatches", positional=True, required=True),
                   Param("schedule", "path", "Saved program-schedule.mlir to verify against the source"),
                   Param("out", "out", "Directory for the checked program schedule and record"),
               )),
    )),
)
