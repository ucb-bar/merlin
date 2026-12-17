"""Verify device decisions and inspect scheduling over a placed program."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("schedule", "Inspect a placed program's schedule and verify device decisions",
             Transport.BROKER, module="merlin.compiler.schedule.cli", actions=(
        Action("schedule_verify", "Parse and verify an authored dense schedule.", ("verify",),
               (Param("schedule", "path", "MLIR schedule from the workspace", positional=True, required=True),)),
        Action("schedule_program", "Check a placed program's schedule and optionally inspect a dispatch group.",
               ("program",), (
                   Param("source", "path", "Placed MLIR with outlined dispatches", positional=True, required=True),
                   Param("schedule", "path", "Saved program-schedule.mlir to verify against the source"),
                   Param("group", "list", "Consecutive lexical dispatch indices as decimal strings"),
                   Param("group_ports", "bool", "report checked group inputs, exports and private values"),
                   Param("group_candidates", "bool", "list structurally legal connected groups"),
                   Param("out", "out", "Directory for the checked program schedule and record"),
               )),
    )),
)
