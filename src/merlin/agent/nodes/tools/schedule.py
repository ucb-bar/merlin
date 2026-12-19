"""Verify device decisions and inspect scheduling over a placed program."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("schedule", "Inspect a placed program's schedule and verify device decisions",
             Transport.BROKER, module="merlin.compiler.schedule.cli", actions=(
        Action("schedule_verify", "Check syntax and operation constraints of a dense schedule proposal.", ("verify",),
               (Param("schedule", "path", "MLIR schedule from the workspace", positional=True, required=True),)),
        Action("schedule_commands", "Check declared storage and event dependencies in SCF command IR.", ("commands",),
               (Param("source", "path", "SCF command IR from the workspace", positional=True, required=True),
                Param("effects", "bool", "show verified lexical event edges and storage ranges"))),
        Action("schedule_program", "Check a placed program's schedule and optionally inspect a dispatch group.",
               ("program",), (
                   Param("source", "path", "Placed MLIR with outlined dispatches", positional=True, required=True),
                   Param("schedule", "path", "Saved program-schedule.mlir to verify against the source"),
                   Param("group", "list", "Consecutive lexical dispatch indices as decimal strings"),
                   Param("group_ports", "bool", "report checked group inputs, exports and private values"),
                   Param("group_candidates", "bool", "list structurally legal connected groups"),
                   Param("out", "out", "Directory for the checked program schedule and record"),
               )),
        Action("schedule_rolling", "Recheck an emitted rolling window against its input and physical proof.",
               ("rolling",), (
                   Param("source", "path", "Original placed MLIR", positional=True, required=True),
                   Param("schedule", "path", "Emitted rolling-window MLIR", positional=True, required=True),
                   Param("compile_record", "path", "Compile receipt belonging to both artifacts", required=True),
                   Param("dispatch", "int", "Lexical dispatch index"),
               )),
    )),
)
