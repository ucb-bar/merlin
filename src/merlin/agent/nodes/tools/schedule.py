"""Verify device decisions and inspect scheduling over a placed program."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec("schedule", "Inspect a placed program's schedule and verify device decisions",
             Transport.BROKER, module="merlin.compiler.schedule.cli", actions=(
        Action("schedule_verify", "Check an executable proposal and optionally its placed dispatch binding.", ("verify",),
               (Param("schedule", "path", "MLIR schedule from the workspace", positional=True, required=True),
                Param("source", "path", "original placed MLIR"),
                Param("dispatch", "int", "lexical dispatch index in the placed program"))),
        Action("schedule_applied", "Recheck a proposal against a workspace compiler's static SCF and artifact receipt.",
               ("applied",), (
                   Param("schedule", "path", "authored MLIR decision", positional=True, required=True),
                   Param("receipt", "path", "command-scf-lowering.json from the workspace compiler", required=True),
                   Param("dispatch", "int", "lexical dispatch index for a multi-dispatch receipt"),
               ), records_evidence=True),
        Action("schedule_commands", "Check declared storage and event dependencies in SCF command IR.", ("commands",),
               (Param("source", "path", "Standalone SCF program or OOT commands MLIR from the workspace", positional=True, required=True),
                Param("effects", "bool", "show verified lexical event edges and storage ranges"),
                Param("receipt", "bool", "source is command-scf-lowering.json from OOT compilation"),
                Param("dispatch", "int", "zero-based routine index for multi-routine MLIR or receipts"),
                Param("stream_out", "out", "write the bounded command operand stream with buffer-relative offsets"))),
        Action("schedule_products", "Verify products and compare per-tensor payload bytes and transfer counts in command replay.",
               ("products",), (
                   Param("source", "path", "Commands MLIR produced by the workspace compiler",
                         positional=True, required=True),
                   Param("design", "path", "Evaluator-bound design", required=True),
                   Param("before", "path", "Original commands MLIR before the pass under test"),
               ), requires_bound=("design",), records_evidence=True),
        Action("schedule_completion", "Check command events against evaluator-bound ISA and RTL completion scopes.",
               ("commands",), (
                   Param("source", "path", "Standalone SCF program or OOT commands MLIR from the workspace", positional=True, required=True),
                   Param("receipt", "bool", "source is command-scf-lowering.json from OOT compilation"),
                   Param("dispatch", "int", "zero-based routine index for multi-routine MLIR or receipts"),
                   Param("design", "path", "evaluator-bound design spec", required=True),
                   Param("facts", "path", "evaluator-bound CIRCT facts", required=True),
                   Param("commands", "path", "evaluator-bound command contract", required=True),
                   Param("physical_storage", "bool", "check exact local row effects of constant SSA operands"),
               ), requires_bound=("design", "facts", "commands")),
        Action("schedule_dma", "Verify contiguous tagged transfers lowered by upstream Affine into SCF and MemRef.",
               ("dma",), (
                   Param("source", "path", "Affine or SCF/MemRef DMA input", positional=True, required=True),
                   Param("out", "out", "Directory for verified DMA IR and ownership receipt", required=True),
                   Param("pipeline", "bool", "first apply upstream affine-pipeline-data-transfer"),
                   Param("overlap", "bool", "try overlapping reads while preserving checked DMA and scalar memory effects"),
                   Param("external_buffers_disjoint", "bool", "caller provides pairwise disjoint argument buffers"),
                   Param("max_operations", "int", "limit bounded compile-time ownership checks"),
                   Param("host", "bool", "also emit the checked eager host fallback"),
               )),
        Action("schedule_transform", "Apply a named upstream MLIR Transform sequence to a workspace payload.",
               ("transform",), (
                   Param("source", "path", "MLIR payload", positional=True, required=True),
                   Param("sequence", "path", "MLIR file defining @__transform_main", required=True),
                   Param("out", "out", "Directory for the rewritten payload and receipt", required=True),
               )),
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
