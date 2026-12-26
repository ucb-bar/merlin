"""Kernel analysis: lift accelerator commands from machine code and compare implementations (``merlin cca``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

LIFTED = Param("out", "path", "directory written by cca_lift", required=True, positional=True)

TOOLS = (
    ToolSpec(
        name="cca",
        summary="Recover the accelerator commands a program issues, with operands and provenance; diff two programs.",
        transport=Transport.BROKER,
        module="merlin.tools.cca.cli",
        actions=(
            Action(
                "cca_lift",
                "Recover accelerator commands and their operands from a program (give elf, words or image).",
                ("lift",),
                (
                    Param("elf", "path", "linked RISC-V executable, or relocatable object such as forward.o"),
                    Param("words", "path", "one hexadecimal instruction word per line"),
                    Param("image", "path", "raw little-endian native program image"),
                    Param("source", "path", "assembly the words were assembled from"),
                    Param("target", "path", "spec directory or command binding", required=True),
                    Param("facts", "path", "directory written by circt_extract", required=True),
                    Param("entry", "str", "entry symbol (default main; an object's function, e.g. forward)"),
                    Param("set", "list", "initial register values as REG=VALUE"),
                    Param("buffer", "list", "argument registers pointing at buffers, as REG=NAME:BYTES[@ADDRESS]"),
                    Param("place", "list", "an object's section addresses, as SECTION=ADDRESS"),
                    Param("compile_dir", "path", "checked OOT compile directory for this device symbol"),
                    Param("compile_input", "path", "original placed MLIR if stored outside the compile directory"),
                    Param("max_events", "int", "command retention budget for long device routines"),
                    Param("out", "out", "directory to write the lifted program into", required=True),
                ),
            ),
            Action(
                "cca_explore",
                "Explore bounded hypothetical branch paths and record the assumptions of each lift.",
                ("explore",),
                (
                    Param("elf", "path", "linked RISC-V executable or relocatable object"),
                    Param("words", "path", "one hexadecimal instruction word per line"),
                    Param("target", "path", "spec directory or command binding", required=True),
                    Param("facts", "path", "directory written by circt_extract", required=True),
                    Param("entry", "str", "entry symbol"),
                    Param("set", "list", "initial register values as REG=VALUE"),
                    Param("buffer", "list", "argument registers as REG=NAME:BYTES[@ADDRESS]"),
                    Param("out", "out", "directory for exploration.json and the individual lifts", required=True),
                ),
            ),
            Action(
                "cca_show",
                "Print a lifted program, or one command with its provenance.",
                ("show",),
                (LIFTED, Param("event", "int", "command index to show in detail")),
            ),
            Action(
                "cca_compare",
                "List the differences between two lifted implementations.",
                ("compare",),
                (
                    Param("a", "path", "first lifted directory", required=True, positional=True),
                    Param("b", "path", "second lifted directory", required=True, positional=True),
                    Param("out", "out", "write the comparison as JSON here"),
                ),
            ),
            Action(
                "cca_graph",
                "Verify placed mixed dispatches, lexical value lifetimes and coverage gaps.",
                ("graph",),
                (
                    Param("source", "path", "placed source MLIR", required=True),
                    Param("compile_dir", "path", "optional mixed compiler artifacts"),
                    Param("replay", "path", "optional mixed invocation lift with execution evidence"),
                    Param("out", "out", "directory for graph.json", required=True),
                ),
            ),
            Action(
                "cca_schedule",
                "Check a counted product's dependencies and compare logical traffic before code generation.",
                ("schedule",),
                (
                    Param("commands", "path", "counted command MLIR", required=True),
                    Param("emitted", "path", "optional lift to audit order, dependencies and placement"),
                    Param("target", "path", "spec directory or command binding", required=True),
                    Param("facts", "path", "directory written by circt_extract", required=True),
                    Param("entry", "str", "scheduled device symbol", required=True),
                    Param("max_events", "int", "maximum counted commands"),
                    Param("expert_catalog", "path", "operator-prepared expert catalog"),
                    Param("expert_id", "str", "optional exact-workload expert ID, omit for a candidate-only check"),
                    Param("out", "out", "directory for schedule.json, cca.mlir and opportunities.json", required=True),
                ),
            ),
            Action(
                "cca_query",
                "Inspect a bounded page of one pinned expert's schedule evidence.",
                ("query",),
                (
                    Param("expert_catalog", "path", "operator-prepared expert catalog", required=True),
                    Param("expert_id", "str", "expert ID from the catalog", required=True),
                    Param("facet", "str", "schedule, dependencies, observations, barriers, encoding, compute, storage, communication, "
                          "transfer_shapes, replicated_bodies, alternating_buffers, spatial, layouts, loops, vectors, "
                          "load_windows, lifetimes, protocol, pipelines, timeline or numerics"),
                    Param("offset", "int", "first record index"),
                    Param("limit", "int", "records to return (1 to 16)"),
                ),
            ),
            Action(
                "cca_analyze",
                "Analyze lifted accelerator effects for reusable optimization opportunities.",
                ("analyze",),
                (
                    Param("candidate", "path", "directory with the candidate's lifted.json",
                          required=True, positional=True),
                    Param("contract", "path", "optional typed workload declaration for the candidate"),
                    Param("expert", "path", "expert lift directory or prepared analysis.json"),
                    Param("expert_catalog", "path", "operator-prepared expert catalog"),
                    Param("expert_id", "str", "expert ID from the catalog"),
                    Param("transfer", "bool", "compare checked effect motifs across different specs as hypotheses"),
                    Param("destination_spec", "path", "design to check against the candidate lift"),
                    Param("destination_program", "path", "prepared MLIR for independent destination discovery"),
                    Param("out", "out", "directory for the structured optimization evidence", required=True),
                ),
                records_evidence=True,
            ),
        ),
    ),
)
