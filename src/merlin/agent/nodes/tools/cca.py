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
                "Recover accelerator commands and their operands from a program (give elf or words).",
                ("lift",),
                (
                    Param("elf", "path", "linked RISC-V executable, or relocatable object such as forward.o"),
                    Param("words", "path", "one hexadecimal instruction word per line"),
                    Param("source", "path", "assembly the words were assembled from"),
                    Param("target", "path", "design description (cca.json)", required=True),
                    Param("facts", "path", "directory written by circt_extract", required=True),
                    Param("entry", "str", "entry symbol (default main; an object's function, e.g. forward)"),
                    Param("set", "list", "initial register values as REG=VALUE"),
                    Param("buffer", "list", "argument registers pointing at buffers, as REG=NAME:BYTES[@ADDRESS]"),
                    Param("place", "list", "an object's section addresses, as SECTION=ADDRESS"),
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
                    Param("target", "path", "design description (cca.json)", required=True),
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
                "cca_analyze",
                "Analyze lifted accelerator effects for reusable optimization opportunities.",
                ("analyze",),
                (
                    Param("candidate", "path", "directory with the candidate's lifted.json",
                          required=True, positional=True),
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
