"""Hardware facts extracted from RTL lowered with CIRCT, each tied to its source lines (``merlin circt``)."""

from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport

TOOLS = (
    ToolSpec(
        name="circt",
        summary="Extract hardware facts from RTL with CIRCT and show each fact with its source lines.",
        transport=Transport.BROKER,
        module="merlin.tools.circt.cli",
        actions=(
            Action(
                "circt_extract",
                "Lower RTL with CIRCT and extract facts with their source lines (give fir or hw).",
                ("extract",),
                (
                    Param("fir", "path", "elaborated FIRRTL"),
                    Param("hw", "path", "generic HW IR with locations (skips lowering)"),
                    Param("top", "str", "module whose closure is analyzed", required=True),
                    Param("source_root", "path", "directory source locators are relative to", required=True),
                    Param("command", "list", "command ports as PATH:PORT"),
                    Param("name", "str", "design name shown in the report"),
                    Param("out", "out", "directory to write the facts into", required=True),
                ),
                # A run that binds circt.facts supplies the extracted facts, so extraction is not offered.
                produces="facts",
            ),
            Action(
                "circt_show",
                "Print one fact with its IR ops and source excerpts, or list all facts.",
                ("show",),
                (
                    Param("facts", "path", "directory written by circt_extract", required=True, positional=True),
                    Param("fact", "str", "fact id; omit to list all facts", positional=True),
                    Param("kind", "str", "only list facts of this kind"),
                ),
            ),
        ),
    ),
)
