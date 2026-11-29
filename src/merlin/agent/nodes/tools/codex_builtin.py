"""Codex's own optional capabilities, each grantable by name like any other tool.

They are all off unless a level or ``--with`` grants them; see
:data:`merlin.agent.codex.tools.SWITCHES` for what each switch sets.
"""

from merlin.agent.codex.tools import SWITCHES
from merlin.agent.nodes.tools.base import ToolSpec, Transport

TOOLS = tuple(
    ToolSpec(name=name, summary=switch.help, transport=Transport.CODEX, switch=name)
    for name, switch in SWITCHES.items()
)
