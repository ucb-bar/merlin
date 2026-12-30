"""Drive one Codex turn through either front end, the CLI or the Python SDK.

This layer knows nothing about rounds, grading or experiments; the rest of :mod:`merlin.agent` builds on it.

    runner = create_runner(CodexSettings(effort="low"), workspace, "Be brief.")
    outcome = runner.run_turn(TurnRequest("Fix the failing test.", None, turn_dir, timeout_s=600))
    print(outcome.status, outcome.usage, outcome.final_message)

See README.md in this package for the sandbox, the toolset and what was checked against Codex.
"""

from merlin.agent.codex.events import AgentEvent, EventKind, Item, ItemKind, Usage
from merlin.agent.codex.runners import create_runner
from merlin.agent.codex.settings import CodexSettings, ConfigError
from merlin.agent.codex.tools import McpServer, Toolset
from merlin.agent.codex.turn import Runner, TurnOutcome, TurnRequest, TurnStatus

__all__ = [
    "AgentEvent",
    "CodexSettings",
    "ConfigError",
    "EventKind",
    "Item",
    "ItemKind",
    "McpServer",
    "Runner",
    "Toolset",
    "TurnOutcome",
    "TurnRequest",
    "TurnStatus",
    "Usage",
    "create_runner",
]
