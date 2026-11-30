"""Agents in Merlin experiments: an architect runs loops of steps, staffed by subagents, with granted tools.

    from merlin.agent import Architect, load_config

    result = Architect(load_config(Path("run.json"))).run()
    print(result.grant.id, result.reason.value, result.converged)

See README.md in this package for the layout.
"""

from merlin.agent.architect import Architect, RunError, RunResult
from merlin.agent.config import (
    Budget,
    ConfigError,
    Experiment,
    GradeSchedule,
    GradeTier,
    Objective,
    RunConfig,
    load_config,
)
from merlin.agent.nodes.steps.decide import StopReason

__all__ = [
    "Architect",
    "Budget",
    "ConfigError",
    "Experiment",
    "GradeSchedule",
    "GradeTier",
    "Objective",
    "RunConfig",
    "RunError",
    "RunResult",
    "StopReason",
    "load_config",
]
