"""Compiler optimization from the design, hardware facts and observed performance."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=3,
    name="Merlin optimizer",
    parent=2,
    adds=("circt", "development", "lower", "schedule", "transformations"),
)
