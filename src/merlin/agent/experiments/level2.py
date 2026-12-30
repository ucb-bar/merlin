"""EL2, Merlin infrastructure: read design descriptions and model bundles, generate exact tests."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=2,
    name="Merlin infrastructure",
    adds=("design", "frontend", "oot"),
    parent=1,
)
