"""EL4, RTL-informed: EL3 plus hardware facts extracted from the RTL with CIRCT."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=4,
    name="RTL-informed",
    adds=("circt",),
    parent=3,
    note="Grants the RTL facts tool. The comparison keeps the same task and grading tiers across levels.",
)
