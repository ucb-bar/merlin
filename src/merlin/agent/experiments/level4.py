"""EL4, RTL-informed: EL3 plus hardware facts extracted from the RTL with CIRCT."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=4,
    name="RTL-informed",
    adds=("circt",),
    parent=3,
    note=(
        "Grants the RTL facts tool. The historical EL4 also changed the feedback treatment "
        "(advisory RTL checks in each grade); that treatment is not migrated, so feedback matches EL3."
    ),
)
