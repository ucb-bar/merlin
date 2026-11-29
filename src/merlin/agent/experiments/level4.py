"""EL4, RTL-informed: EL3 plus hardware facts extracted from the RTL with CIRCT."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=4,
    name="RTL-informed",
    adds=("circt",),
    parent=3,
    note=(
        "Grants the RTL facts tool. The historical EL4 also changed the feedback treatment "
        "(advisory RTL checks in each grade). The mechanism for that now exists: a grader tier marked "
        '"advisory": true runs every round, is shown in the brief and never gates. The RTL checker '
        "itself is ported separately as a grader command; until a run config adds it as an advisory "
        "tier, feedback matches EL3."
    ),
)
