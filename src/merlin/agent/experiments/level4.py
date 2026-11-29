"""EL4, RTL-informed: EL3 plus hardware facts extracted from the RTL with CIRCT."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=4,
    name="RTL-informed",
    adds=("circt",),
    parent=3,
    note=(
        "Grants the RTL facts tool. The historical EL4 also changed the feedback treatment (advisory RTL checks in "
        'each grade); that treatment is now `merlin oot rtl-checks`, an advisory grader tier (`"advisory": true`) '
        "that traces the RoCC commands of fresh compiled programs and checks them against the RTL facts. Tiers are "
        "not chosen per level, so a run config carries it for every arm with `--min-level 4`, which makes it a no-op "
        "below EL4 (see examples/designs/gemmini/experiments/compiler)."
    ),
)
