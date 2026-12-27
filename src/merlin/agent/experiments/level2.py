"""EL2, Merlin infrastructure: read design descriptions and model bundles, generate exact tests."""

from merlin.agent.experiments import Level

LEVEL = Level(
    number=2,
    name="Merlin infrastructure",
    adds=("design", "frontend", "oot"),
    parent=1,
    note=(
        "Remapped: the historical EL2 (cpp_merlininfra) granted the C++ out-of-tree generators, "
        "which this branch does not have. Runs at this level are not comparable with historical EL2 runs."
    ),
)
