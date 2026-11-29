"""Out-of-tree (OOT) MLIR compiler repositories: one format for C++ and xDSL targets.

A target compiler lives in its own repository, ``<target>-mlir``, laid out as
``merlin.oot.v1`` (see ``docs/oot-repository-format.md``). This package is how
Merlin works with such a repository:

- :mod:`.manifest`   read and validate ``merlin-oot.json``
- :mod:`.layout`     check the directory layout and the dialect/conversion chain
- :mod:`.probe`      compile programs the repository has never seen, through every dialect level
- :mod:`.run`        execute what it compiled (Spike, Verilator) and check every output element
- :mod:`.scaffold`   create a new repository in the format, for either flavor
- :mod:`.versions`   the repository's version history, kept outside the agent's reach
- :mod:`.provenance` the experiment report and reproducibility record of a version

``merlin oot check | probe | compile | run | new | export`` expose them on the command line.
"""
