"""Out-of-tree (OOT) MLIR compiler repositories: one format for C++ and xDSL targets.

A target compiler lives in its own repository, ``<target>-mlir``, laid out as
``merlin.oot`` (see ``docs/07-out-of-tree-compilers/README.md``). This package is how
Merlin works with such a repository, in three parts:

- :mod:`.repository`  the contract with a repository: its manifest, layout, hooks, the
                      forms it accepts, composition with a base, its version history and
                      provenance, and a scaffold for new ones
- :mod:`.grading`     grade what it compiles: probe programs through every dialect level,
                      run them and check every output element (``run``), on a model's
                      contraction sites or whole phases (``qualify``, ``phase``), and the
                      advisory RTL checks on its command streams (``rtlchecks``)
- :mod:`.engines`     the simulators those runs execute on: generic drivers here, and each
                      design's declarations (``<design>/sims/<fidelity>.json``) with pins
- :mod:`.designs`     where a target's design is (``--design``, ``$MERLIN_OOT_DESIGN``,
                      ``examples/designs/<target>``)

Nothing target-specific lives here: a target's commands, memories and simulators are
data in its design. ``merlin oot check | probe | compile | run | qualify | rtl-checks | sims |
new | export | lower`` expose them on the command line (:mod:`.cli`).
"""
