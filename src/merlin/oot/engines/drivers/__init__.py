"""The generic drivers: one module per kind of simulator, each registered by its ``driver`` name.

A design's declaration (``sims/<fidelity>.json``) names the driver of each option and supplies
everything target-specific: binaries, arguments, memory map, platform identifiers.

``spike``            Spike, with the target's functional extension when installed
``verilator``        a chipyard RTL test harness binary (Verilator or any simulator with the same plusargs)
``gsim``             a gsim-emitted emulator, checked against its build receipt
``annotated-spike``  Spike with a timing model that estimates the timed window's cycles
``firesim``          FireSim through the host's ``fpga-run-elf`` wrapper (final tiers only)
``penguin``          Rust instruction model with JSON status and independent memory goldens
"""

# isort: off
from merlin.oot.engines.drivers import spike  # noqa: F401
from merlin.oot.engines.drivers import verilator  # noqa: F401
from merlin.oot.engines.drivers import gsim  # noqa: F401
from merlin.oot.engines.drivers import annotated_spike  # noqa: F401
from merlin.oot.engines.drivers import firesim  # noqa: F401
from merlin.oot.engines.drivers import penguin  # noqa: F401
# isort: on
