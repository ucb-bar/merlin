"""Merlin design contracts and portable snapshots with standard-library loading."""

from pathlib import Path

from .numerics.arithmetic import evaluate_scalar, floating, scalar, signed, unsigned
from .io import load_design, write_design
from .isa.encoding import fields
from .model import Design

# Previously published flat imports resolve to small re-exports. Searching this
# package-local directory last keeps them lazy, including the optional xDSL runner.
__path__.append(str(Path(__file__).with_name("_compat")))

__all__ = ["Design", "load_design", "write_design", "scalar", "signed", "unsigned", "floating", "fields", "evaluate_scalar"]
