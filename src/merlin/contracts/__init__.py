"""Merlin design contracts and portable snapshots with standard-library loading."""

from .numerics.arithmetic import evaluate_scalar, floating, scalar, signed, unsigned
from .io import load_design, write_design
from .isa.encoding import fields
from .model import Design

__all__ = ["Design", "load_design", "write_design", "scalar", "signed", "unsigned", "floating", "fields", "evaluate_scalar"]
