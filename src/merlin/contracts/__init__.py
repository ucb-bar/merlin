"""Public design descriptions shared by compiler and specification consumers.

This module and its reader require only Python's standard library. Importing
them does not import a compiler, numerical framework, or private SpecIR module.
"""

from .arithmetic import evaluate_scalar, floating, scalar, signed
from .io import load_design, write_design
from .isa import fields
from .model import Design

__all__ = ["Design", "load_design", "write_design", "scalar", "signed", "floating", "fields", "evaluate_scalar"]
