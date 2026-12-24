"""Tests of a design from small PyTorch modules, each of which covers several related operators.

:mod:`.library` has the modules. :mod:`.scope` reads from a design and the table of ``merlin design aten`` which operators the
device can run, and measures which ones a module emits. :mod:`.suite` chooses the fewest modules and captures them.
``merlin design module-tests`` does all of it.
"""

from .suite import run_modules

__all__ = ["run_modules"]
