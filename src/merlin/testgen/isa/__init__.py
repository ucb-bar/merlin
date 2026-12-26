"""Optional tests of a design from the operations of its ISA view, without any code for a target.

They verify the description, not a compiler. No compiler experiment needs them.

A description says for every operation what it computes, in which formats, which registers it depends on, and what it takes
of the hardware (:mod:`merlin.contracts.isa.operations`). That is enough to write its tests:

1. :mod:`.sizes` finds the smallest step and the largest value of every index, by asking what ``lower`` accepts.
2. :mod:`.cases` lists the cases: shapes, limits, value profiles, options, format switches, and formats that do not exist.
3. :mod:`.samples` draws operands in any data format, and keeps partial sums inside their types.
4. :mod:`.expected` computes the results from ``nums.py`` and the meaning of each step.
5. :mod:`.program` writes a program that puts the operands in place, runs the operations and prints what they wrote.
   :mod:`.image` writes the same program for a device that fetches its own instructions.
6. :mod:`.pytorch` builds PyTorch programs for the same operations, as a second check that does not use ``nums.py``.

``merlin design isa-tests`` does all of it. A gap in a description is reported with its reason, and never guessed.
"""

from .suite import run_suite

__all__ = ["run_suite"]
