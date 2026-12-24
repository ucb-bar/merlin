"""Which data formats the matrix products of a program use.

The hardware usually multiplies more than one format. ``config.py`` and the format rows of ``isa["operations"]`` say
which. The application view picks from them in ``formats``::

    "formats": {"default": "mxfp8", "alternatives": [("mxfp4", ["*.mlp.*"])]}

A name is the format of both inputs of a product. A layer gets the first alternative that has a pattern matching its
name, and otherwise the default. The names go to the quantizer, come back as the formats of each operation in the
program, and select a format row of the ISA. That row says which CSR values the operation needs.

``formats`` may also have ``scales``, the rule for the block scales of a format: see :mod:`merlin.contracts.block_scales`.
"""

from fnmatch import fnmatchcase

from .isa.computations import CONTRACTIONS
from .isa.operations import format_rows, operations, steps


def multiplied_formats(design):
    """The formats that some contraction of the design takes for both inputs, in declaration order."""
    found = {}
    for operation in operations(design.isa).values():
        if steps(operation)[0] in CONTRACTIONS:
            first, second = list(operation["operands"])[:2]
            found |= dict.fromkeys(formats[first] for formats, _ in format_rows(operation)
                                   if formats[first] == formats[second])
    return list(found)


def chosen_formats(design):
    """The formats that the application uses: the default, then the alternatives."""
    choice = design.application.get("formats")
    return list(dict.fromkeys([choice["default"], *(name for name, _ in choice.get("alternatives", ()))])) if choice else []


def format_of(design, layer):
    """The format the application chose for the layer with this name."""
    choice = design.application["formats"]
    return next((name for name, patterns in choice.get("alternatives", ())
                 if any(fnmatchcase(layer, pattern) for pattern in patterns)), choice["default"])


def validate_formats(design):
    choice = design.application.get("formats")
    if choice is None:
        return
    if not isinstance(choice, dict) or not {"default"} <= set(choice) <= {"default", "alternatives", "scales"}:
        raise ValueError("formats needs a default, and may have alternatives and scales")
    alternatives = choice.get("alternatives", ())
    if not isinstance(alternatives, (list, tuple)) or any(
            not isinstance(row, (list, tuple)) or len(row) != 2 or not isinstance(row[1], (list, tuple)) or not row[1]
            or any(not isinstance(pattern, str) or not pattern for pattern in row[1]) for row in alternatives):
        raise ValueError("each alternative is a format with the patterns of the layers that use it")
    if unknown := set(chosen_formats(design)) - set(offered := multiplied_formats(design)):
        raise ValueError(f"the hardware does not multiply {', '.join(sorted(unknown))}; it has {', '.join(offered)}")
