"""Which data formats the matrix products of a program use.

The hardware usually multiplies more than one format. ``config.py`` and the format rows of ``isa["operations"]`` say
which. The application view picks from them in ``formats``::

    "formats": {"default": "mxfp8", "alternatives": {"mxfp4": ["*.mlp.*"]}}

A name is the format of both inputs of a product. A layer gets the first alternative that has a pattern matching its
name, and otherwise the default. The names go to the quantizer, come back as the formats of each operation in the
program, and select a format row of the ISA. That row says which CSR values the operation needs.

A block-scaled format also needs a rule for its scales, when software converts the data. The default is the one of TorchAO's
MX inference config: the scale is the smallest power of two that keeps the block inside the format. ``scales`` picks
another rule for a format::

    "scales": {"mxfp8": "hardware", "mxfp4": {"mode": "floor", "max_exp": 1}}

``"hardware"`` is the rule of the converter in the hardware, from ``numerics.policy.operand_scale``. A dictionary names one
of TorchAO's modes. It can also replace the largest value of the format in the rule by a smaller one, which leaves headroom
for the products.
"""

from fnmatch import fnmatchcase
from math import frexp

from .isa.operations import CONTRACTIONS, format_rows, operations, steps
from .numerics.data_format import DataFormat

# TorchAO's ScaleCalculationMode, with the name its formula has for the largest value of a format.
SCALE_MODES = {"floor": "max_exp", "ceil": "max_exp", "even": "max_exp", "rceil": "max_pos"}
TORCHAO_DEFAULT = {"mode": "rceil"}


def multiplied_formats(design):
    """The formats that some contraction of the design takes for both inputs, in declaration order."""
    found = {}
    for operation in operations(design.isa).values():
        if steps(operation)[0] in CONTRACTIONS:
            first, second = list(operation["operands"])[:2]
            found |= dict.fromkeys(formats[first] for formats, _ in format_rows(operation)
                                   if formats[first] == formats[second])
    return list(found)


def format_of(design, layer):
    """The format the application chose for the layer with this name."""
    choice = design.application["formats"]
    return next((name for name, patterns in choice.get("alternatives", {}).items()
                 if any(fnmatchcase(layer, pattern) for pattern in patterns)), choice["default"])


def scale_rule(design, name):
    """How software computes the block scales of a format, or None if it has none. ``smallest_peak`` is the least largest
    element that the rule assumes for a block, so that an empty block has a scale."""
    if not design.numerics["formats"][name].get("scales") or design.numerics["formats"][name]["kind"] != "floating":
        return None
    rule = design.application["formats"].get("scales", {}).get(name, TORCHAO_DEFAULT)
    if rule == "hardware":
        hardware = design.numerics["policy"]["operand_scale"]
        return {"mode": "floor", "max_exp": hardware["exponent_shift"], "smallest_peak": hardware["minimum_absmax"]}
    largest = DataFormat.from_record(name, design.numerics["formats"][name]).element.max
    parameter = SCALE_MODES[rule["mode"]]
    return {parameter: largest if parameter == "max_pos" else frexp(largest)[1] - 1, "smallest_peak": 2.0**-126, **rule}


def _validate_scales(design, scales, offered):
    if not isinstance(scales, dict):
        raise ValueError("scales gives a rule for each format it names")
    for name, rule in scales.items():
        record = design.numerics["formats"][name] if name in offered else {}
        if record.get("kind") != "floating" or not record.get("scales"):
            raise ValueError(f"{name} is no block-scaled format that the hardware multiplies")
        if rule == "hardware":
            if "operand_scale" not in design.numerics["policy"]:
                raise ValueError(f"{name}: the design does not describe a converter in the hardware")
        elif not isinstance(rule, dict) or rule.get("mode") not in SCALE_MODES:
            raise ValueError(f"{name}: a scale rule is \"hardware\" or has a mode, one of {', '.join(SCALE_MODES)}")
        elif extra := set(rule) - {"mode", SCALE_MODES[rule["mode"]]}:
            raise ValueError(f"{name}: mode {rule['mode']} takes {SCALE_MODES[rule['mode']]}, not {', '.join(sorted(extra))}")


def validate_formats(design):
    choice = design.application.get("formats")
    if choice is None:
        return
    if not isinstance(choice, dict) or not {"default"} <= set(choice) <= {"default", "alternatives", "scales"}:
        raise ValueError("formats needs a default, and may have alternatives and scales")
    alternatives = choice.get("alternatives", {})
    if not isinstance(alternatives, dict) or any(
            not isinstance(patterns, (list, tuple)) or not patterns or any(not isinstance(p, str) or not p for p in patterns)
            for patterns in alternatives.values()):
        raise ValueError("each alternative format needs the patterns of the layers that use it")
    if unknown := {choice["default"], *alternatives} - set(offered := multiplied_formats(design)):
        raise ValueError(f"the hardware does not multiply {', '.join(sorted(unknown))}; it has {', '.join(offered)}")
    _validate_scales(design, choice.get("scales", {}), offered)
