"""Who decides the block scales of a number format, and whether the choice works on the hardware.

Elements of a block-scaled format, such as MXFP4, share one scale per block. Whoever converts the data picks the scales.

**Software decides** for the data that it converts: the weights, and the activations unless the device converts them. The
application view names a rule for a format in ``formats["scales"]``, or one for each operand of a product::

    "scales": {"mxfp8": "requantizer",
               "mxfp4": {"weights": {"mode": "rceil"}, "activations": "requantizer"}}

A name stands for an entry of ``scale_rules`` in ``nums.py``. A dictionary names one of TorchAO's modes. It can also replace
the largest value of the format in the rule by a smaller one. An operand without a rule gets the default of TorchAO's MX
inference config: the smallest power of two that keeps the block inside the format.

**The hardware decides** two things, which ``nums.py`` describes and the operations of the ISA name:

* ``scale_rule``: how an operation picks the scales when the device converts data. It can only stand in for a conversion of
  the program that follows the same rule. ``device_conversions`` lists such operations.
* ``product``: how the device adds up the products. A sum that leaves its type is lost, so the elements of both operands
  must not be too large. ``headroom`` counts how many products of the largest elements fit. A design whose application
  chooses a rule that has no room for a single one is refused.
"""

from math import frexp, isinf, ldexp

from .format_choice import multiplied_formats
from .isa.operations import format_rows, operations
from .numerics.data_format import DataFormat, FloatType

# The operands of a product, in the order an operation lists them.
OPERANDS = ("activations", "weights")
# TorchAO's ScaleCalculationMode, with the name its formula has for the largest value of a format.
SCALE_MODES = {"floor": "max_exp", "ceil": "max_exp", "even": "max_exp", "rceil": "max_pos"}
TORCHAO_DEFAULT = {"mode": "rceil"}


def scale_rule(design, name, operand):
    """How software computes the scales of this operand, or None if the format has none. ``smallest_peak`` is the least
    largest element that the rule assumes for a block, so that an empty block has a scale."""
    if not _block_scaled(design, name):
        return None
    rule = design.application["formats"].get("scales", {}).get(name, {})
    if isinstance(rule, dict) and "mode" not in rule:
        rule = rule.get(operand, TORCHAO_DEFAULT)
    if isinstance(rule, str):
        return dict(design.numerics["scale_rules"][rule])
    largest, parameter = _element(design, name).max, SCALE_MODES[rule["mode"]]
    return {parameter: largest if parameter == "max_pos" else frexp(largest)[1] - 1, "smallest_peak": 2.0**-126, **rule}


def device_conversions(design, name, rule):
    """The operations that convert data to this format on the device and compute the scales by exactly this rule."""
    return [key for key, operation in operations(design.isa).items()
            if rule is not None and design.numerics.get("scale_rules", {}).get(operation.get("scale_rule")) == rule
            and any(formats[result] == name for formats, _ in format_rows(operation) for result in operation["results"])]


def largest_element(design, name, rule):
    """The largest element that a block can have after a conversion with this rule."""
    element, mode = _element(design, name), rule["mode"]
    if mode == "rceil":
        bound = rule["max_pos"]
    elif mode == "even":    # a peak that would round up to the next power of two gets the next scale
        bound = ldexp(2 - 2.0**-element.mantissa_bits, rule["max_exp"])
    else:
        bound = ldexp(1.0, rule["max_exp"] + (mode == "floor"))
    return element.decode(element.encode(bound))


def headroom(design, name):
    """How many products of the largest elements the hardware can add before the sum is lost: {rule in ``products``:
    (how many fit, how many it adds)}. Only equal signs and equal sizes in a row come this far."""
    first, second = (largest_element(design, name, scale_rule(design, name, operand)) for operand in OPERANDS)
    used = {operation["product"] for operation in operations(design.isa).values()
            if "product" in operation and any(
                {formats[key] for key in list(operation["operands"])[:2]} == {name} for formats, _ in format_rows(operation))}
    return {key: _fitting(design.numerics["products"][key], first, second) for key in sorted(used)}


def _fitting(rule, first, second):
    fraction, exponent = frexp(first * second)
    kept = ldexp(int(ldexp(fraction, rule["fraction_bits"] + 1)), exponent - rule["fraction_bits"] - 1)
    product, total = min(kept, rule["limit"]), 0.0
    for count, widths in enumerate(rule["sums"]):
        kind = FloatType(*widths)
        total = _rounded(kind, _rounded(kind, total) + _rounded(kind, product))
        if isinf(total):
            return count, len(rule["sums"])
    return len(rule["sums"]), len(rule["sums"])


def _rounded(kind, value):
    return kind.decode(kind.encode(value, saturate=False))


def _element(design, name):
    return DataFormat.from_record(name, design.numerics["formats"][name]).element


def _block_scaled(design, name):
    record = design.numerics["formats"][name]
    return record["kind"] == "floating" and bool(record.get("scales"))


def scale_report(design):
    """For each block-scaled format that the application uses: both rules, who can convert it, and the headroom."""
    choice = design.application.get("formats", {})
    used = dict.fromkeys(filter(None, (choice.get("default"), *choice.get("alternatives", {}))))
    rules = {name: {operand: scale_rule(design, name, operand) for operand in OPERANDS}
             for name in used if _block_scaled(design, name)}
    return {name: {**row, "device_conversions": device_conversions(design, name, row["activations"]),
                   "headroom": {key: f"{fit} of {count}" for key, (fit, count) in headroom(design, name).items()}}
            for name, row in rules.items()}


def validate_scales(design):
    for name, rule in design.numerics.get("scale_rules", {}).items():
        if set(rule) != {"mode", SCALE_MODES.get(rule.get("mode")), "smallest_peak"}:
            raise ValueError(f"scale rule {name} needs a mode, its parameter and the smallest peak")
    for name, rule in design.numerics.get("products", {}).items():
        if set(rule) != {"fraction_bits", "rounding", "flush_below", "limit", "sums", "overflow"} or not rule["sums"] or (
                rule["rounding"], rule["overflow"]) != ("toward_zero", "infinity"):
            raise ValueError(f"product {name}: unknown arithmetic")
    choice = design.application.get("formats") or {}
    scales, offered = choice.get("scales", {}), multiplied_formats(design)
    if not isinstance(scales, dict):
        raise ValueError("scales gives a rule for each format it names")
    for name, rule in scales.items():
        if name not in offered or not _block_scaled(design, name):
            raise ValueError(f"{name} is no block-scaled format that the hardware multiplies")
        both = rule.values() if isinstance(rule, dict) and rule and set(rule) <= set(OPERANDS) else [rule]
        for part in both:
            _validate_rule(design, name, part)
    for name in {choice.get("default"), *choice.get("alternatives", {})} & set(offered):
        if _block_scaled(design, name):
            for key, (fit, _) in headroom(design, name).items():
                if not fit:
                    raise ValueError(_no_room(design, name, key))


def _validate_rule(design, name, rule):
    known = design.numerics.get("scale_rules", {})
    if isinstance(rule, str):
        if rule not in known:
            raise ValueError(f"{name}: nums.py has no scale rule {rule}; it has {', '.join(known) or 'none'}")
    elif not isinstance(rule, dict) or rule.get("mode") not in SCALE_MODES:
        raise ValueError(f"{name}: a scale rule is a name from nums.py or has a mode, one of {', '.join(SCALE_MODES)}")
    elif extra := set(rule) - {"mode", SCALE_MODES[rule["mode"]]}:
        raise ValueError(f"{name}: mode {rule['mode']} takes {SCALE_MODES[rule['mode']]}, not {', '.join(sorted(extra))}")


def _no_room(design, name, key):
    first, second = (largest_element(design, name, scale_rule(design, name, operand)) for operand in OPERANDS)
    end = min(FloatType(*widths).max for widths in design.numerics["products"][key]["sums"])
    return (f"{name}: the scale rules in app.py allow elements up to {first:g} and {second:g}. One such product already leaves "
            f"the sums of the hardware ({key}), which end at {end:g}. Choose another rule in formats[\"scales\"], such as "
            + (" or ".join(f'"{rule}"' for rule in design.numerics.get("scale_rules", {})) or "a smaller max_pos"))
