"""Encode and decode the shared instruction and source-register payload records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field

from ..views import Record
from .fields import OperandField


def unnamed(layout: Record) -> int:
    """Bits outside the instruction selector and all named fields, in a word or a payload register."""
    fields = layout["fields"] if "fields" in layout else layout.get("operands", ())
    used = layout.get("mask", 0)
    for field in fields:
        used |= ((1 << field["width"]) - 1) << field["offset"]
    mask: int = ((1 << layout["width"]) - 1) & ~used
    return mask


def padding(layout: Record, *, ignored: int = 0) -> None:
    """Make the remaining bits reserved-zero except those explicitly ignored by the target."""
    mask = unnamed(layout)
    if type(ignored) is not int or ignored < 0 or ignored & ~mask:
        raise ValueError("ignored bits overlap named fields or exceed the layout")
    if mask:
        layout["padding"] = {"reserved_zero": mask & ~ignored, "ignored": ignored}


@dataclass(frozen=True)
class Padding:
    """Reserve unused positions as zero, except masks explicitly documented as ignored."""
    ignored_words: dict[str, int] = dataclass_field(default_factory=dict)
    ignored_registers: dict[tuple[str, str, str], int] = dataclass_field(default_factory=dict)

    # An all-ones subword can alias the same named fields with zero padding.
    all_ones: dict[tuple[str, str, str], int] = dataclass_field(default_factory=dict)

    def apply(self, instructions: Iterable[Record]) -> None:
        words, registers = self.ignored_words.copy(), self.ignored_registers.copy()
        aliases = self.all_ones.copy()
        for mode in instructions:
            padding(mode, ignored=words.pop(mode["id"], 0))
            for form in mode.get("payloads", ()):
                for register in form["registers"]:
                    key = (mode["id"], form["name"], register["register"])
                    padding(register, ignored=registers.pop(key, 0))
                    if key in aliases:
                        if "padding" not in register:
                            raise ValueError("sentinel needs reserved bits")
                        register["padding"]["all_ones"] = aliases.pop(key)
                        _validate_padding(register)
        if words or registers or aliases:
            raise ValueError("padding declaration names an unknown layout")


def _validate_padding(layout: Record) -> None:
    if "padding" not in layout:
        return  # Older snapshots make no promise about unused bits.
    policy = layout["padding"]
    if (not isinstance(policy, dict) or set(policy) - {"all_ones"} != {"reserved_zero", "ignored"}
            or any(type(mask) is not int or mask < 0 for mask in policy.values())
            or policy["reserved_zero"] & policy["ignored"]
            or policy["reserved_zero"] | policy["ignored"] != unnamed(layout)):
        raise ValueError("padding must classify exactly the unnamed bits without overlap")
    if "all_ones" in policy:
        mask = policy["all_ones"]
        if ("register" not in layout or mask >= 1 << layout["width"] or not mask & policy["reserved_zero"]
                or mask & policy["ignored"] or not mask & ~unnamed(layout)):
            raise ValueError("sentinel must span both named and reserved bits in one register")


class ReservedBitsError(ValueError):
    """A known encoding with a noncanonical value in a reserved position."""


def _check_padding(layout: Record, value: int) -> None:
    policy = layout.get("padding", {})
    bad = value & policy.get("reserved_zero", 0)
    sentinel = policy.get("all_ones", 0)
    if value & sentinel == sentinel:
        bad &= ~sentinel
    if bad:
        name = layout.get("id") or layout["register"]
        raise ReservedBitsError(f"{name}: reserved bits must be zero (set {bad:#x})")


def padding_error(layout: Record, value: int) -> str | None:
    """Diagnose a noncanonical word or payload without assuming the hardware traps."""
    try:
        _check_padding(layout, value)
    except ReservedBitsError as error:
        return str(error)
    return None


def fields(rows: Iterable[tuple[str, int, int] | tuple[str, int, int, Record]]) -> list[Record]:
    """Expand (name, low bit, width, optional bounds/units) into shared fields."""
    result = []
    for row in rows:
        if len(row) not in (3, 4):
            raise ValueError("a field needs name, offset, width and optional constraints")
        extra = row[3] if len(row) == 4 else {}
        if not isinstance(extra, dict) or set(extra) - {"step", "minimum", "maximum", "unit"}:
            raise ValueError("unknown field constraint")
        result.append({"name": row[0], "offset": row[1], "width": row[2], "step": 1, **extra})
    return result


def _domain(field: Record) -> range:
    """A step aligns values to zero, even when the first legal value exceeds the lower bound."""
    bits, step = field["width"], field.get("step", 1)
    low, high = field.get("minimum", 0), field.get("maximum", (1 << bits) - 1)
    if (type(low) is not int or type(high) is not int or type(step) is not int
            or not 0 <= low <= high < 1 << bits or step < 1):
        raise ValueError(f"{field['name']}: invalid field bounds")
    return OperandField(field["name"], field["offset"], bits, minimum=low, maximum=high, step=step).domain(xlen=bits)


def validate_fields(fields: Iterable[Record], width: int, *, fixed_mask: int = 0) -> None:
    used, names = fixed_mask, set()
    for field in fields:
        name, offset, bits = field["name"], field["offset"], field["width"]
        if (not isinstance(name, str) or not name or name in names or type(offset) is not int
                or type(bits) is not int or offset < 0 or bits < 1):
            raise ValueError("invalid or duplicate instruction field")
        if offset + bits > width:
            raise ValueError(f"instruction field {name} ends at bit {offset + bits - 1} of a {width}-bit instruction")
        mask = ((1 << bits) - 1) << offset
        if used & mask:
            raise ValueError(f"{name}: overlapping instruction fields")
        used |= mask
        names.add(name)
        if "row_store" in field or "exclusive_end" in field:
            store = field.get("row_store")
            if (not isinstance(store, str) or not store.isidentifier()
                    or type(field.get("exclusive_end")) is not bool or type(field.get("maximum")) is not int):
                raise ValueError(f"{name}: invalid local row binding")
        _domain(field)


def validate_modes(modes: Iterable[Record]) -> None:
    names = set()
    for index, mode in enumerate(modes):
        name, width, mask, match = mode["id"], mode["width"], mode["mask"], mode["match"]
        if (name in names or not isinstance(name, str) or not name or type(mode["priority"]) is not int
                or mode["priority"] != index or mode.get("encoding") != "word"
                or type(width) is not int or not 1 <= width <= 128 or type(mask) is not int
                or type(match) is not int or not 0 <= match <= mask < 1 << width or match & mask != match):
            raise ValueError("invalid instruction name, priority, width, mask or match")
        names.add(name)
        validate_fields(mode.get("operands", ()), width, fixed_mask=mask)
        _validate_padding(mode)
        effects = {
            "lane_operation", "lane_exchange", "lane_transfer", "lane_fence", "local_barrier", "mask_control",
            "warp_operation", "vector_transfer", "vector_operation", "register_equation", "scalar", "payloads",
        }
        if len(effects.intersection(mode)) > 1:
            raise ValueError(f"{name}: conflicting instruction effects")
        if "local_barrier" in mode:
            from .collective import LocalBarrier

            LocalBarrier.read(mode)
        if "lane_exchange" in mode:
            from .exchange import Exchange

            Exchange.read(mode)
        if "lane_fence" in mode:
            from .lane_memory import LaneFence

            LaneFence.read(mode)
        if "lane_transfer" in mode:
            from .lane_memory import AccessBinding

            AccessBinding.read(mode)
        if "warp_operation" in mode:
            from .lane_ops import WarpOp

            WarpOp.read(mode)
        if "mask_control" in mode:
            from .lane_ops import MaskOp

            MaskOp.read(mode)
        if "vector_transfer" in mode:
            from .vector_memory import TransferBinding

            TransferBinding.read(mode)
        if "vector_operation" in mode:
            from .vector_ops import VectorBinding

            VectorBinding.read(mode)
        if "register_equation" in mode:
            from ..indexed import Equation
            from .lane_ops import RegisterPorts

            RegisterPorts.read(mode).check(Equation.from_record(mode["register_equation"]))
        if "lane_operation" in mode:
            from .lane_ops import LaneBinding

            LaneBinding.read(mode)
        forms = set()
        for form in mode.get("payloads", ()):
            if form["name"] in forms:
                raise ValueError("duplicate payload form")
            forms.add(form["name"])
            registers = set()
            for register in form["registers"]:
                if (register["register"] in registers or type(register["width"]) is not int
                        or not 1 <= register["width"] <= 64):
                    raise ValueError("invalid payload register")
                registers.add(register["register"])
                validate_fields(register["fields"], register["width"])
                _validate_padding(register)
            if selector := form.get("selector"):
                register = next((r for r in form["registers"] if r["register"] == selector["register"]), None)
                field = next((f for f in register["fields"] if f["name"] == selector["field"]), None) if register else None
                if field is None or type(selector["value"]) is not int or selector["value"] not in _domain(field):
                    raise ValueError("invalid payload selector")


def _pack(fields: Iterable[Record], values: Mapping[str, int]) -> int:
    fields = tuple(fields)
    if set(values) != {field["name"] for field in fields}:
        raise ValueError("supply exactly the operands in the declared layout")
    result = 0
    for field in fields:
        value, bits = values[field["name"]], field["width"]
        if (type(value) is not int or not field.get("minimum", 0) <= value <= field.get("maximum", (1 << bits) - 1)
                or value % field.get("step", 1)):
            raise ValueError(f"{field['name']}: value does not fit its bounds or alignment")
        result |= value << field["offset"]
    return result


def _extract(fields: Iterable[Record], value: int) -> dict[str, int]:
    return {field["name"]: (value >> field["offset"]) & ((1 << field["width"]) - 1) for field in fields}


def decode(modes: Iterable[Record], word: int) -> tuple[str, dict[str, int]]:
    for mode in modes:
        if type(word) is int and 0 <= word < 1 << mode["width"] and word & mode["mask"] == mode["match"]:
            _check_padding(mode, word)
            return mode["id"], _extract(mode.get("operands", ()), word)
    raise ValueError("no instruction matches the supplied word")


def encode(modes: Iterable[Record], name: str, operands: Mapping[str, int]) -> int:
    modes = tuple(modes)
    mode = next((row for row in modes if row["id"] == name), None)
    if mode is None:
        raise ValueError(f"unknown instruction {name!r}")
    word: int = mode["match"] | _pack(mode.get("operands", ()), operands)
    if decode(modes, word)[0] != name:
        raise ValueError("encoded word selects an earlier instruction")
    return word


def decode_payload(mode: Record, values: Mapping[str, int]) -> tuple[str, dict[str, dict[str, int]]]:
    for form in mode.get("payloads", ()):
        decoded = {}
        for register in form["registers"]:
            value = values.get(register["register"])
            if type(value) is not int or not 0 <= value < 1 << register["width"]:
                raise ValueError(f"supply a valid {register['width']}-bit {register['register']}")
            decoded[register["register"]] = _extract(register["fields"], value)
        selector = form.get("selector")
        if selector and decoded[selector["register"]][selector["field"]] != selector["value"]:
            continue
        # Select the form first. A bit can be reserved in one form and an operand in another.
        for register in form["registers"]:
            _check_padding(register, values[register["register"]])
        return form["name"], decoded
    raise ValueError("no described payload form matches")


def encode_payload(mode: Record, name: str, operands: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    form = next((row for row in mode.get("payloads", ()) if row["name"] == name), None)
    if form is None or set(operands) != {r["register"] for r in form["registers"]}:
        raise ValueError("unknown payload or wrong register operands")
    selector, values = form.get("selector"), {}
    for register in form["registers"]:
        fields = dict(operands[register["register"]])
        if selector and selector["register"] == register["register"]:
            supplied = fields.setdefault(selector["field"], selector["value"])
            if supplied != selector["value"]:
                raise ValueError("payload selector conflicts with operands")
        values[register["register"]] = _pack(register["fields"], fields)
    if decode_payload(mode, values)[0] != name:
        raise ValueError("encoded registers select an earlier payload form")
    return values
