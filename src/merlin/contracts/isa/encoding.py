"""Encode and decode the shared instruction and source-register payload records."""

from __future__ import annotations


def fields(rows):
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


def validate_fields(fields, width, *, fixed_mask=0):
    used, names = fixed_mask, set()
    for field in fields:
        name, offset, bits = field["name"], field["offset"], field["width"]
        if (not isinstance(name, str) or not name or name in names or type(offset) is not int
                or type(bits) is not int or offset < 0 or bits < 1 or offset + bits > width):
            raise ValueError("invalid or duplicate instruction field")
        mask = ((1 << bits) - 1) << offset
        if used & mask:
            raise ValueError(f"{name}: overlapping instruction fields")
        used |= mask
        names.add(name)
        lower, upper = field.get("minimum", 0), field.get("maximum", (1 << bits) - 1)
        if not 0 <= lower <= upper < 1 << bits or type(field.get("step", 1)) is not int or field.get("step", 1) < 1:
            raise ValueError(f"{name}: invalid field bounds")


def validate_modes(modes):
    names = set()
    for index, mode in enumerate(modes):
        name, width, mask, match = mode["id"], mode["width"], mode["mask"], mode["match"]
        if (name in names or not isinstance(name, str) or not name or type(mode["priority"]) is not int
                or mode["priority"] != index or mode.get("encoding") != "word"
                or type(width) is not int or not 1 <= width <= 64 or type(mask) is not int
                or type(match) is not int or not 0 <= match <= mask < 1 << width or match & mask != match):
            raise ValueError("invalid instruction name, priority, width, mask or match")
        names.add(name)
        validate_fields(mode.get("operands", ()), width, fixed_mask=mask)
        forms = set()
        for form in mode.get("payloads", ()):
            if form["name"] in forms:
                raise ValueError("duplicate payload form")
            forms.add(form["name"])
            registers = set()
            for register in form["registers"]:
                if register["register"] in registers or not 1 <= register["width"] <= 64:
                    raise ValueError("invalid payload register")
                registers.add(register["register"])
                validate_fields(register["fields"], register["width"])
            if selector := form.get("selector"):
                register = next((r for r in form["registers"] if r["register"] == selector["register"]), None)
                field = next((f for f in register["fields"] if f["name"] == selector["field"]), None) if register else None
                if field is None or not 0 <= selector["value"] < 1 << field["width"]:
                    raise ValueError("invalid payload selector")


def word_bits(modes):
    """The bits that one instruction takes in an image: the smallest power of two from 8 on that holds every instruction."""
    return max(8, 1 << (max(mode["width"] for mode in modes) - 1).bit_length())


def _pack(fields, values):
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


def _extract(fields, value):
    return {field["name"]: (value >> field["offset"]) & ((1 << field["width"]) - 1) for field in fields}


def decode(modes, word):
    for mode in modes:
        if type(word) is int and 0 <= word < 1 << mode["width"] and word & mode["mask"] == mode["match"]:
            return mode["id"], _extract(mode.get("operands", ()), word)
    raise ValueError("no instruction matches the supplied word")


def encode(modes, name, operands):
    mode = next((row for row in modes if row["id"] == name), None)
    if mode is None:
        raise ValueError(f"unknown instruction {name!r}")
    word = mode["match"] | _pack(mode.get("operands", ()), operands)
    if decode(modes, word)[0] != name:
        raise ValueError("encoded word selects an earlier instruction")
    return word


def decode_payload(mode, values):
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
        return form["name"], decoded
    raise ValueError("no described payload form matches")


def encode_payload(mode, name, operands):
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
