"""Portable declarations for strict BF16 elementwise mappings."""

from merlin.contracts.isa.policy import forbidden, refuse


PREDICATES = {"add": "arith.addf", "multiply": "arith.mulf"}
UNARY = frozenset({"clear_negative_bf16", "scaled_e4m3_rne"})


def validate_elementwise(design, instructions):
    semantics = design.numerics.get("elementwise", {})
    mappings = design.software.get("elementwise_mappings", {})
    if not isinstance(semantics, dict) or not isinstance(mappings, dict):
        raise ValueError("elementwise semantics and mappings must be dictionaries")
    formats = design.numerics["formats"]
    for name, row in semantics.items():
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(row, dict) or set(row) != {"format", "rounding", "operations"}):
            raise ValueError("invalid elementwise numerical semantics")
        fmt = formats.get(row["format"], {}) if isinstance(row["format"], str) else {}
        operations = row["operations"]
        if ((fmt.get("name"), fmt.get("bits"), fmt.get("kind")) != ("bf16.raw", 16, "floating")
                or row["rounding"] != "nearest_even"
                or not isinstance(operations, list) or not operations
                or any(not isinstance(op, str) or op not in PREDICATES.keys() | UNARY for op in operations)
                or len(set(operations)) != len(operations)):
            raise ValueError(f"{name}: expected supported BF16 lane operations and their rounding")

    for name, mapping in mappings.items():
        if (not isinstance(name, str) or not name.isidentifier() or name in design.software["mappings"]
                or not isinstance(mapping, dict) or set(mapping) != {"semantics", "columns", "max_rows", "instruction"}):
            raise ValueError(f"{name}: invalid elementwise mapping fields or name")
        if (not isinstance(mapping["semantics"], str) or mapping["semantics"] not in semantics
                or any(type(mapping[key]) is not int or mapping[key] <= 0 for key in ("columns", "max_rows"))):
            raise ValueError(f"{name}: an elementwise mapping requires semantics and positive row limits")
        operations = semantics[mapping["semantics"]]["operations"]
        if set(operations) <= UNARY:
            binding = mapping["instruction"]
            if (len(operations) != 1 or not isinstance(binding, dict) or set(binding) != {"id"}
                    or not isinstance(binding["id"], str) or binding["id"] not in instructions):
                raise ValueError(f"{name}: a unary lane mapping requires one explicit instruction")
            refuse(forbidden(design), [binding["id"]], f"elementwise mapping {name}")
        else:
            if set(operations) & UNARY:
                raise ValueError(f"{name}: cannot mix unary and scalar-immediate operations")
            _validate_instruction(name, mapping["instruction"], instructions, operations,
                                  mapping["max_rows"], forbidden(design))


def _validate_instruction(name, binding, instructions, operations, max_rows, policy):
    if (not isinstance(binding, dict)
            or set(binding) != {"id", "payload", "register", "selector", "immediate", "rows", "opcodes"}):
        raise ValueError(f"{name}: elementwise mapping requires an instruction operand binding")
    if any(not isinstance(binding[key], str) or not binding[key]
           for key in ("id", "payload", "register", "selector", "immediate")):
        raise ValueError(f"{name}: elementwise ISA binding names must be nonempty strings")
    instruction = instructions.get(binding["id"], {})
    form = next((p for p in instruction.get("payloads", ()) if p["name"] == binding["payload"]), {})
    register = next((r for r in form.get("registers", ()) if r["register"] == binding["register"]), {})
    fields = {field["name"]: field for field in register.get("fields", ())}
    selector, immediate = fields.get(binding["selector"]), fields.get(binding["immediate"])
    row_binding = binding["rows"]
    if (not isinstance(row_binding, list) or len(row_binding) != 2
            or any(not isinstance(key, str) or not key for key in row_binding)):
        raise ValueError(f"{name}: elementwise row count must bind an instruction register field")
    row_fields = next((r["fields"] for r in form.get("registers", ()) if r["register"] == row_binding[0]), ())
    rows = next((field for field in row_fields if field["name"] == row_binding[1]), None)
    opcodes = binding["opcodes"]
    if (not selector or not immediate or not rows or selector == immediate or rows in (selector, immediate)
            or immediate["width"] != 16 or immediate.get("minimum", 0) != 0
            or immediate.get("maximum", 65535) != 65535 or immediate.get("step", 1) != 1
            or rows.get("minimum", 0) > 1 or rows.get("step", 1) != 1
            or max_rows > rows.get("maximum", (1 << rows["width"]) - 1)
            or form.get("availability") not in (None, "available")
            or not isinstance(opcodes, dict) or opcodes.keys() != set(operations)
            or any(type(value) is not int or not selector.get("minimum", 0) <= value <=
                   selector.get("maximum", (1 << selector["width"]) - 1) or value % selector.get("step", 1)
                   for value in opcodes.values()) or len(set(opcodes.values())) != len(opcodes)):
        raise ValueError(f"{name}: elementwise selector or immediate disagrees with the declared ISA")
    refuse(policy, [binding["id"]], f"elementwise mapping {name}")
