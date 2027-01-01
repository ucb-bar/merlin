"""Portable declarations for elementwise mappings: strict BF16 lanes, saturating byte sums and byte pools."""

import gzip
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from merlin.common.digest import is_sha256
from merlin.contracts.isa.operands import selector_cases
from merlin.contracts.isa.policy import forbidden, refuse
from merlin.contracts.numerics.arithmetic import floating, signed
from merlin.contracts.numerics.declarations import BF16_LUT

PREDICATES = {"add": "arith.addf", "multiply": "arith.mulf"}
# The equation operator is independent of the software mapping name.
OPERATORS = {
    "add": "add", "subtract": "sub", "multiply": "mul", "minimum": "minimum", "maximum": "maximum",
    "row_sum_f32_tree_broadcast": "row_sum", "row_max_total_broadcast": "row_max",
}
ROWS = frozenset({"row_sum_f32_tree_broadcast", "row_max_total_broadcast"})
BINARY = OPERATORS.keys() - ROWS
ROUNDED = BINARY - {"maximum", "minimum"}
UNARY = ROWS | {"transpose_e4m3"}
EXACT = {"row_max_total_broadcast", "maximum", "minimum", "transpose_e4m3"}
#: clamp(a + b + c) of two signed tensors of one format, for a constant c. It has no tile: any shape and layout will do.
SUM = "saturating_sum"
#: The maximum over square windows of a signed tensor, whose padding never wins. The ISA says which windows a store takes.
MAX_POOL = "max_pool"
# A lane function reads one lane and at most one parameter for the whole tile, a literal byte or a signed cell. Or it
# fills a tile from two signed cells.
PORTS = [[16, False]], [[16, False], [8, False]], [[16, False], [32, True]], [[32, True], [32, True]]
OUTPUTS = floating("bf16.raw", 16), floating("fp8.e4m3.raw", 8), signed(32)
NODES = 128  # different expressions in its record


def table_operation(op):
    """Designs name their own unary tables and functions without redefining built-in operations."""
    return isinstance(op, str) and op.isidentifier() and op not in BINARY | UNARY | {SUM, MAX_POOL}


def is_nan(word):
    return 0 <= word <= 0xffff and word & 0x7fff > 0x7f80


def _rounds(row):
    """A row with a NaN word names one operation that computes in f32 and then rounds once."""
    operations, rounding = row["operations"], row["rounding"]
    if "nan" in row:
        return (type(row["nan"]) is int and is_nan(row["nan"]) and len(operations) == 1
                and (rounding in ("nearest_even", "truncate") and operations[0] in ROUNDED
                     or rounding == "nearest_even" and operations[0] == "row_sum_f32_tree_broadcast"))
    return (rounding == "nearest_even" and set(operations) <= PREDICATES.keys()
            or rounding == "exact" and len(operations) == 1 and operations[0] in EXACT)


def _reference_path(row):
    import os

    from merlin.common.paths import out_dir

    digest = row["sha256"]
    if not is_sha256(digest):
        raise ValueError("invalid unary reference digest")
    return Path(os.environ.get("MERLIN_NUMERICS_DIR") or out_dir() / "numerics") / digest


_TABLE_BYTES = BF16_LUT.table_bytes


def _check_table(row, words):
    if len(words) != _TABLE_BYTES or sha256(words).hexdigest() != row["sha256"]:
        raise ValueError("unary table length or digest mismatch")
    half = _TABLE_BYTES // 2
    if row.get("sign_insensitive") and words[:half] != words[half:]:
        raise ValueError("the sign bit changes a declared sign-insensitive table")


def _words(path: Path) -> bytes:
    """Decode at most one BF16 domain plus one byte to detect oversized data."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected ordinary numerical data at {path}")
    if path.suffix == ".gz":
        try:
            with gzip.open(path) as stream:
                return stream.read(_TABLE_BYTES + 1)
        except (gzip.BadGzipFile, EOFError, zlib.error) as error:
            raise ValueError(f"invalid compressed unary reference {path}") from error
    with path.open("rb") as stream:
        return stream.read(_TABLE_BYTES + 1)


def reference_table(row):
    """Use a verified cache entry or bundled readback. Never mask corrupt data."""
    from merlin.contracts.authored import bundled_table

    path = _reference_path(row)
    if not path.exists() and not path.is_symlink():
        path = bundled_table(path.name)
        if path is None:
            raise ValueError(f"missing unary reference {row['sha256']}. Run merlin design import-numerics SPEC DIRECTORY")
    words = _words(path)
    _check_table(row, words)
    return words


def import_numerics(design, directory: Path, *, bundle: Path | None = None) -> int:
    """Validate all references, then publish raw cache entries or reproducible gzip files."""
    rules = {key: row for key, row in design.numerics.get("elementwise", {}).items()
             if row.get("rounding") == "table"}
    if not rules:
        raise ValueError("the spec declares no external unary references")
    pending = {_reference_path(row) for row in rules.values()}
    digests = {path.name for path in pending}
    found = {}
    for entry in directory.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.suffix != ".gz" and entry.stat().st_size != _TABLE_BYTES:
            continue
        data = _words(entry)
        if len(data) == _TABLE_BYTES and (digest := sha256(data).hexdigest()) in digests:
            found[digest] = data
    missing = [key for key, row in rules.items() if row["sha256"] not in found]
    if missing:
        raise ValueError(f"missing or incorrect numerical data for {sorted(missing)}")
    for row in rules.values():
        _check_table(row, found[row["sha256"]])
    for dest in pending:
        data = found[dest.name]
        if bundle is not None:
            dest = bundle / (dest.name + ".gz")
            data = gzip.compress(data, mtime=0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(data)
        try:
            Path(f.name).replace(dest)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return len(pending)


def _nodes(expression):
    yield str(expression)
    for part in expression[1:]:
        if isinstance(part, (list, tuple)):
            yield from _nodes(part)


def _check_function(design, name, row):
    """Refuse a record that no lane could hold, which discovery would otherwise leave on the host."""
    record, output = (view.get(row[key]) if isinstance(row[key], str) else None for view, key in (
        (design.numerics["functions"], "function"), (design.numerics["formats"], "output")))
    if record is None or [list(port) for _, *port in record["arguments"]] not in PORTS:
        raise ValueError(f"{name}: a lane function reads one 16-bit lane and at most a literal byte or a signed cell, "
                         "or two signed cells")
    if design.numerics["formats"][row["format"]]["bits"] != record["arguments"][0][1]:
        raise ValueError(f"{name}: a lane function reads its first argument in the declared format")
    if output not in OUTPUTS or output["bits"] != record["result"][0]:
        raise ValueError(f"{name}: a lane function returns BF16, E4M3, or i32 words of its record's width")
    if "reduction" in row and (row["reduction"] != "maximum" or len(record["arguments"]) != 1
                               or list(record["result"]) != [32, True]):
        raise ValueError(f"{name}: only a function of the lane alone with an i32 result reduces to a maximum")
    if len(set(_nodes(record["expression"]))) > NODES:
        raise ValueError(f"{name}: a lane function holds at most {NODES} different expressions")


def _check_operands(numerics, name, case):
    """Lanes come first, then a parameter that fits its argument. Only a lane function lists its arguments."""
    rule = case["numerical"]
    rule = numerics["elementwise"][rule["rule"]] if "rule" in rule else rule
    (operation,), reads = rule["operations"], case["reads"]
    widths = [None] * (2 if operation in BINARY | {SUM} else 1)
    if rule["rounding"] == "function":
        widths = [bits for _, bits, _ in numerics["functions"][rule["function"]]["arguments"]]
    if len(reads) != len(widths):
        raise ValueError(f"{name}: {operation} takes {len(widths)} operands, not {len(reads)}")
    lanes = [isinstance(x, dict) for x in reads]
    if lanes != sorted(lanes, reverse=True) or any(
            type(x) is int and bits and not 0 <= x < 1 << bits for x, bits in zip(reads, widths, strict=True)):
        raise ValueError(f"{name}: {operation} reads its lanes first, then a parameter that fits")


def whole_tile(mapping: dict) -> bool:
    """Only a bound row count lets a lane mapping consume a partial tile."""
    return mapping.get("implementation") == "composite" or set(mapping.get("instruction", {})) == {"id"}


def validate_elementwise(design, instructions):
    semantics = design.numerics.get("elementwise", {})
    mappings = design.software.get("elementwise_mappings", {})
    if not isinstance(semantics, dict) or not isinstance(mappings, dict):
        raise ValueError("elementwise semantics and mappings must be dictionaries")
    formats = design.numerics["formats"]
    for name, row in semantics.items():
        fields = {"format", "rounding", "operations"}
        table, function = (isinstance(row, dict) and row.get("rounding") == kind for kind in ("table", "function"))
        if table:
            fields.add("sha256")
            if "sign_insensitive" in row:
                if type(row["sign_insensitive"]) is not bool:
                    raise ValueError("expected a boolean sign-insensitive declaration")
                fields.add("sign_insensitive")
        elif function:
            fields |= {"function", "output"} | {"reduction"} & row.keys()
        elif isinstance(row, dict):
            fields |= {"nan"} & row.keys()
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(row, dict) or set(row) != fields):
            raise ValueError("invalid elementwise numerical semantics")
        fmt = formats.get(row["format"], {}) if isinstance(row["format"], str) else {}
        operations = row["operations"]
        if operations in ([SUM], [MAX_POOL]):
            if fmt.get("kind") != "signed_integer" or row["rounding"] != "exact":
                raise ValueError(f"{name}: {operations[0]} is exact on signed integers")
            continue
        # Only a tile transpose reads E4M3 codes, and only a lane function signed cells. Every other row reads BF16 lanes.
        lanes = [floating("fp8.e4m3.raw", 8) if operations == ["transpose_e4m3"] else floating("bf16.raw", 16)]
        if (fmt not in [*lanes, *[signed(32)] * function]
                or not isinstance(operations, list) or not operations
                or any(not isinstance(op, str) for op in operations)
                or len(set(operations)) != len(operations)
                or not (table or function or _rounds(row))):
            raise ValueError(f"{name}: expected supported BF16 lane operations, rounding, and NaN word")
        if (table or function) and (len(operations) != 1 or not table_operation(operations[0])):
            raise ValueError(f"{name}: expected one distinct unary table operation or lane function")
        if table and not is_sha256(row["sha256"]):
            raise ValueError(f"{name}: invalid unary reference digest")
        elif function:
            _check_function(design, name, row)

    for name, instruction in instructions.items():
        for form in instruction.get("payloads", [instruction]):
            for case in form.get("cases", ()):
                if "numerical" in case:
                    _check_operands(design.numerics, name, case)

    for name, mapping in mappings.items():
        if isinstance(mapping, dict) and semantics.get(mapping.get("semantics"), {}).get("operations") in ([SUM], [MAX_POOL]):
            storage = formats.get(design.software["memories"].get(mapping.get("storage"), {}).get("format"), {})
            if (set(mapping) != {"semantics", "storage"} or name in design.software["mappings"]
                    or storage.get("kind") != "signed_integer"
                    or storage["bits"] < formats[semantics[mapping["semantics"]]["format"]]["bits"] + 2):
                raise ValueError(f"{name}: a sum or a pool needs a memory that holds exact signed sums")
            continue
        composite = isinstance(mapping, dict) and mapping.get("implementation") == "composite"
        fields = {"semantics", "columns", "max_rows", "implementation" if composite else "instruction"}
        if (not isinstance(name, str) or not name.isidentifier() or name in design.software["mappings"]
                or not isinstance(mapping, dict) or set(mapping) != fields):
            raise ValueError(f"{name}: invalid elementwise mapping fields or name")
        if (not isinstance(mapping["semantics"], str) or mapping["semantics"] not in semantics
                or any(type(mapping[key]) is not int or mapping[key] <= 0 for key in ("columns", "max_rows"))):
            raise ValueError(f"{name}: an elementwise mapping requires semantics and positive row limits")
        arithmetic = semantics[mapping["semantics"]]
        operations = arithmetic["operations"]
        if set(operations) & ROWS and mapping["columns"] & (mapping["columns"] - 1):
            raise ValueError(f"{name}: row broadcast requires a power-of-two width")
        if composite:
            if arithmetic["rounding"] != "function" or len(operations) != 1:
                raise ValueError(f"{name}: composite lanes require a single numerical function")
            continue
        binding = mapping["instruction"]
        if (arithmetic["rounding"] in ("table", "function") or set(operations) <= UNARY
                or isinstance(binding, dict) and set(binding) == {"id"}):
            if (len(operations) != 1 or not isinstance(binding, dict) or set(binding) != {"id"}
                    or not isinstance(binding["id"], str) or binding["id"] not in instructions):
                raise ValueError(f"{name}: a direct lane mapping requires one operation and one explicit instruction")
            refuse(forbidden(design), [binding["id"]], f"elementwise mapping {name}")
            instruction = instructions[binding["id"]]
            forms = instruction.get("payloads", [instruction])
            cases = forms[0].get("cases", ()) if len(forms) == 1 else ()
            if len(cases) != 1 or cases[0]["when"]:
                raise ValueError(f"{name}: a direct mapping needs one unconditional equation")
            rule = cases[0].get("numerical", {})
            if rule.get("rule") != mapping["semantics"] or rule.keys() - {"rule", "vertical_input", "vertical_output"}:
                raise ValueError(f"{name}: direct mapping disagrees with {binding['id']} arithmetic")
        else:
            if set(operations) - PREDICATES.keys():
                raise ValueError(f"{name}: cannot mix unary and scalar-immediate operations")
            if "nan" in arithmetic:
                raise ValueError(f"{name}: scalar-immediate instructions declare no NaN word")
            _validate_instruction(name, mapping["instruction"], instructions, arithmetic,
                                  mapping["max_rows"], forbidden(design))


def validate_moves(design, instructions):
    """A move mapping names its element formats, the tile that it writes, and the instructions that move elements."""
    mappings = design.software.get("move_mappings", {})
    if not isinstance(mappings, dict):
        raise ValueError("move mappings must be a dictionary")
    taken = design.software["mappings"].keys() | design.software.get("elementwise_mappings", {}).keys()
    for name, row in mappings.items():
        if (not isinstance(name, str) or not name.isidentifier() or name in taken
                or not isinstance(row, dict) or set(row) != {"formats", "tile", "instructions"}):
            raise ValueError(f"{name}: invalid move mapping fields or name")
        for key, known in (("formats", design.numerics["formats"]), ("instructions", instructions)):
            if (not isinstance(row[key], list) or not row[key] or len(set(map(str, row[key]))) != len(row[key])
                    or any(not isinstance(item, str) or item not in known for item in row[key])):
                raise ValueError(f"{name}: a move mapping names distinct declared {key}")
        if (not isinstance(row["tile"], list) or len(row["tile"]) != 2
                or any(type(size) is not int or size <= 0 for size in row["tile"])):
            raise ValueError(f"{name}: a move mapping requires two positive tile sizes")
        refuse(forbidden(design), row["instructions"], f"move mapping {name}")


def _validate_instruction(name, binding, instructions, arithmetic, max_rows, policy):
    operations = arithmetic["operations"]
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
    cases = selector_cases(form.get("cases", []), binding["selector"])
    for operation, code in opcodes.items():
        case = cases.get(code, {})
        reads = case.get("reads", ())
        if (len(reads) != 2 or not isinstance(reads[0], dict) or reads[1] != ["this", binding["immediate"]]
                or reads[0]["rows"] != ["this", row_binding[1]] or reads[0]["format"] != arithmetic["format"]
                or case.get("numerical") != {"operations": [operation], "rounding": arithmetic["rounding"]}):
            raise ValueError(f"{name}: elementwise selector or immediate disagrees with the declared ISA")
    refuse(policy, [binding["id"]], f"elementwise mapping {name}")


def whole_tensors_only(design) -> bool:
    """Whether the design has elementwise mappings, and all compute sums or pools of whole tensors."""
    declared = design.software.get("elementwise_mappings") or {}
    return bool(declared) and all(
        design.numerics["elementwise"][row["semantics"]]["operations"] in ([SUM], [MAX_POOL]) for row in declared.values())
def validate_row_programs(design, instructions):
    """Stages name an ISA instruction and read inputs, earlier results, or literal lane words."""
    programs = design.software.get("row_programs", {})
    if not isinstance(programs, dict):
        raise ValueError("expected named row programs")
    for name, program in programs.items():
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(program, dict) or set(program) != {"inputs", "stages"}):
            raise ValueError("invalid row program")
        validate_row_program(design, program["inputs"], program["stages"], instructions, f"row program {name}")


def validate_row_program(design, inputs, stages, instructions, name="row program"):
    """Check one program, declared by the design or generated from it."""
    if (not isinstance(inputs, list) or not inputs
            or any(not isinstance(v, str) or not v.isidentifier() for v in inputs)
            or len(set(inputs)) != len(inputs) or not isinstance(stages, list) or not stages):
        raise ValueError(f"{name}: invalid row inputs or stages")
    values = set(inputs)
    for stage in stages:
        if (not isinstance(stage, list) or len(stage) not in (3, 4)
                or not isinstance(stage[0], str) or not stage[0].isidentifier() or stage[0] in values
                or not isinstance(stage[1], str) or stage[1] not in instructions
                or not all(v in values if isinstance(v, str) else type(v) is int and 0 <= v <= 65535
                           for v in stage[2:])):
            raise ValueError(f"{name}: invalid row stage or undefined operand")
        values.add(stage[0])
    refuse(forbidden(design), [stage[1] for stage in stages], name)
