"""Import a bound, straight-line Merlin interface function into the generated tile dialect."""

from io import StringIO
import re

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter

TILE = "merlin_iface.tile"
REUSE = "merlin_iface.tile_reuse"
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")


def _check_residency(module, operations, mappings, target, resident_weights, seeded_mappings):
    requests = module.attributes.get(REUSE)
    if requests is None:
        return
    if not isinstance(requests, builtin.ArrayAttr):
        raise ValueError("tile reuse must be an array of residency requests")
    seen = set()
    for request in requests:
        if (not isinstance(request, builtin.DictionaryAttr)
                or set(request.data) != {"id", "kind", "producer", "consumer", "unit", "mapping"}):
            raise ValueError("malformed tile reuse request")
        row = request.data
        if (any(not isinstance(row[key], builtin.StringAttr) for key in ("id", "kind", "unit", "mapping"))
                or any(not isinstance(row[key], builtin.IntegerAttr) for key in ("producer", "consumer"))):
            raise ValueError("malformed tile reuse request")
        key = row["id"].data
        producer, consumer = (row[field].value.data for field in ("producer", "consumer"))
        mapping = row["mapping"].data
        if (not re.fullmatch(r"[0-9a-f]{64}", key) or key in seen or row["unit"].data != target
                or not 0 <= producer < consumer < len(operations)
                or mappings[producer] != mapping or mappings[consumer] != mapping):
            raise ValueError("tile reuse does not identify a supported residency edge")
        before, after = operations[producer], operations[consumer]
        kind = row["kind"].data
        if kind == "retain_weight":
            weight = after.operands[1]
            if (mapping not in resident_weights or mapping in mappings[producer + 1:consumer]
                    or before.operands[1] is not weight
                    or any(use.operation not in operations or use.index != 1 for use in weight.uses)):
                raise ValueError("tile reuse requires the same SSA value used exclusively as a tile weight")
        elif kind == "retain_rounded_partial":
            if (mapping not in seeded_mappings or len(after.operands) != 3
                    or after.operands[2] is not before.results[0] or not before.results[0].has_one_use()):
                raise ValueError("tile continuation requires the producer's single-use rounded partial")
        else:
            raise ValueError("unsupported tile reuse kind")
        seen.add(key)


def import_tiles(text: str, *, tile, target, design_sha256, contracts, resident_weights, seeded_mappings=()) -> str:
    """Check the pinned tile signatures and preserve computation order and residency metadata."""
    ctx = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, func.Func, tile):
        ctx.load_dialect(dialect)
    module = Parser(ctx, text).parse_module()
    module.verify()
    units = module.attributes.get("merlin_iface.units")
    program = module.attributes.get("merlin_iface.program")
    if (not isinstance(program, builtin.StringAttr) or not program.data or not isinstance(units, builtin.DictionaryAttr)
            or units.data != {target: builtin.StringAttr(design_sha256)}):
        raise ValueError("the interface module must identify the program and the generated design")
    functions = list(module.body.block.ops)
    if len(functions) != 1 or not isinstance(functions[0], func.FuncOp) or len(functions[0].body.blocks) != 1:
        raise ValueError("tile import requires exactly one single-block function")
    block = functions[0].body.block
    if not isinstance(block.last_op, func.ReturnOp):
        raise ValueError("tile import requires func.return")
    operations = list(block.ops)[:-1]
    mappings = []
    for op in operations:
        if (not isinstance(op, builtin.UnregisteredOp) or op.op_name.data != TILE
                or op.regions or op.successors or len(op.operands) not in (2, 3) or len(op.results) != 1):
            raise ValueError(f"tile import only supports {TILE} computations")
        pins = [op.attributes.get(key) for key in PINS]
        if not all(isinstance(pin, builtin.StringAttr) for pin in pins):
            raise ValueError("bound tiles require typed design and mapping pins")
        unit, mapping, design, contract = (pin.data for pin in pins)
        if unit != target or design != design_sha256 or mapping not in contracts or contract != contracts[mapping]:
            raise ValueError("tile mapping, unit or contract digest differs from the generated design")
        if len(op.operands) == 3 and mapping not in seeded_mappings:
            raise ValueError("a seed operand requires a contract with rounded-partial continuation")
        mappings.append(mapping)
    if not operations:
        raise ValueError("tile import requires at least one bound tile")
    _check_residency(module, operations, mappings, target, resident_weights, seeded_mappings)
    for op, mapping in zip(operations, mappings, strict=True):
        replacement = ctx.get_op(f"{tile.name}.{mapping}").create(
            operands=op.operands, result_types=[op.results[0].type]
        )
        Rewriter.replace_op(op, replacement)
    module.verify()
    stream = StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue() + "\n"
