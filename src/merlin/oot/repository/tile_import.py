"""Import a straight-line function of bound tiles into the generated tile dialect."""

from io import StringIO

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter

from merlin.common.digest import is_sha256
from merlin.common.xdsl_parse import parse_module

TILE = "merlin_iface.tile"
REUSE = "merlin_iface.tile_reuse"
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")


def _check_residency(requests, operations, mappings, target, resident_weights):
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
        if (not is_sha256(key) or key in seen or row["unit"].data != target
                or not 0 <= producer < consumer < len(operations)
                or mappings[producer] != mapping or mappings[consumer] != mapping):
            raise ValueError("tile reuse does not identify a supported residency edge")
        before, after = operations[producer], operations[consumer]
        if row["kind"].data != "retain_weight":
            raise ValueError("unsupported tile reuse kind")
        weight = after.operands[1]
        if (mapping not in resident_weights or mapping in mappings[producer + 1:consumer]
                or before.operands[1] is not weight
                or any(use.operation not in operations or use.index != 1 for use in weight.uses)):
            raise ValueError("tile reuse requires the same SSA value used exclusively as a tile weight")
        seen.add(key)


def import_tiles(text: str, *, tile, target, design_sha256, contracts, resident_weights) -> str:
    """Check the pinned tile signatures and preserve computation order and residency metadata."""
    from xdsl.dialects import arith, math, scf, tensor
    from xdsl.dialects.linalg import Linalg

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    ctx = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, func.Func, arith.Arith, math.Math, scf.Scf, tensor.Tensor, Linalg, tile):
        ctx.load_dialect(dialect)
    module = parse_module(ctx, text)
    module.verify()
    placed = outlined.UNITS in module.attributes
    units = module.attributes.get(outlined.UNITS if placed else "merlin_iface.units")
    entry = ir.entry_function(module)
    program = entry.sym_name if placed else module.attributes.get("merlin_iface.program")
    if (not isinstance(program, builtin.StringAttr) or not program.data or not isinstance(units, builtin.DictionaryAttr)
            or units.data != {target: builtin.StringAttr(design_sha256)}):
        raise ValueError("the interface module must identify the program and the generated design")
    functions = list(module.body.block.ops)
    if (not placed and len(functions) != 1) or len(entry.body.blocks) != 1:
        raise ValueError("tile import requires exactly one single-block function")
    block = entry.body.block
    if not isinstance(block.last_op, func.ReturnOp):
        raise ValueError("tile import requires func.return")
    operations = list(block.ops)[:-1]
    mappings = []
    placed_calls = {}
    if placed:
        outlined.verify(module)
        placed_calls = {row.call: row for row in outlined.dispatches(module)}
    for op in operations:
        attrs = op.attributes
        if placed:
            dispatch = placed_calls.get(op)
            if dispatch is None:
                raise ValueError("tile import requires a straight-line region of placed calls")
            attrs = dispatch.attributes
        if ((not placed and (not isinstance(op, builtin.UnregisteredOp) or op.op_name.data != TILE))
                or op.regions or op.successors or len(op.operands) != 2 or len(op.results) != 1):
            raise ValueError(f"tile import only supports {TILE} computations")
        pins = [attrs.get(key) for key in PINS]
        if not all(isinstance(pin, builtin.StringAttr) for pin in pins):
            raise ValueError("bound tiles require typed design and mapping pins")
        unit, mapping, design, contract = (pin.data for pin in pins)
        if unit != target or design != design_sha256 or mapping not in contracts or contract != contracts[mapping]:
            raise ValueError("tile mapping, unit or contract digest differs from the generated design")
        mappings.append(mapping)
    if not operations:
        raise ValueError("tile import requires at least one bound tile")
    requests = module.attributes.get(outlined.REUSE if placed else REUSE)
    _check_residency(requests, operations, mappings, target, resident_weights)
    for op, mapping in zip(operations, mappings, strict=True):
        replacement = ctx.get_op(f"{tile.name}.{mapping}").create(
            operands=op.operands, result_types=[op.results[0].type]
        )
        Rewriter.replace_op(op, replacement)
    if placed:
        outlined.erase_functions(placed_calls.values())
        module.attributes.pop(outlined.REUSE, None)
        if requests is not None:
            module.attributes[outlined.REUSE] = requests
    module.verify()
    stream = StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue() + "\n"
