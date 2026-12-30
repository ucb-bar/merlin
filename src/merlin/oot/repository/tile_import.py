"""Import a bound, straight-line placed program into the generated tile dialect."""

from io import StringIO

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter

from merlin.common.xdsl_parse import DenseFloatParser
from merlin.common.digest import is_sha256

PINS = ("unit", "mapping", "design_sha256", "contract_sha256")


def _placed_raw_product(dispatch, mappings):
    mapping = dispatch.mapping
    if (dispatch.schedule or dispatch.retained_operand or mapping not in mappings
            or dispatch.is_elementwise or dispatch.is_region):
        raise ValueError("tile import requires one raw placed product")
    products = dispatch.projections()
    if (len(products) != 1 or products[0].operands != (0, 1) or products[0].scale is not None
            or products[0].bias is not None or products[0].relu):
        raise ValueError("tile import requires a raw product in ABI order")
    return mapping


def import_program_tiles(program, tile, raw_dispatch_mappings, symbols):
    """Project verified raw dispatches into target IR, one function per host call site."""
    from merlin.common.placed_ir import UNITS
    from merlin.compiler.frontend import ir

    if program.schedule.record()["residency_requests"]:
        raise ValueError("independent device functions cannot carry cross-call residency")
    routines = []
    operations = {op.name: op for op in tile.operations}
    for dispatch, symbol in zip(program.dispatches, symbols, strict=True):
        if dispatch.is_tile or any(dispatch.attributes["resident_results"].get_values()):
            raise ValueError("independent device functions require a raw placed product")
        mapping = _placed_raw_product(dispatch, raw_dispatch_mappings)
        signature = dispatch.function.function_type
        block = Block(arg_types=signature.inputs)
        target_operation = operations.get(f"{tile.name}.{mapping}")
        if target_operation is None:
            raise ValueError(f"no target tile operation for mapping {mapping!r}")
        op = target_operation.create(operands=block.args, result_types=signature.outputs)
        block.add_ops((op, func.ReturnOp(*op.results)))
        routines.append(func.FuncOp(symbol, signature, Region(block)))
    if not routines:
        raise ValueError("device projection requires at least one placed computation")
    module = builtin.ModuleOp(routines, {UNITS: program.module.attributes[UNITS]})
    module.verify()
    return ir.print_generic(module)


def _check_residency(requests, operations, mappings, target, resident_weights, seeded_mappings):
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


def import_tiles(text: str, *, tile, target, design_sha256, contracts, resident_weights, seeded_mappings=(),
                 raw_dispatch_mappings=()) -> str:
    """Check the pinned tile signatures and preserve computation order and residency metadata."""
    from xdsl.dialects import arith, math, scf, tensor
    from xdsl.dialects.linalg import Linalg

    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    ctx = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, func.Func, arith.Arith, math.Math, scf.Scf, tensor.Tensor, Linalg, tile):
        ctx.load_dialect(dialect)
    module = DenseFloatParser(ctx, text).parse_module()
    module.verify()
    units = module.attributes.get(outlined.UNITS)
    entry = ir.entry_function(module)
    if not isinstance(units, builtin.DictionaryAttr) or units.data != {target: builtin.StringAttr(design_sha256)}:
        raise ValueError("the placed module must identify the generated design")
    if len(entry.body.blocks) != 1:
        raise ValueError("tile import requires exactly one single-block function")
    block = entry.body.block
    if not isinstance(block.last_op, func.ReturnOp):
        raise ValueError("tile import requires func.return")
    operations = list(block.ops)[:-1]
    mappings = []
    outlined.verify(module)
    placed_calls = {row.call: row for row in outlined.dispatches(module)}
    for op in operations:
        dispatch = placed_calls.get(op)
        if dispatch is None:
            raise ValueError("tile import requires a straight-line region of placed calls")
        attrs = dispatch.attributes
        if not dispatch.is_tile:
            mappings.append(_placed_raw_product(dispatch, raw_dispatch_mappings))
            continue
        if len(op.operands) not in (2, 3) or len(op.results) != 1:
            raise ValueError("a bound tile has two operands, an optional seed and one result")
        pins = [attrs.get(key) for key in PINS]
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
    requests = module.attributes.get(outlined.REUSE)
    _check_residency(requests, operations, mappings, target, resident_weights, seeded_mappings)
    for op, mapping in zip(operations, mappings, strict=True):
        replacement = ctx.get_op(f"{tile.name}.{mapping}").create(
            operands=op.operands, result_types=[op.results[0].type]
        )
        Rewriter.replace_op(op, replacement)
    for function in dict.fromkeys(row.function for row in placed_calls.values()):
        Rewriter.erase_op(function)
    module.verify()
    stream = StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue() + "\n"
