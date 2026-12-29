"""Import a bound, straight-line Merlin interface function into the generated tile dialect."""

from io import StringIO

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.printer import Printer
from xdsl.rewriter import Rewriter

from merlin.common.xdsl_parse import DenseFloatParser
from merlin.common.digest import is_sha256

TILE = "merlin_iface.tile"
DISPATCH = "merlin_iface.dispatch"
REUSE = "merlin_iface.tile_reuse"
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")


def _placed_raw_product(dispatch, mappings):
    from merlin.compiler.interface.structured import FloatProduct, Product

    mapping = dispatch.mapping
    if (dispatch.schedule or dispatch.retained_operand or mapping not in mappings
            or dispatch.is_elementwise or dispatch.is_region):
        raise ValueError("tile import requires one raw placed product")
    products = dispatch.projections()
    if len(products) != 1 or products[0] not in (Product((0, 1), None, False), FloatProduct((0, 1), None, False)):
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


def _raw_dispatch(op, target, mappings):
    """Recognize a single, unscaled product with operand and result order intact."""
    mapping = op.attributes.get("mapping")
    if (not isinstance(mapping, builtin.StringAttr) or mapping.data not in mappings
            or op.attributes.get("unit") != builtin.StringAttr(target)
            or op.successors or len(op.operands) != 2 or len(op.results) != 1
            or len(op.regions) != 1 or len(op.regions[0].blocks) != 1
            or not isinstance(op.attributes.get("resident"), builtin.DenseArrayBase)
            or not isinstance(op.attributes.get("resident_results"), builtin.DenseArrayBase)
            or not set(op.attributes["resident"].get_values()) <= {0, 1}
            or tuple(op.attributes["resident_results"].get_values())):
        raise ValueError("virtual import requires one raw dispatch with no retained result")
    block = op.regions[0].block
    if (len(block.args) != 2 or [arg.type for arg in block.args] != [value.type for value in op.operands]
            or len(block.ops) != 3):
        raise ValueError("virtual import requires a single raw product")
    product, commit, end = block.ops
    if (any(not isinstance(inner, builtin.UnregisteredOp) or inner.regions or inner.successors for inner in block.ops)
            or [inner.op_name.data for inner in block.ops] != ["merlin_iface.matmul", "merlin_iface.commit", "merlin_iface.yield"]
            or tuple(product.operands) != tuple(block.args) or len(product.results) != 1
            or tuple(commit.operands) != tuple(product.results) or len(commit.results) != 1
            or commit.attributes.get("epilogue") != builtin.ArrayAttr([]) or "scale" in commit.attributes
            or tuple(end.operands) != tuple(commit.results) or end.results
            or commit.results[0].type != product.results[0].type or op.results[0].type != commit.results[0].type):
        raise ValueError("virtual import requires a raw product, raw commit and its only result")
    return mapping.data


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
            if attrs.get("kind") != builtin.StringAttr("tile"):
                mappings.append(_placed_raw_product(dispatch, raw_dispatch_mappings))
                continue
        if isinstance(op, builtin.UnregisteredOp) and op.op_name.data == DISPATCH:
            mappings.append(_raw_dispatch(op, target, raw_dispatch_mappings))
            continue
        if ((not placed and (not isinstance(op, builtin.UnregisteredOp) or op.op_name.data != TILE))
                or op.regions or op.successors or len(op.operands) not in (2, 3) or len(op.results) != 1):
            raise ValueError(f"tile import only supports {TILE} computations")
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
    requests = module.attributes.get(outlined.REUSE if placed else REUSE)
    _check_residency(requests, operations, mappings, target, resident_weights, seeded_mappings)
    for op, mapping in zip(operations, mappings, strict=True):
        replacement = ctx.get_op(f"{tile.name}.{mapping}").create(
            operands=op.operands, result_types=[op.results[0].type]
        )
        Rewriter.replace_op(op, replacement)
    for function in dict.fromkeys(row.function for row in placed_calls.values()):
        Rewriter.erase_op(function)
    if placed:
        module.attributes.pop(outlined.REUSE, None)
        if requests is not None:
            module.attributes[outlined.REUSE] = requests
    module.verify()
    stream = StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue() + "\n"
