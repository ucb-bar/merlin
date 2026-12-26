"""Bounded MemRef DMA ownership checking and an eager host realization."""

from dataclasses import asdict, dataclass
from math import prod

from xdsl.dialects import arith, builtin, func, memref, scf
from xdsl.ir import Block, Dialect, OpResult, SSAValue
from xdsl.utils.exceptions import VerifyException
from xdsl.rewriter import Rewriter

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir

# Native generic MemRef has rank-implied segments. xDSL's DMA start expects an
# explicit segment attribute, so decode these two native operations by type/rank.
_NATIVE_ONLY = {"memref.dma_start", "memref.dma_wait", "memref.load"}
_NATIVE_MEMREF = Dialect("memref", [op for op in memref.MemRef.operations if op.name not in _NATIVE_ONLY],
                         list(memref.MemRef.attributes))
_INDEX = builtin.IndexType()
_INDEX_OPS = (arith.ConstantOp, arith.AddiOp, arith.SubiOp, arith.MuliOp, arith.RemSIOp,
              arith.RemUIOp, arith.DivUIOp, arith.CmpiOp, arith.SelectOp)


@dataclass(frozen=True)
class Span:
    buffer: int
    first_byte: int
    end_byte: int

    def overlaps(self, other):
        return self.buffer == other.buffer and self.first_byte < other.end_byte and other.first_byte < self.end_byte


@dataclass(frozen=True)
class Transfer:
    source: Span
    destination: Span
    tag: Span
    elements: int


@dataclass(frozen=True)
class Scalar:
    operation: str
    result: SSAValue | None
    operands: tuple[SSAValue, ...] = ()
    span: Span | None = None
    literal: int | None = None


@dataclass(frozen=True)
class Execution:
    proof: dict
    steps: tuple[dict | Scalar, ...]


def parse_native_dma(text):
    """Read MLIR's generic operation form using typed built-in dialects."""
    module = ir.parse(text, dialects=(_NATIVE_MEMREF,))
    for op in tuple(module.walk()):
        if ir.op_name(op) != "memref.load":
            continue
        # Native MemRef emits an explicit false invariant property. The
        # pinned xDSL predates that property; preserve ordinary load semantics.
        properties = {name: value for name, value in op.properties.items() if name != "invariant"}
        invariant = op.properties.get("invariant")
        if invariant is not None and invariant != builtin.IntegerAttr.from_bool(False):
            raise ValueError("invariant loads require a separately verified memory contract")
        if (op.regions or not op.operands or len(op.results) != 1
                or not isinstance(op.operands[0].type, builtin.MemRefType)
                or set(properties) - {"nontemporal"} or op.attributes.keys() - {"op_name__"}):
            raise ValueError("unsupported native MemRef load properties")
        load = memref.LoadOp.get(op.operands[0], op.operands[1:])
        if load.result_types != op.result_types:
            raise ValueError("native MemRef load result disagrees with its element type")
        load.properties.update(properties)
        Rewriter.replace_op(op, load)
    return module


def _shape(value):
    kind = value.type
    if not isinstance(kind, builtin.MemRefType) or not isinstance(kind.layout, builtin.NoneAttr):
        raise ValueError("DMA requires static, identity-layout memrefs")
    shape = kind.get_shape()
    if not shape or any(extent <= 0 for extent in shape) or not isinstance(kind.element_type, builtin.FixedBitwidthType):
        raise ValueError("DMA requires positive static dimensions and fixed-width elements")
    bits = kind.element_type.bitwidth
    if bits < 8 or bits % 8:
        raise ValueError("DMA memrefs require whole-byte elements")
    if prod(shape) * (bits // 8) >= 1 << 63:
        raise ValueError("DMA memref exceeds the signed 64-bit address range")
    if not isinstance(kind.memory_space, (builtin.IntegerAttr, builtin.NoneAttr)):
        raise ValueError("DMA requires integer memory spaces")
    return shape, bits // 8


def _space(value):
    attr = value.type.memory_space
    return 0 if isinstance(attr, builtin.NoneAttr) else attr.value.data


def _dma_operands(op):
    operands = tuple(op.operands)
    index = 0

    def buffer():
        nonlocal index
        if index >= len(operands):
            raise ValueError("missing DMA buffer operand")
        value = operands[index]
        rank = len(_shape(value)[0])
        end = index + rank + 1
        indices = operands[index + 1:end]
        if len(indices) != rank or any(v.type != _INDEX for v in indices):
            raise ValueError("DMA buffer indices disagree with its native memref rank")
        index = end
        return value, indices

    source = destination = None
    start = ir.op_name(op) == "memref.dma_start"
    if start:
        source, destination = buffer(), buffer()
    else:
        tag = buffer()
    if index >= len(operands) or operands[index].type != _INDEX:
        raise ValueError("DMA needs an index-typed element count")
    count = operands[index]
    index += 1
    if start:
        tag = buffer()
        if source[0].type.element_type != destination[0].type.element_type:
            raise ValueError("DMA source and destination element types differ")
        if _space(source[0]) == _space(destination[0]):
            raise ValueError("DMA source and destination must have different memory spaces")
    if index != len(operands):
        raise ValueError("strided DMA requires a separate transfer contract")
    if tag[0].type.element_type != builtin.i32:
        raise ValueError("DMA tag storage must have i32 elements")
    return source, destination, tag, count


def _index_value(op, values):
    def value(operand):
        try:
            return values[operand]
        except KeyError:
            raise ValueError("DMA address depends on a non-static value") from None

    if isinstance(op, arith.ConstantOp):
        if not isinstance(op.value, builtin.IntegerAttr):
            raise ValueError("DMA address requires a constant index")
        result = op.value.value.data
    elif isinstance(op, arith.SelectOp):
        return value(op.operands[1] if value(op.operands[0]) else op.operands[2])
    else:
        left, right = map(value, op.operands)
        match op:
            case arith.AddiOp():
                result = left + right
            case arith.SubiOp():
                result = left - right
            case arith.MuliOp():
                result = left * right
            case arith.RemSIOp():
                if not right or (left, right) == (-(1 << 63), -1):
                    raise ValueError("undefined signed remainder in DMA address")
                result = abs(left) % abs(right) * (-1 if left < 0 else 1)
            case arith.RemUIOp():
                if left < 0 or right <= 0:
                    raise ValueError("DMA unsigned remainder requires nonnegative operands and a positive divisor")
                result = left % right
            case arith.DivUIOp():
                if left < 0 or right <= 0:
                    raise ValueError("DMA unsigned division requires nonnegative operands and a positive divisor")
                result = left // right
            case arith.CmpiOp():
                predicate = op.predicate.value.data
                if predicate not in range(6):
                    raise ValueError("DMA address supports signed comparisons only")
                return (left == right, left != right, left < right, left <= right, left > right, left >= right)[predicate]
            case _:
                raise ValueError("unsupported DMA index expression")
    overflow = op.properties.get("overflowFlags")
    if overflow is not None and arith.IntegerOverflowFlag.NUW in overflow.data:
        modulus = 1 << 64
        unsigned_left, unsigned_right = left % modulus, right % modulus
        if isinstance(op, arith.AddiOp):
            unsigned = unsigned_left + unsigned_right
        elif isinstance(op, arith.SubiOp):
            unsigned = unsigned_left - unsigned_right
        else:
            unsigned = unsigned_left * unsigned_right
        if not 0 <= unsigned < modulus:
            raise ValueError("DMA address violates its unsigned no-wrap flag")
    if not -(1 << 63) <= result < 1 << 63:
        raise ValueError("DMA index arithmetic exceeds signed 64-bit bounds")
    return result


def _dominates(value, operation):
    owner = value.owner
    block = owner.parent if isinstance(value, OpResult) else owner
    use = operation
    while use is not None and use.parent is not block:
        use = use.parent_op()
    return use is not None and (not isinstance(value, OpResult) or owner.is_before_in_block(use))


def _verify(module, *, external_buffers_disjoint=False, max_operations=100_000,
            record_accesses=False, execution=False, opaque=False):
    """Check bounded dynamic instances, byte ranges and tag transitions.

    ``opaque`` admits operations of other dialects. Each is assumed to read and write all of every
    buffer it names and to touch no other, so it may not name one an outstanding transfer uses.
    """
    if type(max_operations) is not int or not 1 <= max_operations <= 1_000_000:
        raise ValueError("DMA requires an operation budget in [1, 1000000]")
    try:
        module.verify()
    except VerifyException as error:
        raise ValueError("invalid SCF/MemRef IR") from error
    if module.attributes:
        raise ValueError("DMA requires the explicit 64-bit host data layout")
    functions = tuple(module.body.block.ops)
    if (len(functions) != 1 or not isinstance(entry := functions[0], func.FuncOp)
            or len(entry.body.blocks) != 1 or entry.function_type.outputs):
        raise ValueError("DMA expects one defined, single-block void function")
    if len(entry.args) > 1 and external_buffers_disjoint is not True:
        raise ValueError("DMA requires disjoint caller buffers")
    allocations = [op for op in entry.walk() if isinstance(op, memref.AllocOp)]
    if any(op.parent is not entry.body.block or op.operands for op in allocations):
        raise ValueError("DMA requires fixed allocations in the entry block")
    bases = {v: i for i, v in enumerate((*entry.args, *(op.memref for op in allocations)))}
    shapes = {v: _shape(v) for v in bases}
    tags = set()
    sites = {}
    allowed = (*_INDEX_OPS, func.FuncOp, func.ReturnOp, scf.ForOp, scf.YieldOp,
               memref.AllocOp, memref.DeallocOp, memref.LoadOp, memref.StoreOp)
    for op in entry.walk():
        for operand in op.operands:
            # This closed SSA subset has one block per region. Checking its
            # dominance also protects direct API callers with constructed IR.
            if not _dominates(operand, op):
                raise ValueError("DMA operand does not dominate its use")
        match ir.op_name(op):
            case "memref.dma_start" | "memref.dma_wait":
                if op.regions or op.results or op.successors or op.properties or op.attributes.keys() - {"op_name__"}:
                    raise ValueError("DMA requires native result-free effect operations with no extra metadata")
                args = _dma_operands(op)
                tag = args[2][0]
                if tag not in bases or tag in entry.args:
                    raise ValueError("DMA tag must be owned by an entry-local allocation")
                tags.add(tag)
                sites[op] = args
            case _ if opaque and not isinstance(op, allowed) and not op.regions and not op.successors:
                pass
            case _ if not isinstance(op, allowed):
                raise ValueError(f"{ir.op_name(op)} is outside the closed DMA effect model")
            case _:
                pass
    if not any(args[0] is not None for args in sites.values()):
        raise ValueError("expected at least one statically checkable contiguous DMA start")
    for tag in tags:
        for use in tag.uses:
            if isinstance(use.operation, memref.DeallocOp):
                continue
            source, destination, _, _ = sites.get(use.operation, (None, None, None, None))
            if use.operation not in sites or any(ref is not None and ref[0] is tag for ref in (source, destination)):
                raise ValueError("DMA tag storage cannot be accessed as data")
    active = set(entry.args)
    caller_buffers = {bases[value] for value in active}
    initialized: dict[int, list[tuple[int, int]]] = {}
    pending = {}
    events = []
    accesses = []
    steps = []
    peak = operations = hazard_tests = initialization_checks = loads = stores = 0

    def region(value, indices, elements):
        if value not in active:
            raise ValueError("access requires a live owned allocation or an original nonaliasing argument")
        shape, size = shapes[value]
        offset = 0
        for index, extent in zip(indices, shape, strict=True):
            if type(index) is not int or not 0 <= index < extent:
                raise ValueError("DMA or scalar index escapes its memref")
            offset = offset * extent + index
        if type(elements) is not int or elements <= 0 or offset + elements > prod(shape):
            raise ValueError("DMA span exceeds the allocated contiguous range")
        return Span(bases[value], offset * size, (offset + elements) * size)

    def budget():
        if operations + hazard_tests + initialization_checks > max_operations:
            raise ValueError("DMA ownership verification exceeded its operation budget")

    def check_initialized(span):
        nonlocal initialization_checks
        if span.buffer in caller_buffers:
            return
        for first, end in initialized.get(span.buffer, ()):
            initialization_checks += 1
            budget()
            if first <= span.first_byte and span.end_byte <= end:
                return
            if first > span.first_byte:
                break
        raise ValueError("read from a private DMA buffer before the full range is initialized")

    def mark_initialized(span):
        nonlocal initialization_checks
        if span.buffer in caller_buffers:
            return
        first, end = span.first_byte, span.end_byte
        merged = []
        ranges = initialized.setdefault(span.buffer, [])
        for index, (lo, hi) in enumerate(ranges):
            initialization_checks += 1
            budget()
            if hi < first:
                merged.append((lo, hi))
            elif end < lo:
                initialization_checks += len(ranges) - index
                budget()
                merged.append((first, end))
                merged.extend(ranges[index:])
                break
            else:
                first, end = min(first, lo), max(end, hi)
        else:
            merged.append((first, end))
        initialized[span.buffer] = merged

    def outstanding():
        nonlocal hazard_tests
        for item in pending.values():
            hazard_tests += 1
            budget()
            yield item

    def conflicts(span, *, writes):
        for item in outstanding():
            if span.overlaps(item.destination) or (writes and span.overlaps(item.source)):
                raise ValueError("access conflicts with an outstanding DMA transfer before its matching wait")

    def record(read=None, write=None, tag=None):
        if record_accesses:
            accesses.append((read, write, tag))

    def transfer_event(kind, transfer):
        event = {"op": kind, **asdict(transfer)}
        events.append(event)
        if execution:
            steps.append(event)

    def check_block(block, values, *, depth=0):
        nonlocal operations, peak, loads, stores
        if depth > 16:
            raise ValueError("DMA nesting exceeds the bounded checker depth")

        def scalar(value):
            try:
                return values[value]
            except KeyError:
                raise ValueError("DMA address or loop bound depends on a non-static value") from None

        def span(ref, elements):
            value, indices = ref
            return region(value, tuple(map(scalar, indices)), elements)

        for op in block.ops:
            operations += 1
            budget()
            if op in sites:
                source, destination, tag, count = sites[op]
                elements = scalar(count)
                key = span(tag, 1)
                if source is not None:
                    if key in pending:
                        raise ValueError("DMA start reuses a live completion tag")
                    src, dst = span(source, elements), span(destination, elements)
                    conflicts(src, writes=False)
                    conflicts(dst, writes=True)
                    check_initialized(src)
                    pending[key] = Transfer(src, dst, key, elements)
                    transfer_event("start", pending[key])
                    record(src, dst, key)
                    peak = max(peak, len(pending))
                else:
                    if key not in pending:
                        raise ValueError("DMA wait has no matching live tag")
                    if pending[key].elements != elements:
                        raise ValueError("DMA wait length differs from the matching start")
                    complete = pending.pop(key)
                    mark_initialized(complete.destination)
                    transfer_event("wait", complete)
            elif isinstance(op, scf.ForOp):
                low, high, step = map(scalar, (op.lb, op.ub, op.step))
                if op.iter_args or op.lb.type != _INDEX or step <= 0:
                    raise ValueError("DMA requires counted index loops without carried SSA values")
                trips = max(0, (high - low + step - 1) // step)
                if trips and low + trips * step >= 1 << 63:
                    raise ValueError("DMA loop increment exceeds signed 64-bit bounds")
                if trips > max_operations - (operations + hazard_tests + initialization_checks):
                    raise ValueError("DMA ownership verification exceeded its operation budget")
                for induction in range(low, high, step):
                    check_block(op.body.block, values | {op.body.block.args[0]: induction}, depth=depth + 1)
            elif isinstance(op, (memref.LoadOp, memref.StoreOp)):
                value = op.memref
                writes = isinstance(op, memref.StoreOp)
                access = span((value, op.indices), 1)
                conflicts(access, writes=writes)
                if writes:
                    mark_initialized(access)
                    record(write=access)
                    if execution:
                        if op.operands[0].type != builtin.i32:
                            raise ValueError("device DMA scalar stores require i32 values")
                        steps.append(Scalar("store", None, (op.operands[0],), access))
                    stores += 1
                else:
                    check_initialized(access)
                    record(read=access)
                    if execution:
                        if op.results[0].type != builtin.i32:
                            raise ValueError("device DMA scalar loads require i32 values")
                        steps.append(Scalar("load", op.results[0], span=access))
                    loads += 1
            elif isinstance(op, memref.AllocOp):
                active.add(op.memref)
            elif isinstance(op, memref.DeallocOp):
                value = op.operands[0]
                if depth or value not in active or value in entry.args:
                    raise ValueError("DMA permits deallocation only for live entry-owned allocations")
                if any(bases[value] in (item.source.buffer, item.destination.buffer, item.tag.buffer)
                       for item in outstanding()):
                    raise ValueError("deallocation invalidates an outstanding DMA transfer")
                active.remove(value)
            elif isinstance(op, _INDEX_OPS):
                if op.results[0].type == _INDEX or isinstance(op, arith.CmpiOp) and op.operands[0].type == _INDEX:
                    values[op.results[0]] = _index_value(op, values)
                elif execution:
                    if (isinstance(op, arith.ConstantOp) and isinstance(op.value, builtin.IntegerAttr)
                            and op.results[0].type == builtin.i32):
                        steps.append(Scalar("constant", op.results[0], literal=op.value.value.data))
                    elif (isinstance(op, (arith.AddiOp, arith.SubiOp)) and op.results[0].type == builtin.i32
                          and not op.overflow_flags.data):
                        kind = "add" if isinstance(op, arith.AddiOp) else "sub"
                        steps.append(Scalar(kind, op.results[0], tuple(op.operands)))
                    else:
                        raise ValueError("device DMA execution supports only wrapping i32 add, subtract and literals")
            elif not isinstance(op, (scf.YieldOp, func.ReturnOp)):
                record()  # keeps its place among the accesses even when it names no buffer
                for value in op.operands:
                    if value in bases:
                        whole = region(value, (0,) * len(shapes[value][0]), prod(shapes[value][0]))
                        conflicts(whole, writes=True)
                        mark_initialized(whole)
                        record(write=whole)

    check_block(entry.body.block, {})
    if pending:
        raise ValueError("DMA completes only after every outstanding transfer has a wait")
    if active - set(entry.args):
        raise ValueError("DMA requires entry-owned allocations to be deallocated")
    proof = {"schema": "merlin.memref.dma.v1", "entry": entry.sym_name.data,
            "index_bits": 64, "external_buffers_disjoint": external_buffers_disjoint is True,
            "transfers": len(events) // 2, "peak_pending": peak, "operations_checked": operations,
            "hazard_tests": hazard_tests, "initialization_checks": initialization_checks,
            "scalar_loads": loads, "scalar_stores": stores, "events": events,
            **({"accesses": accesses} if record_accesses else {}),
            "generic_mlir_sha256": sha256_text(ir.print_generic(module)),
            "buffers": [{"buffer": bases[value], "shape": shape, "element_bytes": element_bytes,
                         "memory_space": _space(value), "caller": value in entry.args}
                        for value, (shape, element_bytes) in shapes.items()]}
    return proof, steps


def verify(module, *, external_buffers_disjoint=False, max_operations=100_000, record_accesses=False, opaque=False):
    proof, _ = _verify(module, external_buffers_disjoint=external_buffers_disjoint,
                       max_operations=max_operations, record_accesses=record_accesses, opaque=opaque)
    return proof


def execution_plan(module, *, external_buffers_disjoint=False, max_operations=100_000):
    """Expose ordered transfer and scalar instances from the same ownership proof."""
    proof, steps = _verify(module, external_buffers_disjoint=external_buffers_disjoint,
                           max_operations=max_operations, execution=True)
    return Execution(proof, tuple(steps))


def _copy_loop(source, destination, count):
    before = []
    zero = arith.ConstantOp.from_int_and_width(0, _INDEX)
    one = arith.ConstantOp.from_int_and_width(1, _INDEX)
    before.extend((zero, one))

    def flatten(buffer, indices):
        linear = zero.result
        for extent, index in zip(_shape(buffer)[0], indices, strict=True):
            dim = arith.ConstantOp.from_int_and_width(extent, _INDEX)
            product = arith.MuliOp(linear, dim)
            total = arith.AddiOp(product, index)
            before.extend((dim, product, total))
            linear = total.result
        return linear

    src, src_indices = source
    dst, dst_indices = destination
    src_base = flatten(src, src_indices)
    dst_base = flatten(dst, dst_indices)
    body = Block(arg_types=[_INDEX])

    def at(buffer, base):
        offset = arith.AddiOp(base, body.args[0])
        body.add_op(offset)
        linear = offset.result
        indices = []
        for extent in reversed(_shape(buffer)[0][1:]):
            dim = arith.ConstantOp.from_int_and_width(extent, _INDEX)
            rem = arith.RemUIOp(linear, dim)
            div = arith.DivUIOp(linear, dim)
            body.add_ops((dim, rem, div))
            indices.append(rem.result)
            linear = div.result
        return (linear, *reversed(indices))

    load = memref.LoadOp.get(src, at(src, src_base))
    body.add_op(load)
    body.add_ops((memref.StoreOp.get(load, dst, at(dst, dst_base)), scf.YieldOp()))
    return (*before, scf.ForOp(zero, count, one, (), body))


def lower_host(module, *, external_buffers_disjoint=False, max_operations=100_000):
    """Verify outstanding ownership before executing each DMA synchronously at issue."""
    proof = verify(module, external_buffers_disjoint=external_buffers_disjoint, max_operations=max_operations)
    lowered = module.clone()
    tags = set()
    for op in tuple(lowered.walk()):
        name = ir.op_name(op)
        if name == "memref.dma_start":
            src, dst, (tag, _), elements = _dma_operands(op)
            tags.add(tag)
            Rewriter.replace_op(op, _copy_loop(src, dst, elements))
        elif name == "memref.dma_wait":
            Rewriter.erase_op(op)
    for tag in tags:
        for use in tuple(tag.uses):
            Rewriter.erase_op(use.operation)
        Rewriter.erase_op(tag.owner)
    entry = lowered.body.block.first_op
    for value in (*entry.args, *(op.memref for op in entry.walk() if isinstance(op, memref.AllocOp))):
        kind = value.type
        if not isinstance(kind.memory_space, builtin.NoneAttr):
            Rewriter.replace_value_with_new_type(value, builtin.MemRefType(kind.element_type, kind.get_shape()))
    entry.update_function_type()
    lowered.verify()
    return lowered, proof | {"realization": "eager_host_copy",
                             "host_mlir_sha256": sha256_text(ir.print_generic(lowered))}
