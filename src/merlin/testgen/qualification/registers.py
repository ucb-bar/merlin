"""Generate masked register witnesses separately from framework operator coverage."""

from merlin.common.digest import canonical_sha256
from merlin.contracts.hardware.lanes import Activity
from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.exchange import Vote
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_ops import RegisterPorts
from merlin.contracts.isa.policy import require_form
from merlin.contracts.kernels import kernels
from merlin.contracts.model import Design
from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from merlin.contracts.views import Record
from merlin.verification.lane_registers import LaneRegisters


def _example(cpu: LaneRegisters, mode: Record, indices: tuple[int, int, int], raw: int, mask: int) -> Record:
    name = mode["id"]
    binding = cpu.bindings[name]
    op = binding.rule
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    sources = (op.left,) if binding.immediate else (op.left, op.right)
    ports = RegisterPorts(sources, op.destination, binding.register_file, binding.hardwired_zero)
    assigned = ports.allocate(fields, xlen=cpu.xlen)
    args: dict[str, int] = {}

    def register(key: str, index: int) -> int:
        domain = fields[key].domain(xlen=op.bits)
        if index == -1:
            args[key] = domain[-1]
        elif index == 0 and 0 in domain:
            args[key] = 0
        elif key == op.destination and index <= len(sources):
            preferred = assigned[sources[index - 1]]
            args[key] = preferred if preferred in domain else assigned[key]
        else:
            args[key] = assigned[key]
        return args[key]

    dst = register(op.destination, indices[0])
    lhs = register(op.left, indices[1])
    rhs = None
    literal = None
    if not binding.immediate:
        rhs = register(op.right, indices[2])
    else:
        width = sum(f.bit_width for f in binding.immediate)
        value = raw % (1 << width)
        literal = value - (1 << width) if binding.signed and value >= 1 << (width - 1) else value
        literal %= 1 << op.bits
        for part in binding.immediate:
            value, args[part.name] = divmod(value, 1 << part.bit_width)

    lanes = cpu.warp.width
    bank = binding.register_file
    cpu.registers.clear()
    for index in {lhs, dst, rhs}:
        if index is None or (binding.hardwired_zero and index == 0):
            continue
        values = (0, 1 << (op.bits - 1), -1, 1, op.bits - 1, op.bits, index, -index)
        cpu.registers[bank, index] = tuple(values[(i + index) % len(values)] % (1 << op.bits) for i in range(lanes))

    def vector(register: int) -> list[int]:
        if binding.hardwired_zero and register == 0:
            return [0] * lanes
        return [int(x) for x in cpu.registers[bank, register] if x is not None]

    x = vector(lhs)
    if rhs is not None:
        y = vector(rhs)
    else:
        assert literal is not None
        y = [literal] * lanes
    prior = vector(dst)
    expected = list(prior)
    reference = ScalarEvaluator(mode["lane_operation"]["equation"])
    if dst or not binding.hardwired_zero:
        for i in range(lanes):
            if mask & (1 << i):
                expected[i] = reference(x[i], y[i])
    word = encode(cpu.modes, name, args)
    update = cpu.step(word, mask)
    if update.instruction != name or update.values != tuple(expected):
        raise ValueError(f"{name}: encoded result differs from the scalar equation at word {word:#x}")
    return {"word": hex(word), "fields": args, "active": hex(mask), "left": x, "right": y,
            "before": prior, "after": expected}


def _floating(cpu: LaneRegisters, mode: Record, masks: tuple[int, int, int]) -> list[Record]:
    """Compare raw masked writes with the indexed tensor witness, including source aliases."""
    import numpy as np

    from .indexed import evaluate_lanes

    name = mode["id"]
    binding = cpu.floating[name]
    ports, eq = binding.ports, binding.equation
    live = eq.numerical_policy == "fp32_frm"
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    n = cpu.warp.width
    # Include cancellation, an exact halfway case and a fused residual.
    seeds = (
        (0x3F800000, 0x3F800001, 0xC0000000, 0x00000001),
        (0x3F800000, 0x3F7FFFFE, 0xC0000000, 0x3F000000),
        (0x33800000, 0xBF800000, 0xC0800000, 0x80000000),
    )
    cases: list[Record] = []
    for case in range(5):
        cpu.registers.clear()
        mask = masks[case % len(masks)]
        args = ports.allocate(fields, xlen=cpu.xlen)
        preferred = (args[ports.destination], args[ports.sources[0]], args[ports.sources[-1]], 0,
                     args[ports.sources[1]])[case]
        if preferred in fields[ports.destination].domain(xlen=cpu.xlen):
            args[ports.destination] = preferred
        dst = args[ports.destination]
        bank = ports.register_file
        for i, key in enumerate(ports.sources):
            seed = seeds[i]
            cpu.registers[bank, args[key]] = tuple(seed[j % len(seed)] for j in range(n))
        prior = cpu.registers.get((bank, dst), (0,) * n if ports.hardwired_zero and not dst else (0xBF800000,) * n)
        if dst or not ports.hardwired_zero:
            cpu.registers[bank, dst] = prior
        inputs = [cpu.registers[bank, args[k]] for k in ports.sources]
        arrays = tuple(np.asarray(values, np.uint32).view(np.float32) for values in inputs)
        before = np.asarray(prior, np.uint32).view(np.float32)
        rm = case if live else None
        expected = evaluate_lanes(eq, arrays, before, Activity(n, mask), rounding=rm)
        if not dst and ports.hardwired_zero:
            expected = before
        word = encode(cpu.modes, name, args)
        update = cpu.step(word, mask, rounding=rm)
        if update.instruction != name or update.values != tuple(expected.view(np.uint32)):
            raise ValueError(f"{name}: encoded result differs from indexed equation at word {word:#x}")
        cases.append({"word": hex(word), "fields": args, "active": hex(mask), "rounding": rm,
                      "inputs": [list(values) for values in inputs], "before": list(prior), "after": list(update.values)})
    return cases


def _exchange(cpu: LaneRegisters, mode: Record, masks: tuple[int, ...]) -> list[Record]:
    """Compare votes with the chosen predicate set and unit-distance shuffles with lane IDs."""
    ports, exchange = cpu.exchanges[mode["id"]]
    layout, op = exchange.layout, exchange.operation
    fields = {f["name"]: OperandField(**f) for f in mode["operands"]}
    assignment = ports.allocate(fields, xlen=cpu.xlen)
    dst = ports.destination
    n = cpu.warp.width
    cases = []
    for case, mask in enumerate(masks):
        args = assignment.copy()
        if case in (1, 2):
            alias = args[ports.sources[case - 1 if len(ports.sources) == 2 else 0]]
            if alias in fields[dst].domain(xlen=cpu.xlen):
                args[dst] = alias
        if isinstance(layout, Vote):
            truth = (mask, 0, mask & -mask, mask >> 1 & mask, mask & 1)[case]
            inputs = [[(truth >> i & 1) << layout.bit for i in range(n)]]
            vote = {"all": truth == mask, "any": truth != 0, "uniform": truth in (0, mask), "ballot": truth}
            values = [int(vote[op])] * n
        else:
            delta = int(n > 1 and case != 4)
            selector = (delta << layout.delta) | ((n - 1) << layout.clamp)
            inputs = [list(range(n)), [selector] * n]
            values = []
            for i in range(n):
                src = {"up": i - delta, "down": i + delta, "xor": i ^ delta, "index": delta}[op]
                values.append(src if 0 <= src < n and mask >> src & 1 else i)
        cpu.registers.clear()
        dest = (ports.register_file, args[dst])
        cpu.registers[dest] = (7,) * n
        for key, data in zip(ports.sources, inputs, strict=True):
            cpu.registers[ports.register_file, args[key]] = tuple(data)
        before = cpu.registers[dest]
        expected = tuple(v if mask >> i & 1 else before[i] for i, v in enumerate(values))
        word = encode(cpu.modes, mode["id"], args)
        update = cpu.step(word, mask)
        if update.instruction != mode["id"] or update.values != expected:
            raise ValueError(f"unexpected exchange result at word {word:#x}")
        cases.append({"word": hex(word), "fields": args, "active": hex(mask),
                      "inputs": inputs, "before": list(before), "after": list(expected)})
    return cases


def qualify_registers(design: Design) -> dict[str, Record]:
    """Bounded CPU differential. The traced expression and the interpreter share the math."""
    fp = {k.instruction for k in kernels(design) if k.registers and k.equation.output.tensor.dtype == "float32"}
    modes = [m for m in design.isa["instructions"] if "lane_operation" in m or "lane_exchange" in m or m["id"] in fp]
    if not modes:
        return {}
    rows: dict[str, Record] = {}
    try:
        cpu = LaneRegisters(design)
        n = cpu.warp.width
        if n > 4096:
            raise ValueError("warp exceeds lane probe budget")
    except ValueError as error:
        return {m["id"]: {"status": "blocked", "reason": str(error)} for m in modes}
    full = (1 << n) - 1
    even = sum(1 << i for i in range(0, n, 2))
    for mode in modes:
        name = mode["id"]
        row: Record = {"device_executed": False, "fx_match": False}
        rows[name] = row
        try:
            require_form(cpu.rules, name)
            if name in cpu.exchanges:
                cases = _exchange(cpu, mode, (full, even, full, 1 << (n - 1), full))
                row.update(status="checked_cpu", example=cases[0], cases=len(cases),
                           cases_sha256=canonical_sha256(cases), equation=mode["lane_exchange"])
                continue
            if name in fp:
                cases = _floating(cpu, mode, (full, even, 1 << (n - 1)))
                row.update(status="checked_cpu", example=cases[0], cases=len(cases),
                           cases_sha256=canonical_sha256(cases), equation=cpu.floating[name].equation.record(),
                           rounding=[c["rounding"] for c in cases])
                continue
            binding = cpu.bindings[name]
            width = sum(f.bit_width for f in binding.immediate)
            high = 1 << (width - 1) if width else 0
            # Cover distinct registers, each source alias, x0 and the highest register.
            cases = [
                _example(cpu, mode, (3, 1, 2), 1, full),
                _example(cpu, mode, (1, 1, 2), -1, even),
                _example(cpu, mode, (2, 1, 2), high, 1 << (n - 1)),
                _example(cpu, mode, (0, 1, 2), 0, full),
                _example(cpu, mode, (-1, 0, -1), high - 1, full),
            ]
            row.update(status="checked_cpu", example=cases[0], cases=len(cases),
                       cases_sha256=canonical_sha256(cases), equation=mode["lane_operation"])
        except ValueError as error:
            row.update(status="blocked", reason=str(error))
    return rows
