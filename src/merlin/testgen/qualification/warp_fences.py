"""Generate cache-maintenance witnesses from lane fence contracts."""

from itertools import product
from math import prod

from merlin.contracts.isa.encoding import encode
from merlin.contracts.isa.fields import OperandField
from merlin.contracts.isa.lane_memory import LaneFence, NoMemoryOrder
from merlin.contracts.model import Design
from merlin.contracts.views import Record
from merlin.verification.warp_block import WarpBlock
from merlin.verification.warp_fences import Fence


def probe_fence(block: WarpBlock, word: int, expected: LaneFence | None = None) -> Record:
    """Inject queue and cache responses for one warp and check retirement."""
    request = block.issue(0, word, 0)
    if not isinstance(request, Fence) or expected is not None and request.rule != expected:
        raise ValueError("unexpected fence binding")
    rule = request.rule
    queue, = block.fences
    for signal in rule.wait_inputs:
        try:
            queue.start(0, empty={k: k != signal for k in rule.wait_inputs})
        except ValueError:
            continue
        raise ValueError(f"fence began with outstanding {signal} operations")
    phases = []
    batch = queue.start(0, empty=dict.fromkeys(rule.wait_inputs, True))
    while batch:
        phases.append(batch.phase)
        queue.complete(batch)
        if 0 in queue.completed:
            break
        if len(phases) >= 2:
            raise ValueError("unexpected cache maintenance sequence")
        batch = queue.start(0, empty={})
    if queue.retire(0) != request:
        raise ValueError("fence writeback belongs to a different instruction")
    block.finish()
    return {"word": hex(word), "drain_holds": list(rule.wait_inputs), "phases": phases}


def _selectors(block: WarpBlock, mode: Record, rule: LaneFence) -> Record:
    cpu = block.warps[0].cpu
    domains = {f["name"]: OperandField(**f).domain(xlen=cpu.xlen) for f in mode["operands"]}
    if any(field.stop > 4096 * field.step + field.start for field in domains.values()) or (
            prod(map(len, domains.values())) > 4096):
        raise ValueError("cache selection exceeds the finite probe budget")
    examples: dict[LaneFence, Record] = {}
    refused = 0
    for values in product(*domains.values()):
        fields = dict(zip(domains, values, strict=True))
        word = encode(cpu.modes, mode["id"], fields)
        try:
            resolved = rule.resolve(fields)
        except NoMemoryOrder:
            try:
                block.issue(0, word, 0)
            except NoMemoryOrder:
                refused += 1
                continue
            raise ValueError("cache maintenance admitted an unordered word") from None
        sample = probe_fence(block, word, resolved)
        if resolved not in examples:
            examples[resolved] = {**sample, "effects": resolved.record(), "count": 0}
        examples[resolved]["count"] += 1
    if not examples:
        raise ValueError("no legal memory selectors")
    return {"cases": list(examples.values()), "without_memory_order": refused}


def qualify_fences(design: Design) -> dict[str, Record]:
    rows: dict[str, Record] = {}
    for mode in design.isa["instructions"]:
        if "lane_fence" not in mode:
            continue
        row: Record = {"device_executed": False, "scope": "injected_queue_and_cache_responses"}
        rows[mode["id"]] = row
        try:
            rule = LaneFence.read(mode)
            block = WarpBlock(design, [1])
            if rule.selector:
                result = _selectors(block, mode, rule)
            else:
                word = encode(block.warps[0].cpu.modes, mode["id"], {})
                result = probe_fence(block, word, rule)
            row.update(status="checked_cpu", **result)
        except ValueError as error:
            row.update(status="blocked", reason=str(error))
    return rows
