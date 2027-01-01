"""Effects that advance issue or supply an operand setting from addressable local bytes."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from ..views import Record
from .bank_schedule import Access, BankSchedule
from .control import validate_control
from .issue_rules import LoadPort
from .operands import commands, is_setting, references
from .stream import read_conflict, stream_rules


def _ports(isa: Record) -> tuple[dict[str, LoadPort], dict[str, set[str]]]:
    ports: dict[str, LoadPort] = {}
    files: dict[str, set[str]] = {}
    for key, _, _, form in commands(isa):
        if "load_port" not in form:
            continue
        try:
            port = LoadPort(**form["load_port"])
        except TypeError as error:
            raise ValueError(f"{key}: malformed load port") from error
        if ports.setdefault(port.name, port) != port:
            raise ValueError(f"{key}: inconsistent timing on load port {port.name}")
        destinations = [r for r in form.get("register_operands", ()) if r["access"] == "write"]
        if len(destinations) != 1 or destinations[0]["span"] != 1:
            raise ValueError(f"{key}: a load port needs one destination register")
        files.setdefault(port.name, set()).add(destinations[0]["register_file"])
        rule = form.get("issue_effect", {})
        if rule.get("kind") == "load_setting" and (
                rule.get("latency") != port.writeback + 1 or rule.get("interval") != port.interval):
            raise ValueError(f"{key}: load timing disagrees with the selected port")
    return ports, files


def validate(isa: Record, memories: Iterable[str]) -> None:
    _ports(isa)
    forms = {name: (fields, form) for _, name, fields, form in commands(isa)}
    acquisitions = set()
    for name, (fields, form) in forms.items():
        if not (rule := form.get("issue_effect")):
            continue
        if rule["kind"] in ("counter_access", "queue_vacancy", "translation_flush"):
            validate_control(rule, fields)
        elif rule["kind"] == "issue_gap":
            if rule["count"] not in fields:
                raise ValueError(f"{name}: unknown delay count")
        elif rule["kind"] == "clear_flag":
            if not isinstance(rule["flag"], str) or not rule["flag"]:
                raise ValueError(f"{name}: expected a mode flag")
        elif rule["kind"] == "load_plane":
            inputs = {rule[k] for k in ("selector", "base", "width", "pitch", "rows", "start", "gated")}
            if (not inputs <= fields or not rule["planes"] or len(set(rule["planes"])) != len(rule["planes"])
                    or type(rule.get("address_bits")) is not int or not 0 < rule["address_bits"] <= 64
                    or not 0 < rule["alignment"] <= rule["capacity"]):
                raise ValueError(f"{name}: invalid plane layout")
            if acquire := rule.get("acquire"):
                target = forms.get(acquire["setting"])
                names = {acquire["enabled"], acquire["wait"], *acquire["selectors"], *acquire["unsupported"]}
                names.update(s for s in acquire["resident"] if s is not None)
                if (acquire["setting"] in acquisitions or not target or not is_setting(target[1]) or not names <= target[0]
                        or len(acquire["selectors"]) != len(rule["planes"])
                        or len(acquire["resident"]) != len(rule["planes"])
                        or type(rule["banks"]) is not int or rule["banks"] < 1
                        or rule["capacity"] % (rule["banks"] * rule["alignment"])):
                    raise ValueError(f"{name}: invalid plane acquisition")
                acquisitions.add(acquire["setting"])
        elif rule["kind"] == "load_setting":
            inputs = {rule[k] for k in ("base", "offset", "selector")}
            dest = forms.get(rule["setting"])
            if (not inputs <= fields or rule["memory"] not in memories or not dest
                    or not is_setting(dest[1]) or not dest[1].get("bank") or rule["field"] not in dest[0]
                    or any(type(rule[k]) is not int or rule[k] <= 0
                           for k in ("alignment", "address_bits", "bytes", "latency", "interval"))
                    or rule["bytes"] > rule["alignment"]):
                raise ValueError(f"{name}: invalid local setting load")
        else:
            raise ValueError(f"{name}: unsupported issue effect")


def address(rule: Record, fields: dict[str, int]) -> int:
    raw = fields[rule["base"]] + fields[rule["offset"]]
    alignment: int = rule["alignment"]
    width: int = rule["address_bits"]
    return (raw % (1 << width)) // alignment * alignment


@dataclass
class _Responses:
    """Track accepted load requests, pending register values and single-cycle response collisions."""

    ports: dict[str, LoadPort]
    files: dict[str, set[str]]
    requests: dict[str, int] = field(default_factory=dict)
    available: dict[tuple[str, int], int] = field(default_factory=dict)
    pending: dict[str, set[int]] = field(default_factory=dict)

    def reserve(self, key: str, form: Record, args: dict[str, int], earliest: int,
                access: Access | None = None) -> int:
        port = self.ports[form["load_port"]["name"]] if "load_port" in form else None
        offset = port.writeback if port else 0
        if port:
            earliest = max(earliest, self.requests.get(port.name, 0))
        destinations: list[tuple[str, int]] = []
        for operand in form.get("register_operands", ()):
            file = operand["register_file"]
            if not any(file in group for group in self.files.values()):
                continue
            index = args.get(operand["field"])
            if type(index) is not int or not 0 <= index < 1 << operand["width"]:
                raise ValueError(f"{key}: missing or invalid register {operand['field']}")
            if operand["span"] != 1:
                raise ValueError(f"{key}: grouped operand in a scalar load register file")
            if index == 0 and operand["hardwired_zero"]:
                continue
            location = file, index
            # A load may issue before the previous write to its destination, provided its own
            # writeback is strictly later. An operand read always needs a visible value at issue.
            if operand["access"] != "read":
                destinations.append(location)
            earliest = max(earliest, self.available.get(location, 0) -
                           (offset if operand["access"] == "write" else 0))
        claimed = self.files[port.name] if port else {file for file, _ in destinations}
        # An ordinary write may issue before a future response. Only a coincident cycle conflicts.
        for file in claimed:
            self.pending[file] = {cycle for cycle in self.pending.get(file, ()) if cycle >= earliest}
        # A bank stall can move writeback onto a different pending response.
        # Resolve both resources before committing either reservation.
        while True:
            if access is not None:
                earliest = access.ready(earliest)
            if not any(earliest + offset in self.pending[f] for f in claimed):
                break
            earliest += 1
        if port:
            self.requests[port.name] = earliest + port.interval
            for file in claimed:
                self.pending[file].add(earliest + offset)
            for location in destinations:
                self.available[location] = earliest + offset + 1
        return earliest


def schedule(
    isa: Record, commands_in_order: Iterable[tuple[str, dict[str, int]]], *, interlocked: bool = False,
    banks: BankSchedule | None = None,
) -> Iterator[Record]:
    """Check read, load and response conflicts in a resolved register stream with explicit gaps."""
    stream = stream_rules(isa)
    responses = _Responses(*_ports(isa))
    forms = {key: (name, form) for key, name, _, form in commands(isa)}
    ready: dict[tuple[str, int], int] = {}
    available: dict[str, int] = {}
    cycle = 0
    for pc, (key, args) in enumerate(commands_in_order):
        name, form = forms[key]
        if conflict := read_conflict(stream.get(key.partition(".")[0], {}), args):
            raise ValueError(f"{key}: {conflict}")
        rule = form.get("issue_effect", {})
        required = available.get(key, 0)
        for ref in references(form.get("cases", [])):
            if ref[0] == "last" and len(ref) == 4:
                bank = args[ref[2]] if isinstance(ref[2], str) else ref[2]
                required = max(required, ready.get((ref[1], bank), 0))
        destination = None
        if rule.get("kind") == "load_setting":
            destination = rule["setting"], args[rule["selector"]]
        elif is_setting(form) and form.get("bank"):
            destination = name, args[form["bank"]]
        if destination and "load_port" not in form:
            required = max(required, ready.get(destination, 0))
        access = banks.access(pc, key, cycle) if banks else None
        if responses.ports:
            required = responses.reserve(key, form, args, max(cycle, required), access)
        elif access:
            required = access.ready(max(cycle, required))
        if required > cycle and not interlocked:
            raise ValueError(f"{key}: issue at {cycle} before ready at {required}")
        issue = max(cycle, required)
        if destination:
            ready[destination] = issue + rule.get("latency", 1)
        available[key] = issue + rule.get("interval", 1)
        stamp: Record = {"instruction": key, "issue": issue, "stalls": issue - cycle}
        if access:
            stamp["bank"] = access.book(issue)
        yield stamp
        cycle = issue + 1 + (args[rule["count"]] if rule.get("kind") == "issue_gap" else 0)
    if banks:
        banks.finish()


def schedule_words(isa: Record, words: Iterable[int], *, interlocked: bool = False,
                   banks: BankSchedule | None = None) -> Iterator[Record]:
    """Use the physical register numbers of a straight-line image, including materialized constants."""
    from .encoding import decode

    return schedule(isa, (decode(isa["instructions"], word) for word in words), interlocked=interlocked, banks=banks)
