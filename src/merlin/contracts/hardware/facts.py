"""Hardware numbers for the transformation library, from a design and its RTL facts.

The library's scheduling contracts never hold a hardware integer. They hold a reference
``{"fact": ["facts", ...]}`` that the instruction-spec resolver follows into one facts
document. This module builds that document from two sources:

- the design description (``examples/designs/<d>/spec``, read by :func:`load_design`);
- the RTL facts ``merlin circt`` extracts (a :class:`merlin.tools.circt.facts.FactSet`).

Every value carries its source, a spec path or a fact id with its Scala citation, in a side
table (:attr:`HardwareFacts.provenance`, serialized under ``"sources"``). Where both sources
speak to the same quantity they must agree, otherwise :class:`FactDisagreement` names both
values. A quantity neither source establishes is absent, so the resolver refuses a
reference to it; nothing is defaulted.

Paths under ``facts`` (``<m>`` a memory, ``<p>`` a mapping, ``<i>`` an instruction):

==========================================================  ==========================================
``target``                                                   design name
``memories.<m>.bytes``                                       spec ``sw.memories.<m>.bytes``; RTL storage
``memories.<m>.row_bytes``                                   spec row elements x format bits; RTL width
``memories.<m>.element_bits``                                spec format bits; RTL width / row elements
``memories.<m>.alignment_rows``                              spec address unit (row-addressed stores only)
``storage_resources.<r>.{bytes,banks,row_bytes,rows_per_bank}`` spec physical resource; required named RTL fact when RTL is supplied
``mappings.<p>.tile.{m,n,k}``                                spec tile; RTL array rows, columns for k, n
``mappings.<p>.element_bits.{lhs,rhs,accumulator,result}``   spec reduction formats; RTL 2-D array ports a/b
``readouts.<r>.bits``                                        spec ``nums.readouts.<r>.output`` format
``mappings.<p>.partials.{live_tiles,continues,seedable}``    derived from the mapping's stages and storage (``partials.py``)
``mappings.<p>.timing.<cycles>``                             spec ``sw.timing``, when software places the waits
``transfers.<t>.<load|store>.{max_row_bytes,...}``           spec ``sw.transfers.<t>``: limits of one command row
``transfers.<t>.channels``                                   spec: channels software selects and waits for
``isa.xlen``                                                 spec host register width
``instructions.<i>.width``                                   spec instruction word width
``instructions.<i>.fields.<f>.{offset,width}``               spec operand fields
``instructions.<i>.fixed[j].{offset,width,value}``           spec mask/match runs; RTL decoded field
``instructions.<i>.payloads.<q>.<reg>.width``                spec payload register; RTL command field
``instructions.<i>.payloads.<q>.<reg>.fields.<f>.*``         spec payload field offset/width/maximum
==========================================================  ==========================================

An addressed memory uses its declared RTL storage identity. A partial fact set can leave a
memory unbound. If the design has no identity, only a unique authored match by size and any
declared partition can supply evidence. Memories written together count as one RTL word.

A mapping that retains its right-hand input joins the RTL compute array whose leading two
dimensions are its ``k`` x ``n`` block; further dimensions are units inside one PE, whose ports
are not compared with the operand format. Other compute units are not the array. When the RTL
facts hold compute units but no such array, the design and the RTL disagree.

An instruction the design describes but the RTL decoded field never accepts, and that the RTL
does not decode under its name with another encoding, has no ``instructions.<i>`` entry: a
reference to it is refused. ``sources["not_decoded"]`` lists it with the reason, and with the
design's requirement when the design marks it disabled. An instruction
the RTL decodes under its name with a different encoding is a :class:`FactDisagreement`.

At import it needs only the standard library and the contracts package, so the library, the
scheduling core and tools can all consume it. :func:`load` also imports the design reader
(``.io``) and ``merlin.tools.circt.facts``, both standard-library only, and reads only the
directories it is given. The shared library roster (``target/common/library_sources.py``)
lists this module, so changing it changes the source identity of every scheduling contract
that resolves a reference through it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from merlin.contracts.hardware import partials

SCHEMA = "merlin.hardware_facts"
NOT_DECODED = "not_decoded"
ROLES = ("lhs", "rhs", "accumulator", "result")
#: What a data mover states for each direction: the longest command row, and what its length and
#: its host address must be multiples of.
TRANSFER_DIRECTIONS = ("load", "store")
TRANSFER_LIMITS = ("max_row_bytes", "size_multiple", "address_multiple")


class FactDisagreement(ValueError):
    """The design and the RTL facts state different values for one quantity."""


@dataclass(frozen=True)
class Source:
    """Where one value came from: a design path, an RTL fact with its source line, or both."""

    spec: str | None = None
    fact: str | None = None
    rtl: str | None = None

    def __post_init__(self):
        if not (self.spec or self.fact) or (self.rtl and not self.fact):
            raise ValueError("a hardware value needs a spec path or an RTL fact id")

    def text(self) -> str:
        parts = [f"spec:{self.spec}"] if self.spec else []
        if self.fact:
            parts.append(f"rtl:{self.fact}" + (f"@{self.rtl}" if self.rtl else ""))
        return " + ".join(parts)

    @classmethod
    def parse(cls, text: str) -> Source:
        spec = fact = rtl = None
        for part in text.split(" + "):
            kind, _, rest = part.partition(":")
            if kind == "spec" and rest:
                spec = rest
            elif kind == "rtl" and rest:
                fact, _, rtl = rest.partition("@")
            else:
                raise ValueError(f"unreadable hardware value source {text!r}")
        return cls(spec, fact, rtl or None)


def _key(path) -> str:
    return "/".join(str(part) for part in path)


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield path, value


def check(document) -> dict:
    """Return ``document`` after checking it is a hardware facts document with complete sources.

    Every integer under ``facts`` needs a source entry, and every source entry names a value,
    apart from ``sources["not_decoded"]``, which maps described instructions RTL never decodes
    to the reason.
    """
    if (type(document) is not dict or set(document) != {"schema", "facts", "sources"}
            or document["schema"] != SCHEMA or type(document["facts"]) is not dict
            or type(document["sources"]) is not dict):
        raise ValueError(f"hardware facts must be a {SCHEMA} document with facts and sources")
    facts = document["facts"]
    if not isinstance(facts.get("target"), str) or not facts["target"]:
        raise ValueError("hardware facts must name their target")
    numbers = set()
    for path, value in _leaves(facts):
        if type(value) is int:
            numbers.add(_key(("facts", *path)))
        elif type(value) is not str or path != ("target",):
            raise ValueError(f"hardware fact {_key(path)} is not an integer")
    sources = {key: text for key, text in document["sources"].items() if key != NOT_DECODED}
    if numbers != set(sources):
        missing, extra = sorted(numbers - set(sources)), sorted(set(sources) - numbers)
        raise ValueError(f"hardware facts without a source {missing[:5]} or sources without a value {extra[:5]}")
    for text in sources.values():
        Source.parse(text)
    absent = document["sources"].get(NOT_DECODED, {})
    if (type(absent) is not dict or any(type(k) is not str or type(v) is not str or not v for k, v in absent.items())
            or set(absent) & set(facts.get("instructions") or {})):
        raise ValueError("not_decoded maps instructions without an entry to the reason")
    return document


def document(target: str, values: dict, sources: dict, not_decoded: dict | None = None) -> dict:
    """A checked document from nested ``values`` and ``sources`` keyed by ``"facts/..."`` paths."""
    texts = {key: (s.text() if isinstance(s, Source) else s) for key, s in sources.items()}
    if not_decoded:
        texts[NOT_DECODED] = dict(not_decoded)
    return check({"schema": SCHEMA, "facts": {"target": target, **values}, "sources": texts})


def _canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class HardwareFacts:
    """The facts document the library resolves references in, and where each value came from."""

    document: dict
    origin: dict

    @property
    def target(self) -> str:
        return self.document["facts"]["target"]

    @property
    def facts(self) -> dict:
        return self.document["facts"]

    @property
    def provenance(self) -> dict[tuple, Source]:
        return {tuple(int(p) if p.isdigit() else p for p in key.split("/")): Source.parse(text)
                for key, text in self.document["sources"].items() if key != NOT_DECODED}

    @property
    def not_decoded(self) -> dict[str, str]:
        """Described instructions the RTL never decodes, with the reason; they have no entry."""
        return dict(self.document["sources"].get(NOT_DECODED, {}))

    def source(self, path) -> Source:
        return Source.parse(self.document["sources"][_key(path)])

    @property
    def bytes(self) -> bytes:
        return _canonical(self.document)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.bytes).hexdigest()

    def write(self, path) -> Path:
        path = Path(path)
        path.write_bytes(self.bytes)
        return path


class _Table:
    def __init__(self):
        self.values: dict = {}
        self.sources: dict[str, Source] = {}
        self.not_decoded: dict[str, str] = {}

    def put(self, path, value, source: Source):
        if type(value) is not int or value < 0:
            raise ValueError(f"{_key(path)}: a hardware value must be a nonnegative integer, not {value!r}")
        node = self.values
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = value
        self.sources[_key(("facts", *path))] = source

    def nested(self):
        """The values, with each mapping keyed 0..n-1 by integers written as a list."""

        def convert(value):
            if not isinstance(value, dict):
                return value
            items = {key: convert(item) for key, item in value.items()}
            if items and all(type(key) is int for key in items):
                if sorted(items) != list(range(len(items))):
                    raise ValueError("hardware fact lists must be dense")
                return [items[index] for index in range(len(items))]
            return items

        return convert(self.values)

    def both(self, path, spec_value, spec_path, rtl_value, fact, rtl=None):
        """Record a value both sources state; they must agree."""
        if rtl_value is None:
            self.put(path, spec_value, Source(spec=spec_path))
            return
        if spec_value != rtl_value:
            raise FactDisagreement(
                f"{_key(path)}: the design states {spec_value} ({spec_path}) but RTL fact {fact} "
                f"states {rtl_value}" + (f" ({rtl})" if rtl else ""))
        self.put(path, spec_value, Source(spec=spec_path, fact=fact, rtl=rtl))


def _citation(fact) -> str | None:
    """The first authored source line behind ``fact``; a generated FIRRTL line only as a fallback."""
    refs = [ref for evidence in fact.evidence for ref in evidence.rtl]
    authored = [ref for ref in refs if not ref.generated]
    chosen = (authored or refs)[:1]
    return str(chosen[0]) if chosen else None


def _checked_store(fact):
    """Check physical slices before using a bank count or citing a storage word."""
    v = fact.value
    for field in ("width", "depth", "banks", "instances"):
        if type(v.get(field)) is not int or v[field] < 1:
            raise FactDisagreement(f"{fact.id}: invalid {field}")
    slices = v.get("slices", 1)
    if type(slices) is not int or slices <= 0 or v["width"] % slices:
        raise FactDisagreement(f"{fact.id}: invalid word slices")
    capacity = v["width"] * v["depth"]
    if "total_bytes" in v and (type(v["total_bytes"]) is not int
                              or v["total_bytes"] * 8 != capacity * v["banks"] * v["instances"]):
        raise FactDisagreement(f"{fact.id}: inconsistent row and bank geometry or bank capacity")
    if "bytes_per_bank" in v:
        size = v["bytes_per_bank"]
        if type(size) is not int or size * 8 != capacity:
            raise FactDisagreement(f"{fact.id}: inconsistent bank capacity")
    for item in fact.evidence:
        if (not all(isinstance(x, str) and x.strip() for x in (item.module, item.ir))
                or item.module != v.get("module", item.module)):
            raise FactDisagreement(f"{fact.id}: missing or inconsistent storage evidence")

    # The extractor records up to eight instance paths and the first word's
    # constituent seq.firmem operations, followed by optional write ports.
    if "paths" in v or "ports_per_bank" in v or any('"seq.firmem"(' in item.ir for item in fact.evidence):
        if missing := {"paths", "slices", "total_bytes", "bytes_per_bank"} - v.keys():
            raise FactDisagreement(f"{fact.id}: missing storage fields {sorted(missing)}")
        paths = v["paths"]
        if (not isinstance(paths, list) or len(paths) != min(8, v["instances"])
                or not all(isinstance(s, str) and s.strip() for s in paths) or len(set(paths)) != len(paths)
                or any(item.instance != paths[0] for item in fact.evidence)):
            raise FactDisagreement(f"{fact.id}: inconsistent storage instance paths")
        if fact.id != f"storage.{v.get('module')}.{v.get('memory')}":
            raise FactDisagreement(f"{fact.id}: inconsistent storage identity")
        parts = [item.ir for item in fact.evidence if '"seq.firmem"(' in item.ir]
        shape = (v["depth"], v["width"] // slices)
        if len(set(parts)) != slices or len(parts) != slices:
            raise FactDisagreement(f"{fact.id}: missing or duplicate word slice evidence")
        for part in parts:
            match = re.search(r"-> !seq\.firmem<(\d+) x (\d+)[,>]", part)
            if not match or tuple(map(int, match.groups())) != shape:
                raise FactDisagreement(f"{fact.id}: storage shape differs from IR")
    return fact


def storage_fact(memory: dict, facts):
    """Never substitute a similarly sized store for an explicitly named memory."""
    if facts is None:
        return None
    if fact_id := memory.get("rtl_fact"):
        matches = [f for f in facts.facts if f.id == fact_id]
        if not matches:
            return None
        if len(matches) != 1 or matches[0].kind != "storage":
            raise FactDisagreement(f"{fact_id}: expected one RTL storage fact")
        return _checked_store(matches[0])
    stores = [f for f in facts.of_kind("storage")
              if f.value.get("authored") and f.value.get("total_bytes") == memory["bytes"]
              and (memory["banks"] is None or f.value["banks"] * f.value["instances"] == memory["banks"])]
    return _checked_store(stores[0]) if len(stores) == 1 else None


def register_views(software: dict) -> set[str]:
    """Tensor ports in a register operation are views of one file, not separate stores."""
    return {
        name for row in software.get("indexed", {}).values() if row.get("registers")
        for name in (*row["inputs"], row["output"])
    }


def check_storage_ids(software: dict, facts=None) -> None:
    """An RTL allocation has one owner, even when a port was matched by geometry."""
    owners: dict[str, str] = {}
    views = register_views(software) if facts is not None else set()
    for group in ("memories", "storage_resources"):
        for name, row in software.get(group, {}).items():
            identity = row.get("rtl_fact")
            if not identity and facts is not None and name not in views:
                match = storage_fact(row, facts)
                identity = match.id if match else None
            if identity:
                if identity in owners:
                    raise FactDisagreement(f"{name} and {owners[identity]} both claim {identity}")
                owners[identity] = name


def _storage_resources(table: _Table, design, facts):
    """Bind physical resources by explicit identity, even if other memories have the same size."""
    for name, resource in design.software.get("storage_resources", {}).items():
        path = ("storage_resources", name)
        base = f"sw.storage_resources.{name}"
        rows = resource["bytes"] // (resource["banks"] * resource["row_bytes"])
        if facts is None:
            for field in ("bytes", "banks", "row_bytes"):
                table.put((*path, field), resource[field], Source(spec=f"{base}.{field}"))
            table.put((*path, "rows_per_bank"), rows, Source(spec=base))
            continue
        fact_id = resource["rtl_fact"]
        try:
            fact = facts.get(fact_id)
        except KeyError:
            raise FactDisagreement(f"{base}: missing required RTL storage fact {fact_id}") from None
        if fact.kind != "storage":
            raise FactDisagreement(f"{base}: RTL fact {fact_id} has kind {fact.kind!r}; expected storage")
        if sum(f.id == fact_id for f in facts.facts) != 1:
            raise FactDisagreement(f"{base}: expected one RTL storage fact {fact_id}")
        value = _checked_store(fact).value
        if "total_bytes" not in value:
            raise FactDisagreement(f"{fact.id}: missing total capacity")
        rtl = _citation(fact)
        if value["width"] % 8:
            raise FactDisagreement(f"{base}: RTL fact {fact_id} has non-byte storage words ({value['width']} bits)")
        for field, observed in (
            ("bytes", value["total_bytes"]),
            ("banks", value["banks"] * value["instances"]),
            ("row_bytes", value["width"] // 8),
        ):
            table.both((*path, field), resource[field], f"{base}.{field}", observed, fact_id, rtl)
        table.both((*path, "rows_per_bank"), rows, base, value["depth"], fact_id, rtl)


def storage_resource_provenance(design, facts) -> dict[str, str]:
    """Check physical resources and return the source of each fact for a schedule machine."""
    table = _Table()
    _storage_resources(table, design, facts)
    return {path.removeprefix("facts/").replace("/", "."): source.text()
            for path, source in table.sources.items()}


def _stationary_array(computes, k: int, n: int):
    """The compute fact of ``k`` rows and ``n`` columns that a stationary block maps onto, or None.

    The leading two dimensions of a compute array are its rows and columns. Further dimensions
    are units inside one processing element: a mesh of 16 x 16 PEs of 2 x 2 multipliers has
    shape [16, 16, 2, 2]. Prefer an exact two-dimensional match. Never
    choose a PE array based on its position in the extraction report.
    """
    arrays = [f for f in computes if list(f.value.get("shape") or ())[:2] == [k, n]]
    candidates = [f for f in arrays if len(f.value["shape"]) == 2] or arrays
    if len(candidates) > 1:
        names = ", ".join(sorted(f.id for f in candidates))
        raise FactDisagreement(f"ambiguous stationary array for {k}x{n}: {names}")
    return candidates[0] if candidates else None


def _operand_port_bits(fact):
    """The common width of the array unit's ``*_a`` and ``*_b`` input ports, or None."""
    widths = {port["width"] for port in fact.value.get("unit_ports") or ()
              if port.get("direction") == "input" and port["name"].endswith(("_a", "_b"))}
    return widths.pop() if len(widths) == 1 else None


def _memories(table: _Table, design, facts):
    formats = design.numerics["formats"]
    views = register_views(design.software)
    for name, declared in design.software["memories"].items():
        if name in views:
            continue
        memory = design.memory(name)
        base = f"sw.memories.{name}"
        storage = storage_fact(memory, facts)
        rtl = _citation(storage) if storage else None
        if storage and "total_bytes" not in storage.value:
            raise FactDisagreement(f"{storage.id}: missing total capacity")
        width = storage.value["width"] if storage else None
        table.both(("memories", name, "bytes"), memory["bytes"], base + ".bytes",
                   storage.value["total_bytes"] if storage else None, storage and storage.id, rtl)
        if storage and width is not None:
            banks = storage.value["banks"] * storage.value["instances"]
            if width % 8 or banks * storage.value["depth"] * width != memory["bytes"] * 8:
                raise FactDisagreement(f"memories/{name}: inconsistent row and bank geometry in {storage.id}")
            if memory["banks"] is not None and banks != memory["banks"]:
                raise FactDisagreement(f"memories/{name}/banks: the design states {memory['banks']}, "
                                       f"but {storage.id} has {banks}")
        table.both(("memories", name, "row_bytes"), memory["row_bytes"], base + ".row_elements*format.bits",
                   width // 8 if width else None, storage and storage.id, rtl)
        element = width // declared["row_elements"] if width and width % declared["row_elements"] == 0 else None
        table.both(("memories", name, "element_bits"), formats[declared["format"]]["bits"],
                   f"nums.formats.{declared['format']}.bits", element, storage and storage.id, rtl)
        unit = declared["address_unit"]
        if unit["kind"] == "local_row" and unit["bytes"] == memory["row_bytes"]:
            table.put(("memories", name, "alignment_rows"), 1, Source(spec=base + ".address_unit"))


def _mappings(table: _Table, design, facts):
    formats = design.numerics["formats"]
    computes = facts.of_kind("compute") if facts is not None else []
    for name, mapping in design.software["mappings"].items():
        base = f"sw.mappings.{name}"
        m, n, k = mapping["tile"]
        table.put(("mappings", name, "tile", "m"), m, Source(spec=base + ".tile[0]"))
        array = None
        if computes and "rhs" in (mapping.get("retained_inputs") or ()):
            array = _stationary_array(computes, k, n)
            if array is None:
                shapes = sorted({tuple(f.value.get("shape") or ()) for f in computes})
                raise FactDisagreement(
                    f"mappings/{name}/tile: the design's stationary block is {k}x{n} ({base}.tile) but no RTL "
                    f"compute array has {k} rows and {n} columns; the RTL compute arrays are {shapes} "
                    f"({', '.join(f.id for f in computes)})")
        rtl = _citation(array) if array else None
        rows, cols = (array.value["shape"][:2] if array else (None, None))
        table.both(("mappings", name, "tile", "k"), k, base + ".tile[2]", rows, array and array.id, rtl)
        table.both(("mappings", name, "tile", "n"), n, base + ".tile[1]", cols, array and array.id, rtl)
        reduction = design.numerics["reductions"][mapping["reduction"]]
        # The units of an array with inner dimensions are parts of one PE, and their ports need not
        # carry a whole operand: only a two-dimensional array's unit ports give the operand width.
        ports = _operand_port_bits(array) if array and len(array.value["shape"]) == 2 else None
        for role, key in (("lhs", "operand"), ("rhs", "operand"), ("accumulator", "accumulator"),
                          ("result", "result")):
            fmt = reduction[key]
            spec_path = f"nums.formats.{fmt}.bits"
            if role in ("lhs", "rhs"):
                table.both(("mappings", name, "element_bits", role), formats[fmt]["bits"], spec_path, ports,
                           array and array.id, rtl)
            else:
                table.put(("mappings", name, "element_bits", role), formats[fmt]["bits"], Source(spec=spec_path))
        for field, (value, where) in partials.derive(design, name).items():
            table.put(("mappings", name, "partials", field), value, Source(spec=where))
        for field, value in design.software.get("timing", {}).get("mappings", {}).get(name, {}).items():
            if type(value) is int:
                table.put(("mappings", name, "timing", field), value, Source(spec=f"sw.timing.mappings.{name}.{field}"))


def _readouts(table: _Table, design):
    formats = design.numerics["formats"]
    for name, readout in (design.numerics.get("readouts") or {}).items():
        table.put(("readouts", name, "bits"), formats[readout["output"]]["bits"],
                  Source(spec=f"nums.readouts.{name}.output"))


def _transfers(table: _Table, design):
    for name, mover in design.software["transfers"].items():
        for direction in TRANSFER_DIRECTIONS:
            for field in TRANSFER_LIMITS:
                table.put(("transfers", name, direction, field), mover[direction][field],
                          Source(spec=f"sw.transfers.{name}.{direction}.{field}"))
        if "channels" in mover:
            table.put(("transfers", name, "channels"), mover["channels"], Source(spec=f"sw.transfers.{name}.channels"))


def _runs(mask: int, width: int):
    offset = 0
    while offset < width:
        if mask >> offset & 1:
            start = offset
            while offset < width and mask >> offset & 1:
                offset += 1
            yield start, offset - start
        else:
            offset += 1


def command_patterns(fact) -> dict[str, tuple[int, int]]:
    """Check each CIRCT equality and its optional contiguous slice value before using either."""
    width = fact.value.get("field_width")
    if type(width) is not int or width < 1:
        raise FactDisagreement(f"{fact.id}: missing or invalid RTL selector width")
    patterns = {}
    for entry in fact.value.get("entries", ()):
        if entry["compare"] != "==":
            continue
        text = entry["pattern"]
        if not isinstance(text, str) or not re.fullmatch(r"b[01?]+", text):
            raise FactDisagreement(f"{fact.id}: invalid {width}-bit selector pattern")
        if len(text) != width + 1:
            raise FactDisagreement(f"{fact.id}: RTL selector width {width} disagrees with selector pattern {text}")
        mask = int(re.sub("[01]", "1", text[1:]).replace("?", "0"), 2)
        match = int(text[1:].replace("?", "0"), 2)
        if not mask or text in patterns:
            raise FactDisagreement(f"{fact.id}: duplicate or unconstrained selector pattern {text}")
        if entry.get("value") is not None:
            runs = list(_runs(mask, width))
            value = entry["value"]
            if len(runs) != 1 or type(value) is not int or value != match >> runs[0][0]:
                raise FactDisagreement(f"{fact.id}: selector value disagrees with {text}")
        patterns[text] = mask, match
    seen = set()
    for row in fact.value.get("accepted", ()):
        value = row["value"]
        if type(value) is not int or value < 0 or value.bit_length() > width or value in seen:
            raise FactDisagreement(f"{fact.id}: duplicate or invalid accepted selector {value}")
        seen.add(value)
    return patterns


def _decoded_runs(design, facts):
    """``{(offset, width): (fact, accepted)}`` for each RTL decoded field that a spec bit run is.

    A command fact speaks to a run of fixed instruction bits when its field width equals the
    run's, the run takes at least two values across the instructions, and RTL accepts at least
    one of them. A run that takes a single value cannot be told apart from another of the same
    width, and a run whose values RTL never accepts is a different field.
    """
    runs: dict = {}
    for row in design.isa["instructions"]:
        for start, width in _runs(row["mask"], row["width"]):
            runs.setdefault((start, width), set()).add(row["match"] >> start & ((1 << width) - 1))
    found = {}
    for fact in (facts.of_kind("command") if facts is not None else ()):
        command_patterns(fact)
        accepted = {entry["value"]: entry for entry in fact.value.get("accepted") or ()}
        speaking = [run for run, values in runs.items()
                    if run[1] == fact.value["field_width"] and len(values) > 1 and values & set(accepted)]
        if len(speaking) == 1:
            if speaking[0] in found:
                raise FactDisagreement(f"{fact.id}: ambiguous command evidence for bits {speaking[0]}")
            found[speaking[0]] = (fact, accepted)
    return found


def _defined_at(facts, fact, value):
    """The Scala line that names ``value`` of ``fact``'s field, from the decode facts of the same signal."""
    for decode in facts.of_kind("decode"):
        if decode.value.get("source") == fact.value.get("source"):
            for entry in decode.value.get("entries") or ():
                if entry.get("value") == value and entry.get("defined_at"):
                    return entry["defined_at"]
    return _citation(fact)


def _undecoded(name, base, row, decoded):
    """Why RTL never decodes instruction ``row``, or None when it does (or does not speak to it).

    Raises when the RTL decodes an entry of the same name with a different value in a field
    the design fixes: that is a different encoding, not a missing one.
    """
    for start, width in _runs(row["mask"], row["width"]):
        if (start, width) not in decoded:
            continue
        fact, accepted = decoded[(start, width)]
        value = row["match"] >> start & ((1 << width) - 1)
        named = sorted(v for v, entry in accepted.items() if entry.get("name") == name)
        if named and value not in named:
            raise FactDisagreement(
                f"instructions/{name}/fixed: the design encodes {name} with {value} in bits "
                f"[{start + width - 1}:{start}] ({base}.match) but RTL fact {fact.id} decodes {name} as {named}")
        if value not in accepted:
            return (f"described with {value} in bits [{start + width - 1}:{start}] ({base}.match); "
                    f"RTL fact {fact.id} never accepts it in that field")
    return None


def _instructions(table: _Table, design, facts):
    table.put(("isa", "xlen"), design.isa["xlen"], Source(spec="isa.xlen"))
    decoded = _decoded_runs(design, facts)
    registers = {fact.value["source"].rsplit("_", 1)[-1]: fact
                 for fact in (facts.of_kind("command") if facts is not None else ())
                 if not fact.value.get("accepted") and "_" in fact.value.get("source", "")}
    for row in design.isa["instructions"]:
        name, base = row["id"], f"isa.instructions[{row['id']}]"
        reason = _undecoded(name, base, row, decoded)
        if reason is not None:
            disabled = [p["requirement"] for p in row.get("payloads") or ()
                        if p.get("availability") == "disabled" and p.get("requirement")]
            table.not_decoded[name] = reason + "".join(f"; the design marks it disabled: {r}" for r in disabled[:1])
            continue
        table.put(("instructions", name, "width"), row["width"], Source(spec=base + ".width"))
        for field in row["operands"]:
            for key in ("offset", "width"):
                table.put(("instructions", name, "fields", field["name"], key), field[key],
                          Source(spec=f"{base}.operands[{field['name']}].{key}"))
        for index, (start, width) in enumerate(_runs(row["mask"], row["width"])):
            path = ("instructions", name, "fixed", index)
            table.put((*path, "offset"), start, Source(spec=base + ".mask"))
            table.put((*path, "width"), width, Source(spec=base + ".mask"))
            value = row["match"] >> start & ((1 << width) - 1)
            if (start, width) in decoded:
                fact, accepted = decoded[(start, width)]
                table.put((*path, "value"), value,
                          Source(spec=base + ".match", fact=fact.id, rtl=_defined_at(facts, fact, value)))
            else:
                table.put((*path, "value"), value, Source(spec=base + ".match"))
        for payload in row.get("payloads") or ():
            for register in payload["registers"]:
                port = ("instructions", name, "payloads", payload["name"], register["register"])
                spec = f"{base}.payloads[{payload['name']}].{register['register']}"
                fact = registers.get(register["register"])
                table.both((*port, "width"), register["width"], spec + ".width",
                           fact.value["field_width"] if fact else None, fact and fact.id,
                           _citation(fact) if fact else None)
                for field in register["fields"]:
                    for key in ("offset", "width", "maximum"):
                        if key in field:
                            table.put((*port, "fields", field["name"], key), field[key],
                                      Source(spec=f"{spec}.fields[{field['name']}].{key}"))


def derive(design, factset=None) -> HardwareFacts:
    """Compare design declarations and RTL evidence for the selected design and top."""
    if factset is not None:
        check_identity(design, factset)
    check_storage_ids(design.software, factset)
    table = _Table()
    _memories(table, design, factset)
    _storage_resources(table, design, factset)
    _mappings(table, design, factset)
    _readouts(table, design)
    _transfers(table, design)
    _instructions(table, design, factset)
    origin = {"design": design.sha256}
    if factset is not None:
        origin["rtl"] = f"{factset.design}:{factset.top}"
        origin["rtl_sha256"] = factset.digest()
    return HardwareFacts(document(design.name, table.nested(), table.sources, table.not_decoded), origin)


def check_identity(design, factset) -> None:
    """Bind external facts to exactly the design and top declared in the trusted package."""
    if design.rtl is None:
        raise FactDisagreement(f"{design.name}: no CIRCT declaration for external RTL facts")
    if (factset.design, factset.top) != design.rtl:
        name, top = design.rtl
        raise FactDisagreement(f"{design.name}: expected RTL {name}:{top}, got {factset.design}:{factset.top}")


def load(design_dir, facts_dir=None) -> HardwareFacts:
    """:func:`derive` from a design directory and an optional ``merlin circt`` output directory."""
    from merlin.tools.circt.facts import FactSet

    from ..io import load_design

    design = load_design(design_dir)
    factset = FactSet.read(Path(facts_dir) / "facts.json") if facts_dir is not None else None
    facts = derive(design, factset)
    origin = {**facts.origin, "design_dir": str(Path(design_dir).resolve())}
    if facts_dir is not None:
        origin["facts_dir"] = str(Path(facts_dir).resolve())
    return HardwareFacts(facts.document, origin)


__all__ = ["SCHEMA", "FactDisagreement", "HardwareFacts", "Source", "check", "derive", "document", "load",
           "storage_resource_provenance"]
