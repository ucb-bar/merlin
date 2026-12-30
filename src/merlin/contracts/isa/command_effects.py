"""Typed target command effects, qualified against declared storage and RTL."""

from dataclasses import dataclass, replace
from math import prod

from merlin.contracts.isa.access import LocalTiles, RowBands, WindowCopies
from merlin.contracts.isa.effect_expression import EffectError, Expr
from merlin.contracts.isa.effect_memory import LocalAddresses, LocalMemory, constants


@dataclass(frozen=True)
class LocalAccess:
    field: str
    row: Expr
    rows: Expr
    columns: Expr
    select: Expr
    garbage: Expr
    row_stride: Expr | None = None
    when: Expr | None = None
    transposed: Expr | None = None
    window: tuple[WindowCopies, Expr] | None = None

    @classmethod
    def compile(cls, field, local, names, *, row_stride=None, when=None, transposed=None):
        absent = " and ".join(f"{field}{suffix} == {value}" for suffix, value in local.sentinel.items())
        return cls(field, *(Expr(field + suffix, names) for suffix in
                            (local.row, "_rows", "_columns", local.select)), Expr(absent or "0", names),
                   row_stride=row_stride, when=when, transposed=transposed)

    def evaluate(self, env, memories, *, block_stride=None):
        garbage = self.garbage(env)
        if garbage == 1:
            return []
        if self.when is not None:
            enabled = self.when(env)
            if enabled is None:
                raise EffectError(f"unknown access condition for {self.field}")
            if not enabled:
                return []
        row, rows, columns, index = (expr(env) for expr in (self.row, self.rows, self.columns, self.select))
        if (garbage != 0 or index is None or not 0 <= index < len(memories)
                or row is None or rows is None or columns is None):
            raise EffectError(f"unknown storage operand {self.field}")
        memory = memories[index]
        if self.transposed is not None:
            transpose = self.transposed(env)
            if transpose is None:
                raise EffectError(f"unknown transpose mode for {self.field}")
            if transpose:
                rows, columns = columns, rows
        width = memory.row_bytes * 8 // memory.element_bits
        stride = self.row_stride(env) if self.row_stride is not None else 1
        if stride is None or stride < 1:
            raise EffectError(f"unknown or invalid row stride for {self.field}")
        try:
            tiles = LocalTiles(row, rows, columns, memory.rows, width, block_stride)
            if self.window is not None:
                shape, count = self.window
                repeats = count(env)
                if repeats is None or repeats < 0:
                    raise ValueError("unknown or invalid window copy count")
                if repeats > 1:
                    if stride != 1 or index != 0:
                        raise ValueError("window copies require contiguous operand rows")
                    return [dict(field=self.field, memory=memory.name, rows=[lo, hi], column_start=start,
                                 columns=columns, storage_fact=memory.storage)
                            for lo, hi, start in shape.intervals(tiles, repeats)]
            if stride != 1:
                if tiles.blocks != 1 or row + (rows - 1) * stride >= memory.rows:
                    raise ValueError("strided access exceeds one block or local storage")
                return [{"field": self.field, "memory": memory.name, "rows": [r, r + 1],
                         "columns": columns, "storage_fact": memory.storage}
                        for r in range(row, row + rows * stride, stride)]
        except ValueError as error:
            raise EffectError(f"{self.field} in {memory.name}: {error}") from error
        return [{"field": self.field, "memory": memory.name, "rows": [first, end],
                 "columns": used, "storage_fact": memory.storage}
                for first, end, used in tiles.intervals()]


@dataclass(frozen=True)
class RegionAccess:
    """An explicitly named target storage region, including register files."""

    memory: LocalMemory
    row: Expr
    rows: Expr
    columns: Expr
    bands: tuple[Expr, Expr] | None = None

    def evaluate(self, env, memories, *, block_stride=None):
        first, count, width = (term(env) for term in (self.row, self.rows, self.columns))
        mem = self.memory
        if None in (first, count, width):
            raise EffectError(f"unresolved or out-of-range {mem.name} region")
        try:
            tile = LocalTiles(first, count, width, mem.rows, mem.row_bytes * 8 // mem.element_bits)
            if self.bands:
                height, pitch = (expr(env) for expr in self.bands)
                if not height or count % height:
                    raise ValueError("unknown or non-integral row bands")
                layout = RowBands(height, count // height, pitch)
                if first + layout.capacity > mem.rows:
                    raise ValueError("banded tile exceeds storage depth")
                return [{"field": self.row.text, "memory": mem.name, "rows": [lo, hi],
                         "columns": width, **_storage_evidence(mem)} for lo, hi in layout.intervals(first)]
        except ValueError as error:
            raise EffectError(f"unresolved or out-of-range {mem.name} region: {error}") from error
        return [{"field": self.row.text, "memory": mem.name, "rows": [lo, hi],
                 "columns": columns, **_storage_evidence(mem)}
                for lo, hi, columns in tile.intervals()]


@dataclass(frozen=True)
class RegisterAccess:
    """An ISA register operand viewed as whole rows in checked target storage."""

    memory: LocalMemory
    field: str
    span: int
    rows: int
    lower: int
    upper: int
    step: int
    operand_fact: str
    wraps: bool = False
    wait_for_readers: bool = True

    def evaluate(self, env, memories, *, block_stride=None):
        index = env.get(self.field)
        if index is None or not self.lower <= index <= self.upper or index % self.step:
            raise EffectError(f"{self.field}: unresolved or illegal {self.memory.name} register group")
        start, end = index * self.rows, (index + self.span) * self.rows
        limit = self.memory.rows
        if end > limit and (not self.wraps or self.span * self.rows > limit):
            raise EffectError(f"{self.field}: {self.memory.name} register group crosses the storage boundary")
        intervals = [(start, end)] if end <= limit else [(start, limit), (0, end - limit)]
        columns = self.memory.row_bytes
        return [{"field": self.field, "memory": self.memory.name, "rows": [lo, hi],
                 **({} if self.wait_for_readers else {"wait_for_readers": False}),
                 "columns": columns, "operand_fact": self.operand_fact, **_storage_evidence(self.memory)}
                for lo, hi in intervals]


def _storage_evidence(memory):
    result = ({"storage_fact": memory.storage} if isinstance(memory.storage, str)
              else {"storage_facts": list(memory.storage)})
    if memory.instance is not None:
        result["storage_instance"] = memory.instance
    return result


def effect_memories(doc, design, facts, *, missing: dict[str, tuple[str, ...]] | None = None):
    """Bind named row spaces to a checked set of RTL memories and spec dimensions."""
    result = {}
    available = {fact.id for fact in facts.facts}
    for name, row in doc.items():
        if (design is None or not {"rtl", "row_bytes"} <= row.keys()
                or row.keys() - {"rtl", "rows", "row_bytes", "instance", "allow_missing"}
                or type(row.get("allow_missing", False)) is not bool):
            raise EffectError(f"{name}: expected a spec-derived width and checked RTL storage facts")
        identities = row["rtl"]
        if isinstance(identities, str):
            identities = [identities]
        if (not isinstance(identities, list) or not identities
                or any(not isinstance(identity, str) for identity in identities)
                or len(set(identities)) != len(identities)):
            raise EffectError(f"{name}: expected distinct storage facts")
        env = constants(design)
        rows = Expr(row["rows"], set(env))(env) if "rows" in row else None
        width = Expr(row["row_bytes"], set(env))(env)
        instance = row.get("instance")
        if row.get("allow_missing") and available.isdisjoint(identities):
            if missing is not None:
                missing[name] = tuple(identities)
            result[name] = None
            continue
        if absent := sorted(set(identities) - available):
            raise EffectError(f"{name}: missing required RTL storage facts {', '.join(absent)}")
        fact_rows = [facts.get(identity) for identity in identities]
        if all(fact.kind == "register_array" for fact in fact_rows):
            arrays = [fact.value for fact in fact_rows]
            # A scalar register is one row. Nested arrays use their last index as the lane.
            geometry = [(prod(shape[:-1]), shape[-1] * array["element_bits"]) if len(shape) > 1
                        else (shape[0], array["element_bits"])
                        for array in arrays if (shape := array["shape"])]
            actual_rows = sum(count for count, _ in geometry)
            if (instance is not None or not width
                    or len({array["instance"] for array in arrays}) != 1
                    or len(geometry) != len(arrays) or any(bits != width * 8 for _, bits in geometry)
                    or ("rows" in row and rows != actual_rows)):
                raise EffectError(f"{name}: spec-derived rows/width disagree with RTL registers")
            result[name] = LocalMemory(name, actual_rows, 1, actual_rows, width, 8, tuple(identities), arrays[0]["instance"])
            continue
        if any(fact.kind != "storage" for fact in fact_rows):
            raise EffectError(f"{name}: expected RTL storage facts")
        storages = [fact.value for fact in fact_rows]
        if instance is not None and any(instance not in storage["paths"] for storage in storages):
            raise EffectError(f"{name}: no RTL storage at {instance}")
        depth = storages[0]["depth"]
        banks = sum((1 if instance is not None else storage["instances"]) * storage["banks"] for storage in storages)
        if (rows is None or width is None or rows != banks * depth
                or any(depth != storage["depth"] or width * 8 != storage["width"] for storage in storages)):
            raise EffectError(f"{name}: spec-derived rows/width disagree with RTL storage")
        storage = identities[0] if len(identities) == 1 else tuple(identities)
        result[name] = LocalMemory(name, rows, banks, depth, width, 8, storage, instance)
    return result


def _spec_registers(name, layout, bindings, memories, constants, operand_slices, scope):
    reads, writes, used, missing = [], [], set(), set()
    if not layout.register_operands or not isinstance(bindings, dict) or not bindings:
        raise EffectError(f"{name}: register effects require an ISA layout and register files")
    for operand in layout.register_operands:
        register_file = operand["register_file"]
        if register_file not in bindings:
            if scope != "operand_only":
                raise EffectError(f"{name}: no effect storage for register file {register_file}")
            missing.add(register_file)
            continue
        binding = bindings[register_file]
        if not isinstance(binding, dict) or binding.keys() != {"memory", "rows"}:
            raise EffectError(f"{name}: register file {register_file} needs storage and rows per register")
        used.add(register_file)
        memory = memories[binding["memory"]]
        if memory is None:
            # Only explicitly optional RTL selections can yield a missing memory.
            missing.add(register_file)
            continue
        rows = Expr(binding["rows"], set(constants))(constants)
        domain = operand["domain"]
        bits = operand["width"]
        if (domain is None or (operand["offset"], bits) not in operand_slices
                or (domain["offset"], domain["width"], domain.get("unit")) != (operand["offset"], bits, register_file)
                or operand.get("enable") is not None or operand.get("hardwired_zero")
                or rows is None or rows <= 0 or (1 << bits) * rows != memory.rows):
            raise EffectError(f"{name}: no compatible ISA/RTL layout for {register_file}.{operand['field']}")
        lo, hi = domain.get("minimum", 0), domain.get("maximum", (1 << bits) - 1)
        state = operand.get("state") or {}
        wraps = state.get("wraps") is True
        if wraps and (state["count"], state["rows"]) != (1 << bits, rows):
            raise EffectError(f"{name}: wrapping register file {register_file} disagrees with RTL geometry")
        access = RegisterAccess(memory, operand["field"], operand["span"], rows, lo, hi,
                                domain.get("step", 1), operand_slices[operand["offset"], bits], wraps,
                                operand.get("wait_for_readers", True))
        if "read" in operand["access"]:
            reads.append(access)
        if "write" in operand["access"]:
            writes.append(access)
    if used != bindings.keys():
        raise EffectError(f"{name}: unused register file effect binding")
    return tuple(reads), tuple(writes), tuple(sorted(missing))


@dataclass(frozen=True)
class CommandEffect:
    reads: tuple[LocalAccess | RegionAccess | RegisterAccess, ...]
    writes: tuple[LocalAccess | RegionAccess | RegisterAccess, ...]
    copy_fields: tuple[Expr, ...]
    requires: Expr | None
    local: LocalAddresses | None
    block_stride: Expr | None
    copy_when: Expr | None
    host_write: bool
    scope: str | None = None
    completes: Expr | None = None
    issues: Expr | None = None
    unmodeled_register_files: tuple[str, ...] = ()
    missing_storage_facts: tuple[str, ...] = ()
    accumulate_when: Expr | None = None

    def evaluate(self, env, relative, host_reads, host_writes):
        if self.requires is not None and not self.requires(env):
            return {"unknown": f"effect requires {self.requires.text}"}
        try:
            memories = self.local.memories if self.local is not None else ()
            reads = [region for access in self.reads for region in access.evaluate(env, memories)]
            stride = self.block_stride(env) if self.block_stride is not None else None
            writes = [region for access in self.writes
                      for region in access.evaluate(env, memories, block_stride=stride)]
        except EffectError as error:
            return {"unknown": str(error)}
        if self.accumulate_when is not None:
            adds = self.accumulate_when(env)
            if adds is None:
                return {"unknown": "unresolved accumulation selector"}
            if adds:
                # Every block reads the same lanes it overwrites, including a short last block.
                reads.extend(dict(region) for region in writes)
        result = {"local_reads": reads, "local_writes": writes,
                  "host_writes": host_writes if self.host_write and host_writes is not None else {"ranges": []}}
        if self.scope is not None:
            result["scope"] = self.scope
        if self.unmodeled_register_files:
            result["unmodeled_register_files"] = list(self.unmodeled_register_files)
        if self.missing_storage_facts:
            result["missing_storage_facts"] = list(self.missing_storage_facts)
        if self.completes is not None:
            channel = self.completes(env)
            if channel is None:
                return {"unknown": "unknown completion channel"}
            result["completes"] = channel
        if self.issues is not None:
            channel = self.issues(env)
            if channel is None:
                return {"unknown": "unknown transfer channel"}
            result["issues"] = channel
        copies = 1 if self.copy_when is None else self.copy_when(env)
        if any("column_start" in r for r in writes):
            return result  # A scatter is never evidence for a whole-row copy.
        if self.copy_fields and copies != 0:
            configuration = {expr.text: expr(env) for expr in self.copy_fields}
            if (copies is None or reads or not writes or not host_reads or not host_reads.get("ranges")
                    or host_reads.get("relative_to") or any(v is None for v in configuration.values())
                    or relative & configuration.keys()):
                result["copy_unknown"] = (host_reads or {}).get("unbounded", "unknown or unsupported copy operands")
            else:
                result["copy"] = {"host_ranges": host_reads["ranges"],
                                  "configuration": {name.rsplit(".", 1)[-1]: value
                                                    for name, value in configuration.items()}}
        return result


def command_effects(doc, local, layouts, common, host_reads, host_writes, named_memories, *, operand_slices,
                    spec_constants, missing_storage: dict[str, tuple[str, ...]] | None = None):
    """Bind effect declarations to operands and fields the joined target can decode."""
    valid = {"reads", "writes", "copy_fields", "requires", "block_stride", "copy_when", "host_write",
             "scope", "completes", "issues", "register_files", "accumulate_when", "window"}
    result = {}
    for name, row in doc.items():
        if name not in layouts or not isinstance(row, dict) or row.keys() - valid:
            raise EffectError(f"invalid command effect declaration for {name!r}")
        names = common | set(layouts[name].registers) | {field["name"] for field in layouts[name].fields}

        def access(field):
            if isinstance(field, str) and local is not None:
                return LocalAccess.compile(field, local, names)
            if (isinstance(field, dict) and {"field", "row_stride"} <= field.keys()
                    and field.keys() <= {"field", "row_stride", "when", "transposed"}
                    and local is not None and isinstance(field["field"], str)):
                expressions = {k: Expr(v, names) for k, v in field.items() if k != "field"}
                return LocalAccess.compile(field["field"], local, names, **expressions)
            region = {"memory", "row", "rows", "columns"}
            if isinstance(field, dict) and set(field) in (region, region | {"band_height", "band_pitch"}):
                memory = named_memories[field["memory"]]
                if memory is None:
                    raise EffectError(f"{name}: missing selected RTL storage for {field['memory']}")
                bands = None
                if "band_height" in field:
                    bands = Expr(field["band_height"], names), Expr(field["band_pitch"], names)
                return RegionAccess(memory, *(Expr(field[key], names)
                                    for key in ("row", "rows", "columns")), bands=bands)
            raise EffectError(f"{name}: expected a local-address field or a named storage region")

        reads, writes = (tuple(access(field) for field in row.get(kind, ()))
                         for kind in ("reads", "writes"))
        scope = row.get("scope")
        if scope not in (None, "operand_only"):
            raise EffectError(f"{name}: command effects scope must be operand_only when incomplete")
        missing, absent = (), ()
        if "register_files" in row:
            spec_reads, spec_writes, missing = _spec_registers(
                name, layouts[name], row["register_files"], named_memories, spec_constants, operand_slices, scope,
            )
            reads += spec_reads
            writes += spec_writes
            if missing:
                scope = "operand_only"
                absent = tuple(sorted({fact for register, binding in row["register_files"].items()
                                       if register in missing
                                       for fact in (missing_storage or {}).get(binding["memory"], ())}))
        copy_fields = tuple(Expr(field, names) for field in row.get("copy_fields", ()))
        if len({expr.text.rsplit(".", 1)[-1] for expr in copy_fields}) != len(copy_fields):
            raise EffectError(f"{name}: a copy repeats a configuration field name")
        if copy_fields and (reads or len(writes) != 1 or name not in host_reads):
            raise EffectError(f"{name}: a copy needs a host read and exactly one local write")
        if "window" in row:
            window = row["window"]
            if (not isinstance(window, dict) or set(window) != {"partitions", "count"}
                    or len(writes) != 1 or not isinstance(writes[0], LocalAccess)):
                raise EffectError(f"{name}: expected a window on one local destination")
            shape = WindowCopies(window["partitions"])
            writes = (replace(writes[0], window=(shape, Expr(window["count"], names))),)
        requires = Expr(row["requires"], names) if "requires" in row else None
        block_stride = Expr(row["block_stride"], names) if "block_stride" in row else None
        copy_when = Expr(row["copy_when"], names) if "copy_when" in row else None
        adds = Expr(row["accumulate_when"], names) if "accumulate_when" in row else None
        if adds and (not writes or not copy_when):
            raise EffectError(f"{name}: accumulating transfers need a destination and a copy guard")
        host_write = row.get("host_write", name in host_writes)
        if type(host_write) is not bool or (host_write and name not in host_writes):
            raise EffectError(f"{name}: host_write requires a declared memory write footprint")
        completes = Expr(row["completes"], names) if "completes" in row else None
        issues = Expr(row["issues"], names) if "issues" in row else None
        result[name] = CommandEffect(reads, writes, copy_fields, requires, local, block_stride, copy_when, host_write,
                                     scope, completes, issues, missing, absent, adds)
    return result
