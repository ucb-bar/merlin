"""Declared command effects for optimization analysis of one lifted path."""

from dataclasses import dataclass

from merlin.tools.cca.effects import EffectError, Expr, LocalAddresses, LocalMemory, constants


@dataclass(frozen=True)
class LocalAccess:
    field: str
    row: Expr
    rows: Expr
    columns: Expr
    select: Expr
    garbage: Expr

    @classmethod
    def compile(cls, field, local, names):
        return cls(field, *(Expr(field + suffix, names) for suffix in
                            (local.row, "_rows", "_columns", local.select, local.garbage)))

    def evaluate(self, env, memories, *, block_stride=None):
        garbage = self.garbage(env)
        if garbage == 1:
            return []
        row, rows, columns, index = (expr(env) for expr in (self.row, self.rows, self.columns, self.select))
        if (garbage != 0 or index is None or not 0 <= index < len(memories)
                or row is None or rows is None or columns is None):
            raise EffectError(f"unknown storage operand {self.field}")
        memory = memories[index]
        width = memory.row_bytes * 8 // memory.element_bits
        blocks = (columns + width - 1) // width
        if blocks > 1 and (block_stride is None or block_stride < rows):
            raise EffectError(f"{self.field} has unknown or overlapping move-in blocks")
        stride = block_stride or 0
        if (not 0 < rows <= memory.rows or not 0 < columns
                or not 0 <= row < row + (blocks - 1) * stride + rows <= memory.rows):
            raise EffectError(f"{self.field} exceeds {memory.name}")
        return [{"field": self.field, "memory": memory.name,
                 "rows": [row + i * stride, row + i * stride + rows],
                 "columns": min(width, columns - i * width), "storage_fact": memory.storage}
                for i in range(blocks)]


@dataclass(frozen=True)
class RegionAccess:
    """An explicitly named target storage region, including register files."""

    memory: LocalMemory
    row: Expr
    rows: Expr
    columns: Expr

    def evaluate(self, env, memories, *, block_stride=None):
        first, count, width = (term(env) for term in (self.row, self.rows, self.columns))
        mem = self.memory
        if (None in (first, count, width) or not 0 <= first < first + count <= mem.rows
                or not 0 < width <= mem.row_bytes * 8 // mem.element_bits):
            raise EffectError(f"unresolved or out-of-range {mem.name} region")
        return [{"field": self.row.text, "memory": mem.name, "rows": [first, first + count],
                 "columns": width, "storage_fact": mem.storage}]


def effect_memories(doc, design, facts):
    """Bind named row spaces to spec capacities and RTL SRAM geometry."""
    result = {}
    for name, row in doc.items():
        if design is None or set(row) != {"rtl", "rows", "row_bytes"}:
            raise EffectError(f"{name}: expected spec-derived rows and width plus one storage fact")
        env = constants(design)
        rows = Expr(row["rows"], set(env))(env)
        width = Expr(row["row_bytes"], set(env))(env)
        storage = facts.get(row["rtl"]).value
        banks = storage["instances"] * storage["banks"]
        if rows is None or width is None or rows != banks * storage["depth"] or width * 8 != storage["width"]:
            raise EffectError(f"{name}: spec-derived rows/width disagree with RTL storage")
        result[name] = LocalMemory(name, rows, banks, storage["depth"], width, 8, row["rtl"])
    return result


@dataclass(frozen=True)
class CommandEffect:
    reads: tuple[LocalAccess | RegionAccess, ...]
    writes: tuple[LocalAccess | RegionAccess, ...]
    copy_fields: tuple[Expr, ...]
    requires: Expr | None
    local: LocalAddresses | None
    block_stride: Expr | None
    copy_when: Expr | None
    host_write: bool
    scope: str | None = None
    completes: Expr | None = None
    issues: Expr | None = None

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
        result = {"local_reads": reads, "local_writes": writes,
                  "host_writes": host_writes if self.host_write and host_writes is not None else {"ranges": []}}
        if self.scope is not None:
            result["scope"] = self.scope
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
        if self.copy_fields and copies != 0:
            configuration = {expr.text: expr(env) for expr in self.copy_fields}
            if (copies is None or not writes or not host_reads or not host_reads.get("ranges")
                    or host_reads.get("relative_to") or any(v is None for v in configuration.values())
                    or relative & configuration.keys()):
                result["copy_unknown"] = (host_reads or {}).get("unbounded", "unknown or unsupported copy operands")
            else:
                result["copy"] = {"host_ranges": host_reads["ranges"],
                                  "configuration": {name.rsplit(".", 1)[-1]: value
                                                    for name, value in configuration.items()}}
        return result


def command_effects(doc, local, layouts, common, host_reads, host_writes, named_memories):
    """Bind effect declarations to operands and fields the joined target can decode."""
    valid = {"reads", "writes", "copy_fields", "requires", "block_stride", "copy_when", "host_write",
             "scope", "completes", "issues"}
    result = {}
    for name, row in doc.items():
        if name not in layouts or not isinstance(row, dict) or row.keys() - valid:
            raise EffectError(f"invalid command effect declaration for {name!r}")
        names = common | set(layouts[name].registers) | {field["name"] for field in layouts[name].fields}

        def access(field):
            if isinstance(field, str) and local is not None:
                return LocalAccess.compile(field, local, names)
            if isinstance(field, dict) and set(field) == {"memory", "row", "rows", "columns"}:
                return RegionAccess(named_memories[field["memory"]], *(Expr(field[key], names)
                                    for key in ("row", "rows", "columns")))
            raise EffectError(f"{name}: expected a local-address field or a named storage region")

        reads, writes = (tuple(access(field) for field in row.get(kind, ()))
                         for kind in ("reads", "writes"))
        copy_fields = tuple(Expr(field, names) for field in row.get("copy_fields", ()))
        if len({expr.text.rsplit(".", 1)[-1] for expr in copy_fields}) != len(copy_fields):
            raise EffectError(f"{name}: a copy repeats a configuration field name")
        if copy_fields and (reads or len(writes) != 1 or name not in host_reads):
            raise EffectError(f"{name}: a copy needs a host read and exactly one local write")
        requires = Expr(row["requires"], names) if "requires" in row else None
        block_stride = Expr(row["block_stride"], names) if "block_stride" in row else None
        copy_when = Expr(row["copy_when"], names) if "copy_when" in row else None
        host_write = row.get("host_write", name in host_writes)
        if type(host_write) is not bool or (host_write and name not in host_writes):
            raise EffectError(f"{name}: host_write requires a declared memory write footprint")
        scope = row.get("scope")
        if scope not in (None, "operand_only"):
            raise EffectError(f"{name}: command effects scope must be operand_only when incomplete")
        completes = Expr(row["completes"], names) if "completes" in row else None
        issues = Expr(row["issues"], names) if "issues" in row else None
        result[name] = CommandEffect(reads, writes, copy_fields, requires, local, block_stride, copy_when, host_write,
                                     scope, completes, issues)
    return result
