"""Declared command effects for optimization analysis of one lifted path."""

from dataclasses import dataclass

from merlin.tools.cca.effects import EffectError, Expr, LocalAddresses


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
class CommandEffect:
    reads: tuple[LocalAccess, ...]
    writes: tuple[LocalAccess, ...]
    copy_fields: tuple[Expr, ...]
    requires: Expr | None
    local: LocalAddresses | None
    block_stride: Expr | None
    copy_when: Expr | None

    def evaluate(self, env, relative, host_reads, host_writes):
        if self.requires is not None and not self.requires(env):
            return {"unknown": f"effect requires {self.requires.text}"}
        try:
            reads = [region for access in self.reads for region in access.evaluate(env, self.local.memories)]
            stride = self.block_stride(env) if self.block_stride is not None else None
            writes = [region for access in self.writes
                      for region in access.evaluate(env, self.local.memories, block_stride=stride)]
        except EffectError as error:
            return {"unknown": str(error)}
        result = {"local_reads": reads, "local_writes": writes,
                  "host_writes": host_writes if host_writes is not None else {"ranges": []}}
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


def command_effects(doc, local, layouts, common, host_reads):
    """Bind effect declarations to operands and fields the joined target can decode."""
    valid = {"reads", "writes", "copy_fields", "requires", "block_stride", "copy_when"}
    result = {}
    for name, row in doc.items():
        if name not in layouts or not isinstance(row, dict) or row.keys() - valid:
            raise EffectError(f"invalid command effect declaration for {name!r}")
        names = common | {field["name"] for field in layouts[name].fields}
        if local is None and (row.get("reads") or row.get("writes")):
            raise EffectError(f"{name}: a local effect needs local-address declarations")
        reads, writes = (tuple(LocalAccess.compile(field, local, names) for field in row.get(kind, ()))
                         for kind in ("reads", "writes"))
        copy_fields = tuple(Expr(field, names) for field in row.get("copy_fields", ()))
        if len({expr.text.rsplit(".", 1)[-1] for expr in copy_fields}) != len(copy_fields):
            raise EffectError(f"{name}: a copy repeats a configuration field name")
        if copy_fields and (reads or len(writes) != 1 or name not in host_reads):
            raise EffectError(f"{name}: a copy needs a host read and exactly one local write")
        requires = Expr(row["requires"], names) if "requires" in row else None
        block_stride = Expr(row["block_stride"], names) if "block_stride" in row else None
        copy_when = Expr(row["copy_when"], names) if "copy_when" in row else None
        result[name] = CommandEffect(reads, writes, copy_fields, requires, local, block_stride, copy_when)
    return result
