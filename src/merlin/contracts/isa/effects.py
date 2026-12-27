"""Expand ISA effects from hardware equations without loading analysis plugins."""

import ast

from ..formulas import Formula


def _record(value):
    """Serialize only at the contract boundary. The same Expr validator binds every use."""
    if isinstance(value, Formula):
        return str(value)
    if isinstance(value, dict):
        return {name: _record(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_record(item) for item in value]
    return value


def binding(*, host_registers, roles, command_effects, memory_reads, memory_writes, **facts):
    """Fail closed when an effect refers to an unclassified command."""
    names = [name for group in roles.values() for name in group]
    if len(names) != len(set(names)):
        raise ValueError("each command must have one role")
    unknown = (command_effects.keys() | memory_reads.keys() | memory_writes.keys()) - set(names)
    if unknown:
        raise ValueError(f"unclassified effect commands: {sorted(unknown)}")
    return _record(dict(schema="merlin.command_binding", spec=dict(path=".", host_registers=host_registers),
                roles=roles, command_effects=command_effects, memory_reads=memory_reads,
                memory_writes=memory_writes, **facts))


def region(name, address, row_bytes, *, rows=None, row_stride=None, repeat=None, when=None, requires=None):
    """A rectangular access, optionally repeated at outer strides (all distances in bytes)."""
    if (rows is None) != (row_stride is None):
        raise ValueError("repeated rows require both count and stride")
    return {key: value for key, value in locals().items() if value is not None}


def footprint(*regions, values=None, when=None, requires=None):
    result = dict(regions=list(regions))
    if values:
        result["values"] = values
    if when is not None:
        result["when"] = when
    if requires is not None:
        result["requires"] = requires
    return result


def clear_fields(**commands):
    """Clear the presence bit and the indicated fields when a launch retires."""
    return {name + suffix: 0 for name, fields in commands.items()
            for suffix in ["", *("." + field for field in fields.split())]}


def bind_controls(instructions, loops):
    """Derive each loop's configuration dependencies from the names read by its equations."""
    controls = {op["id"]: op for op in instructions if op.get("hw_ctrl")}
    active = {key for key, op in controls.items()
              if any(p.get("availability") != "reserved" for p in op["payloads"])}
    if not loops.keys() <= active:
        raise ValueError("launch is absent or reserved in ISA")
    configured = set()
    for loop in loops.values():
        referenced = {name.partition(".")[0] for name in loop.get("resets", {})}
        for expression in loop["values"].values():
            referenced.update(node.id for node in ast.walk(ast.parse(str(expression), mode="eval"))
                              if isinstance(node, ast.Name))
        settings = [name for name in controls if name in referenced and name not in loops]
        loop["configured_by"] = settings
        configured.update(settings)
    if active != configured.union(loops):
        raise ValueError(f"hardware controls and ISA disagree: {sorted(active ^ configured.union(loops))}")
    return [name for name in controls if name not in loops]
