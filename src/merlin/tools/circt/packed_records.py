"""Find uniform packed input records whose lanes are explicitly extracted in HW IR."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from xdsl.ir import Operation, OpResult, SSAValue

from merlin.tools.circt.facts import Evidence, Fact
from merlin.tools.circt.ir import Design, Module, bit_slice, op_name
from merlin.tools.circt.ir import width as value_width


def _indexed(name: str) -> tuple[str, int] | None:
    prefix, underscore, index = name.rpartition("_")
    if underscore and prefix and index.isascii() and index.isdecimal():
        return prefix, int(index)
    return None


def _roots(module: Module, base: SSAValue) -> tuple[str, ...]:
    if (port := module.port_of(base)) is not None:
        return (port.name,)
    if not isinstance(base, OpResult) or op_name(base.op) != "hw.array_get":
        return ()
    array = base.op.operands[0]
    if not isinstance(array, OpResult) or op_name(array.op) != "hw.array_create":
        return ()
    ports = [module.port_of(value) for value in array.op.operands]
    if any(port is None for port in ports):
        return ()
    return tuple(port.name for port in ports)


def extract(design: Design, specs: Sequence[str]) -> list[Fact]:
    """Find complete equal-width partitions of selected indexed input-port groups.

    One group holds the records `prefix_0` through `prefix_N`. A record must have
    direct slices or occur in an array of input records that is selected then sliced.
    The claim is about the layout of data at these ports, irrespective of the runtime
    selector, controller protocol, or how the unpacked data is stored.
    """
    groups = defaultdict(dict)
    selected = []
    for spec in specs:
        instance, _, selector = spec.rpartition(":")
        if instance not in design.module_at:
            raise ValueError(f"{spec}: unknown instance")
        module = design.modules[design.module_at[instance]]
        prefixes = set()
        for port in module.inputs:
            matches = port.name.startswith(selector[:-1]) if selector.endswith("*") else port.name == selector
            if matches and port.width and (parts := _indexed(port.name)):
                prefix, _ = parts
                prefixes.add(prefix)
        if not prefixes:
            raise ValueError(f"{spec}: no indexed integer input ports")
        selected.append((spec, instance, prefixes))
        for port in module.inputs:
            if (parts := _indexed(port.name)) and parts[0] in prefixes:
                prefix, index = parts
                groups[instance, prefix][index] = port

    partitions = {}
    for instance in {instance for instance, _ in groups}:
        module = design.modules[design.module_at[instance]]
        slices: dict[SSAValue, dict[tuple[int, int], Operation]] = defaultdict(dict)
        for operation in module.ops("comb.extract"):
            base, offset, width = bit_slice(operation.results[0])
            if width is not None:
                slices[base].setdefault((offset, width), operation)
        by_port = defaultdict(dict)
        for base, entries in slices.items():
            widths = {width for _, width in entries}
            if len(widths) != 1 or len(entries) < 2:
                continue
            entry_bits = widths.pop()
            offsets = sorted(offset for offset, _ in entries)
            record_bits = value_width(base)
            if (record_bits is None or record_bits % entry_bits
                    or offsets != list(range(0, record_bits, entry_bits))):
                continue
            for port in _roots(module, base):
                by_port[port].setdefault(entry_bits, tuple(entries[offset, entry_bits] for offset in offsets))
        partitions[instance] = by_port

    facts = []
    observed = set()
    for (instance, prefix), indexed in sorted(groups.items()):
        ports = [port for _, port in sorted(indexed.items())]
        record_bits = ports[0].width
        if not record_bits or sorted(indexed) != list(range(len(ports))):
            continue
        if any(port.width != record_bits for port in ports):
            continue
        layouts = partitions[instance]
        entry_sizes = set.intersection(*(set(layouts[port.name]) for port in ports))
        if len(entry_sizes) != 1:
            continue
        entry_bits = entry_sizes.pop()
        module = design.module_at[instance]
        representative = layouts[ports[0].name][entry_bits]
        value = {
            "module": module, "instance": instance, "ports": prefix, "records": len(ports),
            "record_bits": record_bits, "entry_bits": entry_bits,
            "entries_per_record": record_bits // entry_bits,
            "offsets": list(range(0, record_bits, entry_bits)),
        }
        summary = f"{instance}:{prefix} has {len(ports)} × {record_bits}-bit records of {entry_bits}-bit entries"
        evidence = tuple(design.evidence(module, op, instance) for op in representative)
        evidence += (Evidence(module, f"input {ports[0].name} … {ports[-1].name}: i{record_bits}",
                              ports[0].rtl, instance),)
        facts.append(Fact(f"packed_record.{instance.replace('/', '.')}.{prefix}",
                          "packed_record", summary, value, evidence))
        observed.add((instance, prefix))

    for spec, instance, prefixes in selected:
        if not any((instance, prefix) in observed for prefix in prefixes):
            raise ValueError(f"{spec}: no complete uniform packed-record layout")
    return facts
