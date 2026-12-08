"""Compare Merlin's public design data with an assembled SpecIR design."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import runpy
import sys
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.isa.policy import KEY as COMPILER_USE


def normalized(value):
    return json.loads(json.dumps(value))


def plain(value):
    return value is None or type(value) in (str, int, bool, float) or (
        isinstance(value, (list, tuple)) and all(plain(item) for item in value))


def configuration(prefix, system):
    config = importlib.import_module(prefix + ".config")
    constants = {name: normalized(value) for name, value in vars(config).items()
                 if name.isupper() and name not in ("SYSTEM_PARAMETERS", "PARAMETER_DOMAINS") and plain(value)}
    domains = {domain.name: {"role": domain.role.value, "values": list(domain.candidates)}
               for domain in config.PARAMETER_DOMAINS}
    parameters = normalized(dict(system.parameters))
    policy = normalized(importlib.import_module(prefix + ".nums").NUMERICS.record())
    return constants, domains, parameters, policy


def native_snapshot(target):
    """Read declarations directly from the selected SpecIR source."""
    try:
        from spec.dsl.intent.operands import payload_record
    except ModuleNotFoundError:
        from spec.compiler_contract import payload_record

    prefix = f"examples.designs.{target}.spec"
    system = importlib.import_module(prefix + ".sys").build()
    catalog = system.isa if hasattr(system, "isa") else next(
        view.instruction_set for view in system.specifications if view.kind == "architecture"
    )
    instructions, omitted = [], []
    for priority, instruction in enumerate(catalog.instructions):
        row = {**instruction.word_layout(), "priority": priority}
        if instruction.register_operands:
            row["register_operands"] = [
                {"field": op.name, "register_file": op.register_file or op.unit,
                 "offset": op.offset, "width": op.width, "access": op.access,
                 "span": op.span, "hardwired_zero": op.hardwired_zero,
                 **({"enable": {"field": op.enable.name, "offset": op.enable.offset}} if op.enable else {})}
                for op in instruction.register_operands
            ]
        if instruction.effect:
            row["effect"] = instruction.effect
        if instruction.payloads:
            row["payloads"] = []
            for form in instruction.payloads:
                payload = payload_record(form)
                # These refer to private equations/graph objects. Their omission
                # is reported, not treated as evidence of semantic equivalence.
                for key in ("equations", "loop_storage"):
                    if key in payload:
                        omitted.append(f"{instruction.name}.{form.name}.{key}")
                        del payload[key]
                row["payloads"].append(payload)
        instructions.append(normalized(row))
    package = Path(importlib.import_module(prefix + ".sw").__file__).parent
    hashes = {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (package / (name + ".py")
                           for name in ("sw", "nums", "isa", "app", "config", "isa_encoding", "sys",
                                        "block/adder_tree", "block/sequencer", "block/systolic_array"))
              if path.exists()}
    return prefix, system, {"instructions": instructions, "omitted": omitted, "source_hashes": hashes}


def check_authored_views(root, source):
    """Import the vendored declarations with the selected SpecIR environment."""
    package = "_merlin_authored_design"
    spec = importlib.util.spec_from_file_location(package, root / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    try:
        spec.loader.exec_module(module)
        for name in ("config", "app", "nums", "sw"):
            importlib.import_module(f"{package}.{name}")
        authored = importlib.import_module(f"{package}.isa").ISA.instructions
        layouts = [normalized(instruction.word_layout()) for instruction in authored]
    finally:
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                del sys.modules[name]
    fields = ("id", "encoding", "width", "mask", "match", "operands", "operand_domains")
    if layouts != [{key: row[key] for key in fields} for row in source["instructions"]]:
        raise ValueError(f"{root}: authored word layouts differ from the selected SpecIR assembly")
    return len(layouts)


def compare(design, source, public_additions=None):
    """Fail on drift in compared fields, report supported additions separately."""
    if design.configuration is None:
        raise ValueError("source comparison requires an explicit config.py")
    cfg = design.configuration
    for field in ("constants", "domains"):
        for key, value in source[field].items():
            if cfg[field].get(key) != value:
                raise ValueError(f"{design.name}: authored source and public {field}.{key} differ")
    for key, value in source["parameters"].items():
        if cfg["parameters"].get(key) != value:
            raise ValueError(f"{design.name}: selected parameter {key} differs from source")
    if source["policy"] is not None and design.numerics["policy"] != source["policy"]:
        raise ValueError(f"{design.name}: numerical policy differs from source")
    public = normalized(design.isa["instructions"])
    native = source["instructions"]
    # Compiler emission policy is a local annotation. Report each annotation outside
    # the source agreement so that a missing field never looks source-confirmed.
    annotations = [f"{row['id']}.{COMPILER_USE}" for row in public if row.pop(COMPILER_USE, None) is not None]
    additions = public_additions(public, native) if public_additions else []
    if public != native:
        for left, right in zip(public, native):
            if left != right:
                fields = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
                raise ValueError(f"{design.name}: instruction {right['id']} differs in {fields}")
        raise ValueError(f"{design.name}: instruction catalogs have different lengths")
    return {
        "target": design.name, "design_sha256": design.sha256,
        "checked": {"constants": len(source["constants"]), "parameters": len(source["parameters"]),
                    "parameter_domains": len(source["domains"]), "instructions": len(native),
                    "numerical_policy": source["policy"] is not None},
        "public_additions": additions,
        "uncompared_merlin_annotations": annotations,
        "uncompared_private_payload_fields": source["omitted"],
        "source_hashes": source["source_hashes"],
        "scope": "Selected configuration facts and instruction records. Hardware and workload validation are separate.",
    }


def check(path, adapter=None):
    design = load_design(path)
    hooks = runpy.run_path(str(adapter)) if adapter else {}
    prefix, system, source = native_snapshot(design.name)
    constants, domains, parameters, policy = hooks.get("configuration", configuration)(prefix, system)
    for row in source["instructions"]:
        for operand in row.get("register_operands", ()):
            operand["wait_for_readers"] = True
    if "decorate_source" in hooks:
        hooks["decorate_source"](system, source)
    if "check_views" in hooks:
        source["checked_views"] = hooks["check_views"](design, prefix, system)
    source.update(constants=constants, domains=domains, parameters=parameters, policy=policy)
    report = compare(design, source, hooks.get("public_additions"))
    if "checked_views" in source:
        report["checked_views"] = source["checked_views"]
    root = Path(path)
    if (root / "public").is_dir():
        report["authored_word_layouts"] = check_authored_views(root, source)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--adapter", type=Path, help="trusted, design-owned SpecIR comparison adapter")
    args = parser.parse_args()
    print(json.dumps(check(args.spec, args.adapter), indent=2))
