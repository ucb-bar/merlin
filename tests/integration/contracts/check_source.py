"""Compare public design data with an explicitly installed, authored SpecIR design.

Run in an environment containing both projects. This is a development check,
not a dependency of Merlin's reader. No hardware graph is copied or published.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import runpy
from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.forbidden import KEY as COMPILER_USE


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



def native_snapshot(target, configuration):
    """Read declarations directly from the selected SpecIR source."""
    from spec.compiler_contract import payload_record
    from spec.programming_contract import _register_operands

    prefix = f"examples.designs.{target}.spec"
    system = importlib.import_module(prefix + ".sys").build()
    architecture = next(view for view in system.specifications if view.kind == "architecture")
    constants, domains, parameters, policy = configuration(prefix, system)
    instructions, omitted = [], []
    for priority, instruction in enumerate(architecture.instruction_set.instructions):
        mask, match = instruction.mask_match
        row = {"id": instruction.name, "priority": priority, "encoding": "word",
               "width": len(instruction.pattern), "mask": mask, "match": match,
               "operands": [{k: v for k, v in asdict(field).items() if v is not None}
                            for field in instruction.operands],
               "operand_domains": [{k: v for k, v in asdict(field).items() if v is not None}
                                   for field in instruction.operand_domains]}
        if instruction.register_operands:
            row["register_operands"] = _register_operands(instruction)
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
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (package / (name + ".py") for name in ("sw", "nums", "isa", "app", "config"))
              if path.exists()}
    return {"constants": constants, "parameters": parameters, "domains": domains,
            "instructions": instructions, "policy": policy, "omitted": omitted,
            "source_hashes": hashes}


def compare(design, source, public_additions=None):
    """Fail on drift in compared fields, report supported additions separately."""
    if design.configuration is None:
        raise ValueError("source comparison requires an explicit config.py")
    cfg = design.configuration
    for field in ("constants", "domains"):
        if cfg[field] != source[field]:
            raise ValueError(f"{design.name}: authored source and public {field} differ")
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
        "scope": "Selected configuration and instruction records, not complete hardware-graph or workload equivalence.",
    }


def check(path, adapter=None):
    design = load_design(path)
    hooks = runpy.run_path(str(adapter)) if adapter else {}
    source = native_snapshot(design.name, hooks.get("configuration", configuration))
    return compare(design, source, hooks.get("public_additions"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--adapter", type=Path, help="trusted, design-owned SpecIR comparison adapter")
    args = parser.parse_args()
    print(json.dumps(check(args.spec, args.adapter), indent=2))
