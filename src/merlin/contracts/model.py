"""Validation and queries for four public, target-independent design views."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .numerics.arithmetic import validate_scalar
from .isa.policy import validate as validate_forbidden
from .isa.encoding import validate_modes
from .isa.stream import stream_rules

SCHEMA = "merlin.design"
VIEWS = {"sw": "SOFTWARE", "nums": "NUMERICS", "isa": "ISA", "app": "APPLICATION"}


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label}: expected a positive integer")


@dataclass(frozen=True)
class Design:
    """An explicit selected description, not an execution or correctness verdict."""

    software: dict
    numerics: dict
    isa: dict
    application: dict
    source_hashes: dict
    configuration: dict | None = None

    def __post_init__(self):
        self.validate()

    @property
    def name(self):
        return self.software["target"]

    @property
    def sha256(self):
        return hashlib.sha256(canonical(self.record())).hexdigest()

    def record(self):
        record = {"schema": SCHEMA, "sw": self.software, "nums": self.numerics,
                  "isa": self.isa, "app": self.application}
        if self.configuration is not None:
            record["config"] = self.configuration
        return record

    def validate(self):
        targets = set()
        required = {
            "sw": {"configuration", "memories", "address_spaces", "mappings", "programming"},
            "nums": {"formats", "functions", "reductions", "policy"},
            "isa": {"xlen", "instructions"},
            "app": {"matmuls", "workloads", "acceptance"},
        }
        optional = {
            "sw": {"readout_bindings", "storage_resources", "tile_chains", "tile_operations"},
            "app": {"reference_kernels"},
            "isa": {"stream", "configuration_sha256"},
            "nums": {"readouts", "regression", "tile_functions"},  # absent budgets select exact comparison
        }
        for key, view in zip(VIEWS, (self.software, self.numerics, self.isa, self.application)):
            fields = set(view) if isinstance(view, dict) else set()
            base = required[key] | {"schema", "target", "unresolved"}
            if not base <= fields <= base | optional.get(key, set()):
                raise ValueError(f"{key}: invalid view fields")
            if view["schema"] != f"{SCHEMA}.{key}":
                raise ValueError(f"{key}: unsupported schema")
            if not isinstance(view["target"], str) or not view["target"].isidentifier():
                raise ValueError(f"{key}: invalid target name")
            targets.add(view["target"])
            if not isinstance(view["unresolved"], (list, tuple)) or any(not isinstance(x, str) or not x for x in view["unresolved"]):
                raise ValueError(f"{key}: unresolved requirements must be explicit strings")
        operations = self.software.get("tile_operations", {})
        functions = self.numerics.get("tile_functions", {})
        if not isinstance(operations, dict) or not isinstance(functions, dict):
            raise ValueError("expected tile operation and function dictionaries")
        if operations.keys() & self.software["mappings"].keys():
            raise ValueError("tile operations and matrix mappings must have distinct names")
        for name, row in operations.items():
            from .numerics.tile_functions import signature

            signature(self, name)
            if (not isinstance(row.get("instructions"), list) or not row["instructions"]
                    or set(row["instructions"]) - {r["id"] for r in self.isa["instructions"]}):
                raise ValueError(f"{name} requires declared instructions")
        if "tile_chains" in self.software:
            rules = self.software["tile_chains"]
            mappings = self.software["mappings"] | operations
            if (not isinstance(rules, dict) or set(rules) - {"program_only"} != {"starts", "next", "exits"}
                    or not isinstance(rules.get("program_only", []), list)
                    or any(name not in rules["starts"] for name in rules.get("program_only", []))
                    or not isinstance(rules["next"], dict) or rules["next"].keys() - mappings.keys()
                    or any(not isinstance(items, list) or not items or any(
                        not isinstance(item, str) or item not in mappings for item in items)
                        for items in (rules["starts"], rules["exits"], *rules["next"].values()))):
                raise ValueError("tile chains require declared start, transition and exit mappings")
        if len(targets) != 1:
            raise ValueError("the four views describe different targets")
        if not isinstance(self.software["configuration"], dict) or not self.software["configuration"]:
            raise ValueError("selected hardware configuration is missing")
        if self.configuration is not None:
            cfg = self.configuration
            if (not isinstance(cfg, dict)
                    or set(cfg) != {"schema", "target", "parameters", "constants", "domains", "unresolved"}
                    or cfg["schema"] != f"{SCHEMA}.config" or cfg["target"] != self.name
                    or cfg["parameters"] != self.software["configuration"]):
                raise ValueError("config.py and the software view disagree on the selected configuration")
            if not isinstance(cfg["constants"], dict) or not cfg["constants"]:
                raise ValueError("configuration constants are missing")
            if not isinstance(cfg["domains"], dict):
                raise ValueError("configuration parameter domains must be a dictionary")
            if not isinstance(cfg["unresolved"], list) or any(not isinstance(item, str) or not item for item in cfg["unresolved"]):
                raise ValueError("configuration unresolved requirements must be explicit strings")
            for name, domain in cfg["domains"].items():
                if (name not in cfg["parameters"] or not isinstance(domain, dict)
                        or set(domain) != {"role", "values"} or domain["role"] not in
                        ("architectural", "microarchitectural", "derived", "fixed")
                        or not isinstance(domain["values"], list)):
                    raise ValueError("invalid configuration parameter domain")
                if domain["values"] and cfg["parameters"].get(name) not in domain["values"]:
                    raise ValueError(f"{name}: selected configuration is outside its declared domain")
            expected = hashlib.sha256(canonical({key: cfg[key] for key in ("constants", "parameters", "domains")})).hexdigest()
            if self.isa.get("configuration_sha256") != expected:
                raise ValueError("configuration changed relative to the ISA snapshot; regenerate and check its instruction layouts")
        elif "configuration_sha256" in self.isa:
            raise ValueError("the ISA snapshot requires config.py")
        for name, fmt in self.numerics["formats"].items():
            if not isinstance(name, str) or not name or not isinstance(fmt, dict):
                raise ValueError("invalid numerical format")
            _positive(fmt["bits"], "format width")
            if fmt["bits"] > 64 or fmt["kind"] not in ("signed_integer", "unsigned_integer", "floating"):
                raise ValueError("unsupported numerical format")
        for name, equation in self.numerics["functions"].items():
            validate_scalar(equation)
            if name != equation["name"]:
                raise ValueError("scalar function name differs from its dictionary key")
        memories = self.software["memories"]
        for name, address in self.software["address_spaces"].items():
            if set(address) != {"unit", "bytes_per_unit"} or not isinstance(address["unit"], str) or not address["unit"]:
                raise ValueError(f"{name}: address spaces require a named unit and its size")
            _positive(address["bytes_per_unit"], "address-unit size")
        for name, memory in memories.items():
            if set(memory) != {"bytes", "banks", "row_elements", "format", "address_unit"}:
                raise ValueError(f"{name}: invalid memory fields")
            for field in ("bytes", "row_elements"):
                _positive(memory[field], name + "." + field)
            if memory["banks"] is not None:
                _positive(memory["banks"], name + ".banks")
            elif not self.software["unresolved"]:
                raise ValueError(f"{name}: unknown bank geometry requires an unresolved requirement")
            fmt = self.numerics["formats"].get(memory["format"])
            if fmt is None or fmt["bits"] % 8:
                raise ValueError(f"{name}: memory elements need a known byte-addressable format")
            row_bytes = memory["row_elements"] * fmt["bits"] // 8
            unit = memory["address_unit"]
            if not isinstance(unit, dict) or set(unit) != {"kind", "bytes"} or unit["kind"] not in ("byte", "word", "line", "local_row"):
                raise ValueError(f"{name}: an address unit needs an explicit kind and byte size")
            _positive(unit["bytes"], "memory address-unit size")
            if (memory["bytes"] % row_bytes
                    or memory["banks"] is not None and (memory["bytes"] // row_bytes) % memory["banks"]
                    or memory["bytes"] % unit["bytes"]
                    or unit["kind"] == "byte" and unit["bytes"] != 1
                    or unit["kind"] == "local_row" and unit["bytes"] != row_bytes):
                raise ValueError(f"{name}: inconsistent bank/row geometry")
        resources = self.software.get("storage_resources", {})
        if not isinstance(resources, dict):
            raise ValueError("storage_resources must be a dictionary")
        for name, resource in resources.items():
            if (not isinstance(name, str) or not name.isidentifier() or name in memories
                    or not isinstance(resource, dict)
                    or set(resource) != {"bytes", "banks", "row_bytes", "rtl_fact"}):
                raise ValueError(f"{name}: invalid physical storage resource")
            for field in ("bytes", "banks", "row_bytes"):
                _positive(resource[field], f"{name}.{field}")
            fact_id = resource["rtl_fact"]
            if not isinstance(fact_id, str) or not fact_id.startswith("storage.") or not all(fact_id.split(".")):
                raise ValueError(f"{name}: expected a storage fact id")
            if resource["bytes"] % (resource["banks"] * resource["row_bytes"]):
                raise ValueError(f"{name}: inconsistent physical bank/row geometry")
        _positive(self.isa["xlen"], "host register width")
        if self.isa["xlen"] > 64:
            raise ValueError("host register width exceeds the supported domain")
        validate_modes(self.isa["instructions"])
        if "stream" in self.isa:
            stream_rules(self.isa)
        instructions = {row["id"]: row for row in self.isa["instructions"]}
        validate_forbidden(self.isa["instructions"])
        for name, reduction in self.numerics["reductions"].items():
            if set(reduction) - {"policy"} != {"operand", "partial_sum", "accumulator", "result", "mac", "add", "readout", "unsupported"}:
                raise ValueError(f"{name}: invalid reduction fields")
            if "policy" in reduction and (not isinstance(reduction["policy"], dict) or not reduction["policy"].get("model")):
                raise ValueError(f"{name}: reduction policy requires an arithmetic model")
            for role in ("operand", "partial_sum", "accumulator", "result"):
                if reduction[role] not in self.numerics["formats"]:
                    raise ValueError(f"{name}: unknown numerical format")
            if reduction["unsupported"] is None:
                for function in ("mac", "add", "readout"):
                    if reduction[function] not in self.numerics["functions"]:
                        raise ValueError(f"{name}: missing scalar equation {function}")
                formats = self.numerics["formats"]
                ports = {key: [formats[reduction[key]]["bits"], True]
                         for key in ("operand", "partial_sum", "accumulator", "result")}
                if any(formats[reduction[key]]["kind"] != "signed_integer" for key in ports):
                    raise ValueError("executable scalar reductions require signed integer formats")
                signatures = {
                    "mac": ([ports["operand"], ports["operand"], ports["partial_sum"]], ports["partial_sum"]),
                    "add": ([ports["accumulator"], ports["accumulator"]], ports["accumulator"]),
                    "readout": ([ports["accumulator"]], ports["result"]),
                }
                for role, (arguments, result) in signatures.items():
                    function = self.numerics["functions"][reduction[role]]
                    if [arg[1:] for arg in function["arguments"]] != arguments or function["result"] != result:
                        raise ValueError(f"{name}: {role} equation types differ from the reduction formats")
            elif not isinstance(reduction["unsupported"], str) or not reduction["unsupported"]:
                raise ValueError("unsupported arithmetic requires an explanation")
        for name, mapping in self.software["mappings"].items():
            if mapping.get("operation") == "row_reduction":
                from .numerics.staged import validate

                validate(self, mapping)
                continue
            extra = {"indexing", "retained_inputs"} & set(mapping)
            if (set(mapping) - extra != {"operation", "tile", "reduction", "operand_storage", "result_storage", "stages",
                                         "transpose_weights", "weight_slots", "result"}
                    or extra and len(extra) != 2):
                raise ValueError(f"{name}: invalid mapping fields")
            if len(mapping["tile"]) != 3 or mapping["operation"] != "matmul":
                raise ValueError("this format admits matrix-product mappings")
            if extra:
                maps = mapping["indexing"]
                if not isinstance(maps, dict) or set(maps) != {"loops","reduce","lhs","rhs","out"}:
                    raise ValueError("matrix mapping needs its input, result and reduction indices")
                loops = maps["loops"]
                if len(loops) != 3 or len(set(loops)) != 3 or not all(isinstance(i,str) and i.isidentifier() for i in loops):
                    raise ValueError("invalid iteration domain")
                m,n,k = loops
                if (maps["reduce"] != k or maps["out"] != [m,n] or maps["lhs"] != [m,k]
                        or maps["rhs"] != [k,n] or not set(mapping["retained_inputs"]) <= {"lhs","rhs"}):
                    raise ValueError("unsupported matrix-product index mapping")
            for extent in mapping["tile"]:
                _positive(extent, "tile extent")
            if mapping["weight_slots"] is not None:
                _positive(mapping["weight_slots"], "weight slots")
            elif not self.software["unresolved"]:
                raise ValueError("unspecified weight slots require an unresolved requirement")
            if type(mapping["transpose_weights"]) is not bool:
                raise ValueError("weight orientation must be explicit")
            if mapping["reduction"] not in self.numerics["reductions"]:
                raise ValueError(f"{name}: unknown arithmetic mapping")
            if mapping["operand_storage"] not in memories or mapping["result_storage"] not in memories:
                raise ValueError(f"{name}: unknown physical storage")
            for stage in mapping["stages"]:
                if stage["instruction"] not in instructions:
                    raise ValueError(f"{name}: stage references an unknown instruction")
                for control in stage["controls"]:
                    if (set(control) - {"field", "constant", "selector", "payload", "register"}
                            or ("constant" in control) == ("selector" in control)):
                        raise ValueError("a stage control requires one constant or selector")
                    instruction = instructions[stage["instruction"]]
                    candidates = instruction["operands"]
                    if control.get("payload"):
                        form = next((p for p in instruction.get("payloads", ()) if p["name"] == control["payload"]), None)
                        register = next((r for r in form["registers"] if r["register"] == control.get("register")), None) if form else None
                        candidates = register["fields"] if register else []
                    field = next((f for f in candidates if f["name"] == control["field"]), None)
                    if field is None:
                        raise ValueError("stage control refers to an unknown instruction field")
                    if "constant" in control:
                        value = control["constant"]
                        if (type(value) is not int or not field.get("minimum", 0) <= value <= field.get("maximum", (1 << field["width"]) - 1)
                                or value % field.get("step", 1)):
                            raise ValueError("stage control constant does not fit its field")
                    elif not isinstance(control["selector"], str) or not control["selector"]:
                        raise ValueError("stage selector must name a scheduling parameter")
        from .numerics.readout import validate_readouts
        validate_readouts(self)
        seen = set()
        generators = self.application.get("reference_kernels", {})
        if not isinstance(generators, dict):
            raise ValueError("authored matrix input generators must be a dictionary")
        for name, kernel in generators.items():
            if (not isinstance(name, str) or not name.isidentifier()
                    or not isinstance(kernel, dict) or set(kernel) != {"algorithm", "inputs"}
                    or kernel["algorithm"] != "shake256-small-integers-v1"
                    or not isinstance(kernel["inputs"], list) or len(kernel["inputs"]) != 2
                    or any(not isinstance(arg, str) or not arg for arg in kernel["inputs"])
                    or kernel["inputs"][0] == kernel["inputs"][1]):
                raise ValueError("invalid authored matrix input generator")
        for case in self.application["matmuls"]:
            if set(case) != {"name", "mapping", "m", "k", "n", "input_bound", "seed"}:
                raise ValueError("invalid matrix-product case fields")
            if not isinstance(case["name"], str) or not case["name"] or case["name"] in seen:
                raise ValueError("duplicate or missing case name")
            seen.add(case["name"])
            if self.software["mappings"].get(case["mapping"], {}).get("operation") != "matmul":
                raise ValueError("test references an unknown mapping")
            for axis in ("m", "k", "n"):
                _positive(case[axis], "case extent")
            if case["input_bound"] is not None and (type(case["input_bound"]) is not int or case["input_bound"] < 0):
                raise ValueError("test input bound must be a nonnegative integer")
            if type(case["seed"]) is not int or case["seed"] < 0:
                raise ValueError("test seed must be a nonnegative integer")
        if generators.keys() - seen:
            raise ValueError("authored input generator references an unknown case")
        canonical(self.record())

    def reduction_policy(self, mapping):
        reduction = self.software["mappings"][mapping]["reduction"]
        return self.numerics["reductions"][reduction].get("policy", self.numerics["policy"])

    def memory(self, name):
        memory = self.software["memories"][name]
        bits = self.numerics["formats"][memory["format"]]["bits"]
        row_bytes = memory["row_elements"] * bits // 8
        return {**memory, "row_bytes": row_bytes, "rows": memory["bytes"] // row_bytes}

    def tile_storage(self, mapping):
        """Minimum two input tiles plus one accumulator tile, without overlap."""
        self.validate()
        row = self.software["mappings"][mapping]
        if row["operation"] != "matmul":
            raise ValueError("tile storage requires a matrix mapping")
        reduction = self.numerics["reductions"][row["reduction"]]
        formats = self.numerics["formats"]
        m, n, k = row["tile"]
        operand = ((m * k + k * n) * formats[reduction["operand"]]["bits"] + 7) // 8
        result = (m * n * formats[reduction["accumulator"]]["bits"] + 7) // 8
        capacity = {}
        for storage, size in ((row["operand_storage"], operand), (row["result_storage"], result)):
            capacity[storage] = capacity.get(storage, 0) + size
        return {"bytes": capacity, "fits": all(size <= self.memory(name)["bytes"] for name, size in capacity.items())}
