"""Validation and queries for four public, target-independent design views."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from .applications import validate_workloads
from .hardware.facts import TRANSFER_DIRECTIONS, TRANSFER_LIMITS
from .isa.encoding import validate_modes
from .isa.operands import validate as validate_operands
from .isa.policy import validate as validate_forbidden
from .isa.setting_effects import validate as validate_issue
from .isa.stream import stream_rules
from .isa.transitions import validate as validate_controllers
from .iteration import Contraction
from .numerics.arithmetic import validate_scalar
from .views import Record

SCHEMA = "merlin.design"
UNIT_TIMING = ("rows", "row_ii", "first_result_cycles", "last_row_launch", "last_result_cycles", "weight_read_cycles",
               "tracker_depth", "read_ports")
VIEWS = {"sw": "SOFTWARE", "nums": "NUMERICS", "isa": "ISA", "app": "APPLICATION"}
HOST_WORK_LIMITS = {"arithmetic_per_element", "float_per_element", "data_bytes_per_output_byte"}


def configuration_digest(config):
    geometry = {key: config[key] for key in ("constants", "parameters", "domains")}
    return hashlib.sha256(canonical(geometry)).hexdigest()


def assemble(*, config, instructions, numerics, software, application, unresolved,
             state=None, stream=None, xlen=None, controllers=None):
    """Bind the instruction layout and software view to the same selected hardware."""
    host_width = config["constants"].get("XLEN", xlen)
    if host_width is None or xlen is not None and xlen != host_width:
        raise ValueError("instruction register width must agree with the configuration")
    isa = dict(
        schema="merlin.design.isa",
        target=config["target"],
        xlen=host_width,
        instructions=instructions,
        unresolved=list(unresolved),
        configuration_sha256=configuration_digest(config),
    )
    if controllers is not None:
        isa["controllers"] = controllers
    if state is not None:
        isa["state"] = state
    if stream is not None:
        isa["stream"] = stream
    return dict(config=config, isa=isa, nums=numerics, sw=software.software(config["parameters"]), app=application)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label}: expected a positive integer")


def _validate_stages(name, stages, instructions):
    for stage in stages:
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
            "sw": {"configuration", "memories", "address_spaces", "mappings", "programming", "transfers"},
            "nums": {"formats", "functions", "reductions", "policy"},
            "isa": {"xlen", "instructions"},
            "app": {"matmuls", "workloads", "acceptance"},
        }
        optional = {
            "sw": {"readout_bindings", "storage_resources", "resources", "elementwise_mappings", "timing", "host", "move_mappings",
                   "row_programs", "dataflow", "indexed", "region_mappings", "host_work_limits"},
            "app": {"reference_kernels"},
            "isa": {"stream", "configuration_sha256", "state", "controllers"},
            "nums": {"readouts", "regression", "elementwise"},  # absent budgets select exact comparison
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
            expected = configuration_digest(cfg)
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
            if set(memory) - {"bank_mapping"} != {"bytes", "banks", "row_elements", "format", "address_unit"}:
                raise ValueError(f"{name}: invalid memory fields")
            for field in ("bytes", "row_elements"):
                _positive(memory[field], name + "." + field)
            if "bank_mapping" in memory and (memory["bank_mapping"] not in ("contiguous_rows", "interleaved_rows")
                                             or memory["banks"] is None or memory["address_unit"].get("kind") != "local_row"):
                raise ValueError(f"{name}: invalid row bank mapping")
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
        if "resources" in self.software:
            from .hardware.schedule import Resource

            entries = self.software["resources"]
            if not isinstance(entries, list) or any(not isinstance(r, dict) or
                    set(r) != {"name", "capacity", "initiation_interval"} for r in entries):
                raise ValueError("invalid resource declarations")
            if len({Resource(**r).name for r in entries}) != len(entries):
                raise ValueError("duplicate resource name")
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
        if "host_work_limits" in self.software:
            limits = self.software["host_work_limits"]
            if not isinstance(limits, dict) or not limits or not set(limits) <= HOST_WORK_LIMITS:
                raise ValueError(f"host_work_limits must state one or more of {sorted(HOST_WORK_LIMITS)}")
            for name, limit in limits.items():
                if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
                    raise ValueError(f"host_work_limits.{name} must be a finite number of at least 0")
        transfers = self.software["transfers"]
        if not isinstance(transfers, dict):
            raise ValueError("transfers must be a dictionary; a design without a data mover states none")
        for name, mover in transfers.items():
            if (not isinstance(name, str) or not name.isidentifier() or not isinstance(mover, dict)
                    or set(mover) - {"channels", "unordered"} != set(TRANSFER_DIRECTIONS)):
                raise ValueError(f"{name}: a data mover states its load and store limits and, when software "
                                 "selects one, its channels; it may name the directions it leaves unordered")
            if set(mover.get("unordered", ())) - set(TRANSFER_DIRECTIONS):
                raise ValueError(f"{name}: unordered may only name {' and '.join(TRANSFER_DIRECTIONS)}")
            if "channels" in mover:
                _positive(mover["channels"], f"{name}.channels")
            for direction in TRANSFER_DIRECTIONS:
                limit, where = mover[direction], f"{name}.{direction}"
                if not isinstance(limit, dict) or set(limit) != set(TRANSFER_LIMITS):
                    raise ValueError(f"{where}: a transfer limit states {', '.join(TRANSFER_LIMITS)}")
                for field in TRANSFER_LIMITS:
                    _positive(limit[field], f"{where}.{field}")
                if limit["max_row_bytes"] % limit["size_multiple"]:
                    raise ValueError(f"{where}: the row bound is not a whole number of size units")
        _positive(self.isa["xlen"], "host register width")
        if self.isa["xlen"] > 64:
            raise ValueError("host register width exceeds the supported domain")
        from .numerics.declarations import Codebook
        from .numerics.quantizer import SymmetricQuantization

        def check_policy(policy):
            if not isinstance(policy, dict):
                raise ValueError("expected an arithmetic policy")
            if "quantization" in policy:
                SymmetricQuantization.from_record(policy["quantization"])

        check_policy(self.numerics["policy"])
        for fmt in self.numerics["policy"].get("projection_formats", ()):
            if fmt.get("payload_kind") == "codebook_index":
                native = Codebook.from_record(fmt.get("native_codebook"))
                if (native.entries != fmt.get("codebook_entries") or native.table_bytes != fmt.get("codebook_bytes")
                        or native.entry_bits != fmt.get("operand", {}).get("bits")
                        or native.entries.bit_length() - 1 != fmt.get("stored_bits_per_element")
                        or type(fmt.get("elements_per_byte")) is not int
                        or fmt["elements_per_byte"] * fmt["stored_bits_per_element"] != 8):
                    raise ValueError("native codebook differs from the declared element or index format")
            elif "native_codebook" in fmt:
                raise ValueError("a native codebook requires indexed operands")
        validate_modes(self.isa["instructions"])
        validate_controllers(self.isa)
        if "stream" in self.isa:
            stream_rules(self.isa)
        instructions = {row["id"]: row for row in self.isa["instructions"]}
        validate_forbidden(self.isa["instructions"])
        for name, reduction in self.numerics["reductions"].items():
            if set(reduction) - {"policy"} != {"operand", "partial_sum", "accumulator", "result", "mac", "add", "readout", "unsupported"}:
                raise ValueError(f"{name}: invalid reduction fields")
            if "policy" in reduction and (not isinstance(reduction["policy"], dict) or not reduction["policy"].get("model")):
                raise ValueError(f"{name}: reduction policy requires an arithmetic model")
            if "policy" in reduction:
                check_policy(reduction["policy"])
                policy = reduction["policy"]
                if "codebook_bytes_per_pair" in policy or "tile_codebook" in policy:
                    stride = policy.get("codebook_bytes_per_pair")
                    if type(stride) is not int or stride < 0:
                        raise ValueError("expected a nonnegative codebook stride")
                    if stride or "tile_codebook" in policy:
                        tile = Codebook.from_record(policy.get("tile_codebook"))
                        operand = self.numerics["formats"].get(reduction["operand"], {})
                        layouts = [row for row in self.numerics["policy"].get("projection_formats", ())
                                   if row.get("config_code") == policy.get("execute_format")
                                   and row.get("operand") == {"name": operand.get("name"), "bits": operand.get("bits")}
                                   and "native_codebook" in row]
                        if (tile.table_bytes != stride
                                or tile.entry_bits != operand.get("bits") or len(layouts) != 1
                                or layouts[0]["elements_per_byte"] != tile.group_size
                                or layouts[0].get("codebook_entries") != tile.entries):
                            raise ValueError("tile codebook must match the paired index and operand layout")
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
            extra = {"indexing", "retained_inputs"} & set(mapping)
            if (set(mapping) - extra != {"operation", "tile", "reduction", "operand_storage", "result_storage", "stages",
                                         "transpose_weights", "weight_slots", "result"}
                    or extra and len(extra) != 2):
                raise ValueError(f"{name}: invalid mapping fields")
            if len(mapping["tile"]) != 3 or mapping["operation"] != "matmul":
                raise ValueError("this format admits matrix-product mappings")
            if extra:
                Contraction.read_matmul(mapping["indexing"])
                if not set(mapping["retained_inputs"]) <= {"lhs", "rhs"}:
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
            if not {mapping["operand_storage"], mapping["result_storage"]} <= memories.keys() | self.isa.get("state", {}).keys():
                raise ValueError(f"{name}: unknown physical storage")
            _validate_stages(name, mapping["stages"], instructions)
        self._validate_timing(instructions)
        host = self.software.get("host", {"extensions": []})
        if (not isinstance(host, dict) or set(host) != {"extensions"} or not isinstance(host["extensions"], list)
                or any(not isinstance(name, str) or not name.isidentifier() for name in host["extensions"])):
            raise ValueError("host lists the instruction-set extensions of the control CPU")
        from .numerics.elementwise import (
            validate_elementwise,
            validate_moves,
            validate_row_programs,
        )
        from .numerics.readout import validate_readouts
        from .numerics.regions import validate_regions

        validate_issue(self.isa, memories)
        validate_operands(self.isa, memories, self.numerics["formats"], self.numerics)
        validate_regions(self)
        for name, region in self.software.get("region_mappings", {}).items():
            _validate_stages(name, region["stages"], instructions)
        validate_readouts(self)
        validate_elementwise(self, instructions)
        validate_row_programs(self, instructions)
        validate_moves(self, instructions)
        if "indexed" in self.software:
            from .kernels import validate_kernels
            validate_kernels(self)
        if "dataflow" in self.software:
            from .dataflow import validate
            names = {name for group in ("mappings", "elementwise_mappings", "move_mappings", "indexed")
                     for name in self.software.get(group, {})}
            validate(self.software["dataflow"], names)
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
            if case["mapping"] not in self.software["mappings"]:
                raise ValueError("test references an unknown mapping")
            for axis in ("m", "k", "n"):
                _positive(case[axis], "case extent")
            if case["input_bound"] is not None and (type(case["input_bound"]) is not int or case["input_bound"] < 0):
                raise ValueError("test input bound must be a nonnegative integer")
            if type(case["seed"]) is not int or case["seed"] < 0:
                raise ValueError("test seed must be a nonnegative integer")
        if generators.keys() - seen:
            raise ValueError("authored input generator references an unknown case")
        validate_workloads(self.application["workloads"], seen)
        canonical(self.record())

    def reduction_policy(self, mapping: str) -> Record:
        reduction = self.software["mappings"][mapping]["reduction"]
        return self.numerics["reductions"][reduction].get("policy", self.numerics["policy"])

    def _validate_timing(self, instructions):
        """Issue timing belongs to a design whose software places the waits."""
        timing = self.software.get("timing")
        if timing is None:
            return
        if (not isinstance(timing, dict) or set(timing) - {"register_holds"} != {"issue_period", "transfers", "mappings"}
                or not set(timing["mappings"]) <= set(self.software["mappings"]) or not set(timing["transfers"]) <= set(instructions)
                or self.software["programming"].get("hazard_policy") != "software_scheduled"):
            raise ValueError("timing states the issue period, transfers and mappings of a software-scheduled design")
        cycles = {"issue_period": timing["issue_period"], **timing["transfers"]}
        holds = timing.get("register_holds", {})
        if not isinstance(holds, dict) or not holds.keys() <= instructions.keys():
            raise ValueError("register timing needs known instructions")
        for name, fields in holds.items():
            registers = {r["field"] for r in instructions[name].get("register_operands", ())
                         if r["register_file"] in self.isa.get("state", {})}
            if not fields or not isinstance(fields, dict) or not fields.keys() <= registers:
                raise ValueError(f"{name}: expected timing for a declared register operand")
            cycles.update({f"{name}.{field}": count for field, count in fields.items()})
        for name, unit in timing["mappings"].items():
            flags = {"serialize_weight_fill", "serialize_accumulator_fill"}
            if set(unit) != set(UNIT_TIMING) | flags or any(type(unit[flag]) is not bool for flag in flags):
                raise ValueError(f"{name}: unit timing states {', '.join(UNIT_TIMING)} and what serializes its fills")
            cycles.update({f"{name}.{field}": unit[field] for field in UNIT_TIMING})
        for name, value in cycles.items():
            _positive(value, f"timing of {name}")

    def peak_multiplications(self):
        """The most one matrix unit multiplies a cycle: it holds a tile of weights and takes in a row of the other operand."""
        tiles = [row["tile"] for row in self.software["mappings"].values() if row["operation"] == "matmul"]
        return max((n * k for _, n, k in tiles), default=None)

    def memory(self, name):
        """A local memory, or a matrix register file with its rows numbered through the registers."""
        if name not in self.software["memories"] and name in self.isa.get("state", {}):
            bank = self.isa["state"][name]
            bits = self.numerics["formats"][bank["format"]]["bits"]
            row_bytes, rows = bank["lanes"] * bits // 8, bank["count"] * bank["rows"]
            return {"bytes": rows * row_bytes, "banks": bank["count"], "row_elements": bank["lanes"],
                    "format": bank["format"], "address_unit": {"kind": "register", "bytes": bank["rows"] * row_bytes},
                    "row_bytes": row_bytes, "rows": rows}
        memory = self.software["memories"][name]
        bits = self.numerics["formats"][memory["format"]]["bits"]
        row_bytes = memory["row_elements"] * bits // 8
        return {**memory, "row_bytes": row_bytes, "rows": memory["bytes"] // row_bytes}

    def tile_storage(self, mapping):
        """Minimum two input tiles plus one accumulator tile, without overlap."""
        self.validate()
        row = self.software["mappings"][mapping]
        reduction = self.numerics["reductions"][row["reduction"]]
        formats = self.numerics["formats"]
        m, n, k = row["tile"]
        operand = ((m * k + k * n) * formats[reduction["operand"]]["bits"] + 7) // 8
        result = (m * n * formats[reduction["accumulator"]]["bits"] + 7) // 8
        capacity = {}
        for storage, size in ((row["operand_storage"], operand), (row["result_storage"], result)):
            capacity[storage] = capacity.get(storage, 0) + size
        return {"bytes": capacity, "fits": all(size <= self.memory(name)["bytes"] for name, size in capacity.items())}
