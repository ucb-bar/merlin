# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/schedule/pipeline/storage_contracts.py
"""Bind private allocation to RTL windows and complete software memory effects.

This is admission and actual-operand projection for the existing allocator, not
another allocation algorithm. Runtime ownership and target execution still need
independent qualification. Source addresses may be virtual before relocation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from math import prod

from merlin.compiler.schedule.kernel_ir.ir import Call, evaluate
from merlin.compiler.target.common.loops.configuration import ConfigurationAdapter, ConfigurationEffects
from merlin.compiler.target.common.pipeline.program_limits import AddressWindow, EncodedAccess
from merlin.compiler.target.common.storage.temporaries import (
    StorageAdapter,
    StorageEffects,
    StorageOptimizationUnavailable,
)
from merlin.compiler.semantic.allocation_types import Reservation, StorageBank
from merlin.compiler.hardware.isa.dialect_generation import encode_instruction
from merlin.compiler.hardware.isa.spec import resolve_fact_integer

# ---- storage_contracts -------------------------------------------------------------------------


def _fields(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"storage {label}: expected exactly {sorted(keys)}")
    return value


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def binding_value(binding, values):
    """Evaluate an already resolved byte/count binding over actual operands."""
    if "product" in binding:
        factors = [binding_value(factor, values) for factor in binding["product"]]
        if any(value <= 0 for value in factors):
            raise ValueError("logical element count dimensions must be positive")
        return binding["scale"] * prod(factors)
    return values[binding["argument"]] if "argument" in binding else binding["constant"]


def resolve_operand_binding(value, instruction, *, address_spaces=None):
    """Select an encoded typed operand; never infer a pointer unit."""
    if type(value) is not dict or len(value) != 1:
        raise ValueError("storage operand binding needs one encoded argument or integer constant")
    if "constant" in value and type(value["constant"]) is int:
        return value
    args = {a.name: a for a in instruction.arguments()}
    encoded = {f.argument for f in instruction.fields if f.argument is not None}
    if "argument" in value and type(value["argument"]) is str and value["argument"] in encoded:
        argument = args[value["argument"]]
        if argument.type.kind == "integer":
            return value
        if argument.type.kind == "address" and address_spaces == {argument.type.space} and argument.unit == "bytes":
            return value
    raise ValueError("storage operand binding must name an encoded integer or compatible byte address argument")


def resolve_element_count(factors, instruction):
    """A bounded product of explicit logical dimensions, not a scalar language."""
    if type(factors) is not list or not factors or len(factors) > 16:
        raise ValueError("element count requires one to sixteen explicit integer factors")
    resolved = [resolve_operand_binding(factor, instruction) for factor in factors]
    if any("constant" in factor and factor["constant"] <= 0 for factor in resolved):
        raise ValueError("logical element count dimensions must be positive")
    return resolved


def _space(binding, values):
    if "resource" in binding:
        return binding["resource"]
    selector = values[binding["argument"]]
    for item in binding["choices"]:
        if selector == item["value"]:
            return item["resource"]
    raise ValueError("storage memory selector is outside its selected software/RTL domain")


@dataclass(frozen=True)
class StorageWindow:
    resource: str
    backing: str
    start: int
    size: int
    alignment: int
    capacity: int | None
    ownership: str


@dataclass(frozen=True)
class PrefetchAdmission:
    """Original qualified overlap pairs; capacity alone grants no overlap."""

    pairs: tuple[tuple[str, str], ...]
    max_in_flight: int | None
    queue_capacity: int | None
    qualification_identity: str | None = None

    @property
    def available(self):
        return bool(
            self.qualification_identity
            and self.pairs
            and self.max_in_flight is not None
            and self.max_in_flight >= 1
            and self.queue_capacity is not None
            and self.queue_capacity >= 1
        )


@dataclass(frozen=True)
class TemporaryStorageContract:
    banks: tuple[StorageWindow, ...]
    external: tuple[StorageWindow, ...]
    reservations: tuple[Reservation, ...]
    declarations_json: str
    prefetch: PrefetchAdmission | None = None

    def bind_prefetch(self, qualification_identity=None):
        """Missing overlap qualification/capacity retains the original order."""
        if qualification_identity is not None and (
            type(qualification_identity) is not str or not qualification_identity.strip()
        ):
            raise ValueError("prefetch requires a nonempty original overlap qualification identity")
        if self.prefetch is None:
            return None
        return replace(self.prefetch, qualification_identity=qualification_identity)

    def allocation_model(self, *, banks, reservations, external_windows, private_ownership):
        """Shared geometry/ownership admission, independent of instruction IR."""
        if private_ownership is not True or any(w.ownership != "invocation_private" for w in self.banks):
            raise StorageOptimizationUnavailable("selected storage lacks invocation-private runtime ownership")
        if any(w.ownership not in ("runtime_managed", "persistent") for w in self.external):
            raise StorageOptimizationUnavailable("selected storage lacks fixed external runtime ownership")
        if any(w.capacity is None for w in self.banks):
            raise StorageOptimizationUnavailable("selected storage RTL memory capacity is unknown")
        derived = tuple(
            StorageBank(w.resource, w.backing, w.start + w.size, "bytes", w.alignment, w.start) for w in self.banks
        )
        if banks is None:
            banks = derived
        if (
            type(banks) is not tuple
            or any(type(b) is not StorageBank for b in banks)
            or len(banks) != len(derived)
            or {b.name for b in banks} != {b.name for b in derived}
        ):
            raise ValueError("selected storage requires the declared typed memory banks")
        selected = {b.name: b for b in derived}
        for bank in banks:
            bound = selected[bank.name]
            if (
                bank.backing != bound.backing
                or bank.unit != "bytes"
                or bank.start < bound.start
                or bank.capacity > bound.capacity
                or bank.alignment % bound.alignment
            ):
                raise ValueError("storage bank disagrees with selected RTL window, alignment or physical alias")
        permitted = tuple(AddressWindow(w.resource, w.start, w.size) for w in self.external)
        if external_windows is None:
            external_windows = permitted
        if type(external_windows) is not tuple or any(type(w) is not AddressWindow for w in external_windows):
            raise ValueError("selected storage needs explicit immutable external address windows")
        for window in external_windows:
            if not any(
                w.space == window.space and w.start <= window.start and window.start + window.size <= w.start + w.size
                for w in permitted
            ):
                raise ValueError("runtime external window exceeds its selected software/RTL address window")
        if type(reservations) is not tuple or any(type(r) is not Reservation for r in reservations):
            raise ValueError("selected storage reservations must be typed byte intervals")
        reservations = _reservations((*self.reservations, *reservations), banks)
        return banks, reservations, external_windows

    def bind(
        self, isa, adapter, *, banks, reservations, external_windows, private_ownership, configuration_adapter=None
    ):
        """Derive geometry and check existing runtime/allocation premises."""
        if type(adapter) is not StorageAdapter or not adapter.qualification_identity:
            raise ValueError("selected storage requires an independently qualified effect/rewrite adapter")
        banks, reservations, external_windows = self.allocation_model(
            banks=banks,
            reservations=reservations,
            external_windows=external_windows,
            private_ownership=private_ownership,
        )
        declarations = json.loads(self.declarations_json)
        if configuration_adapter is not None and (
            type(configuration_adapter) is not ConfigurationAdapter
            or configuration_adapter.configuration_identity != adapter.configuration_identity
        ):
            raise ValueError("storage configuration checks require the same selected hardware and typed adapter")

        def project(call):
            if type(call) is not Call or call.instr not in declarations:
                return None  # Unknown operations are conservative barriers.
            if call.unit or call.produces or call.awaits or call.stages or call.sets or call.assumes:
                return None
            try:
                values = {key: evaluate(value, {}) for key, value in call.args}
            except ValueError:
                return None
            if len(values) != len(call.args):
                raise ValueError("selected storage operands contain duplicate bindings")
            encode_instruction(isa, call.instr, values)
            declaration = declarations[call.instr]
            state = None
            if declaration["requires_configuration"]:
                if configuration_adapter is None:
                    raise StorageOptimizationUnavailable(
                        "selected persistent-state effects require independent configuration qualification"
                    )
                state = configuration_adapter.project(call)
                if type(state) is not ConfigurationEffects:
                    raise StorageOptimizationUnavailable("selected configuration effects or RTL capacity are unknown")
            accesses = tuple(
                EncodedAccess(
                    _space(a["space"], values),
                    binding_value(a["start"], values),
                    binding_value(a["size"], values),
                    a["writes"],
                )
                for a in declaration["accesses"]
            )
            completion = declaration["completion"]
            if completion == "unknown":
                return None
            token = None if declaration["token"] is None else str(binding_value(declaration["token"], values))
            waits = tuple(str(binding_value(binding, values)) for binding in declaration["waits"])
            effect = adapter.project(call)
            if type(effect) is not StorageEffects:
                return None
            if (
                effect.accesses != accesses
                or effect.completion != completion
                or effect.token != token
                or effect.waits != waits
                or effect.exact_copy != declaration["exact_copy"]
            ):
                raise ValueError("provider storage effects disagree with selected operands or software completion")
            if (
                effect.elementwise is not None
                and declaration["nonmemory_effects"]
                and not declaration["configuration_reads"]
            ):
                raise ValueError("selected storage cannot treat extra execution effects as pure elementwise arithmetic")
            addresses = {a["start"]["argument"] for a in declaration["accesses"] if "argument" in a["start"]}
            preserved = {key: value for key, value in values.items() if key not in addresses}
            # Every nonaddress argument and the selected operation semantics
            # survive relocation, even if a provider accidentally omits them.
            key = hashlib.sha256(
                _json(
                    (
                        call.instr,
                        declaration["semantics"],
                        preserved,
                        effect.semantic_key,
                        asdict(state) if state is not None else None,
                    )
                ).encode()
            ).hexdigest()
            return replace(effect, semantic_key=key)

        return banks, reservations, external_windows, replace(adapter, project=project)


def _reservations(rows, banks):
    """Union overlapping typed reservations in canonical backing coordinates."""
    by_name = {b.name: b for b in banks}
    for r in rows:
        bank = by_name.get(r.storage)
        if bank is None or r.start < bank.start or r.start + r.extent > bank.capacity:
            raise ValueError("selected reservation exceeds its declared memory view")
    result, ends = [], {}
    for r in sorted(rows, key=lambda r: (by_name[r.storage].backing, r.start, -r.extent, r.storage)):
        backing = by_name[r.storage].backing
        start = max(r.start, ends.get(backing, r.start))
        end = r.start + r.extent
        if start < end:
            result.append(Reservation(r.storage, start, end - start))
        ends[backing] = max(end, ends.get(backing, end))
    return tuple(result)


def resolve_storage_contract(declaration, facts, isa, *, configuration=None):
    keys = ("schema", "banks", "external", "reservations", "instructions")
    if type(declaration) is not dict or set(declaration) not in (set(keys), {*keys, "prefetch"}):
        raise ValueError("storage contract has unknown or missing fields")
    row = declaration
    if row["schema"] != "merlin.temporary_storage_contract.v1":
        raise ValueError("unknown temporary storage contract version")
    resources = {r.name: r for r in isa.resources}

    def windows(section, local):
        if type(section) is not dict or not section or len(section) > 256:
            raise ValueError("storage windows must be bounded nonempty resource mappings")
        result = []
        for name, item in section.items():
            _fields(
                item,
                ("backing", "start", "size", "ownership", "alignment")
                if local
                else ("backing", "start", "size", "ownership"),
                "window",
            )
            resource = resources.get(name) if type(name) is str else None
            if resource is None or resource.kind != "memory" or resource.unit != "bytes":
                raise ValueError("storage windows require ISA byte memory resources")
            if type(item["backing"]) is not str or not item["backing"]:
                raise ValueError("storage windows require canonical physical backing identities")
            if item["ownership"] not in ("invocation_private", "runtime_managed", "persistent", "unknown"):
                raise ValueError("storage ownership must be explicitly declared or unknown")
            start = resolve_fact_integer(item["start"], facts, label="storage window start")
            size = resolve_fact_integer(item["size"], facts, label="storage window size", minimum=1)
            alignment = (
                resolve_fact_integer(item["alignment"], facts, label="storage alignment", minimum=1) if local else 1
            )
            if resource.capacity is not None and start + size > resource.capacity:
                raise ValueError("storage window exceeds its selected RTL resource capacity")
            result.append(
                StorageWindow(name, item["backing"], start, size, alignment, resource.capacity, item["ownership"])
            )
        return tuple(result)

    banks, external = windows(row["banks"], True), windows(row["external"], False)
    if {w.resource for w in banks} & {w.resource for w in external}:
        raise ValueError("private and external storage resources must be distinct")
    if {w.backing for w in banks} & {w.backing for w in external}:
        raise ValueError("private storage cannot alias external or persistent runtime state")
    if len({w.backing for w in external}) != len(external):
        raise ValueError("distinct external resource aliases need a qualified canonical projection before allocation")
    by_name = {w.resource: w for w in (*banks, *external)}
    if type(row["reservations"]) is not list or len(row["reservations"]) > 4096:
        raise ValueError("storage reservations must be a bounded list")
    reservations = []
    for item in row["reservations"]:
        _fields(item, ("resource", "start", "size", "purpose"), "reservation")
        if (
            type(item["resource"]) is not str
            or item["resource"] not in {w.resource for w in banks}
            or type(item["purpose"]) is not str
            or not item["purpose"]
        ):
            raise ValueError("storage reservation requires a local resource and explicit purpose")
        reservations.append(
            Reservation(
                item["resource"],
                resolve_fact_integer(item["start"], facts, label="storage reservation start"),
                resolve_fact_integer(item["size"], facts, label="storage reservation size", minimum=1),
            )
        )
    instructions = row["instructions"]
    if type(instructions) is not dict or len(instructions) > 4096:
        raise ValueError("storage instructions must be a bounded mapping")
    normalized = {}
    for name, declaration in instructions.items():
        instruction = isa.instruction(name)
        item = _fields(declaration, ("accesses", "completion", "token", "waits", "exact_copy"), "effects")
        if (
            item["completion"] not in ("synchronous", "asynchronous", "wait", "unknown")
            or type(item["exact_copy"]) is not bool
        ):
            raise ValueError("storage completion and copy semantics must be explicit")
        if (
            type(item["accesses"]) is not list
            or len(item["accesses"]) > 256
            or type(item["waits"]) is not list
            or len(item["waits"]) > 256
        ):
            raise ValueError("storage accesses and completion waits must be bounded lists")

        def binding(value, *, address_spaces=None):
            return resolve_operand_binding(value, instruction, address_spaces=address_spaces)

        def space(value):
            if type(value) is dict and set(value) == {"resource"} and type(value["resource"]) is str:
                choices = [(None, value["resource"])]
                resolved = value
            else:
                _fields(value, ("argument", "choices"), "memory selector")
                binding({"argument": value["argument"]})
                if type(value["choices"]) is not list or not value["choices"] or len(value["choices"]) > 256:
                    raise ValueError("storage memory selector requires bounded explicit resource choices")
                choices = []
                for choice in value["choices"]:
                    _fields(choice, ("value", "resource"), "memory choice")
                    choices.append(
                        (
                            resolve_fact_integer(choice["value"], facts, label="storage memory selector"),
                            choice["resource"],
                        )
                    )
                if len({number for number, _ in choices}) != len(choices):
                    raise ValueError("storage memory selector has duplicate encodings")
                resolved = {
                    "argument": value["argument"],
                    "choices": [dict(value=number, resource=resource) for number, resource in choices],
                }
            if any(type(resource) is not str or resource not in by_name for _, resource in choices):
                raise ValueError("storage accesses require declared private or external memory windows")
            return resolved, {resource for _, resource in choices}

        accesses, coverage = [], {"reads": set(), "writes": set()}
        for access in item["accesses"]:
            _fields(access, ("space", "start", "size", "writes"), "access")
            if type(access["writes"]) is not bool:
                raise ValueError("storage access direction must be Boolean")
            resolved, names = space(access["space"])
            start_binding = binding(access["start"], address_spaces=names)
            size = access["size"]
            if type(size) is dict and set(size) == {"elements", "element_bits"}:
                bits = resolve_fact_integer(size["element_bits"], facts, label="storage element bits", minimum=1)
                if bits % 8:
                    raise ValueError("storage element widths must have a complete byte representation")
                size_binding = {"product": resolve_element_count(size["elements"], instruction), "scale": bits // 8}
            else:
                size_binding = binding(size)
            if "constant" in start_binding and names & {w.resource for w in banks}:
                raise ValueError("private storage addresses must be explicit relocatable ISA arguments")
            accesses.append({**access, "space": resolved, "start": start_binding, "size": size_binding})
            coverage["writes" if access["writes"] else "reads"].update(names)
        for value in item["waits"]:
            binding(value)
        if item["token"] is not None:
            binding(item["token"])
        completion = item["completion"]
        if (
            (completion == "asynchronous") != (item["token"] is not None)
            or (completion == "wait") != bool(item["waits"])
            or completion == "wait"
            and accesses
        ):
            raise ValueError("storage software tokens must describe actual launches or pure completion waits")
        effects, semantics = json.loads(instruction.effects_json), json.loads(instruction.semantics_json)
        if effects == {"status": "unknown"} or semantics == {"status": "unknown"}:
            raise ValueError("storage instructions require complete ISA effects and explicit operation semantics")
        for kind in ("reads", "writes"):
            if {r for r in effects[kind] if resources[r].kind == "memory"} != coverage[kind]:
                raise ValueError("storage access coverage disagrees with ISA memory or persistent-state effects")
        state = {r for kind in ("reads", "writes") for r in effects[kind] if resources[r].kind == "state"}
        config = configuration.get(name) if configuration is not None else None
        if state and config is None:
            raise ValueError("storage persistent-state effects require matching selected configuration declarations")
        if state:
            for kind, fields in (("reads", config["reads"]), ("writes", config["writes"] + config["clobbers"])):
                if {r for r in effects[kind] if resources[r].kind == "state"} != {f["resource"] for f in fields}:
                    raise ValueError("storage persistent-state coverage differs from selected configuration effects")
        nonmemory = any(resources[r].kind != "memory" for kind in ("reads", "writes") for r in effects[kind])
        # Scalar semantics may depend on established settings, but removing a
        # scalar instruction must never remove configuration writes/clobbers.
        readonly = (
            bool(state)
            and config["ordered"]
            and not config["writes"]
            and not config["clobbers"]
            and all(resources[r].kind in ("memory", "state") for kind in ("reads", "writes") for r in effects[kind])
        )
        if item["exact_copy"] and nonmemory:
            raise ValueError("storage exact copy cannot discard additional ISA execution or state effects")
        if item["exact_copy"] and (
            completion not in ("synchronous", "asynchronous")
            or len(accesses) != 2
            or accesses[0]["writes"]
            or not accesses[1]["writes"]
        ):
            raise ValueError("storage exact copy requires one read and write with explicit completion")
        normalized[name] = {
            **item,
            "accesses": accesses,
            "semantics": semantics,
            "nonmemory_effects": nonmemory,
            "requires_configuration": bool(state),
            "configuration_reads": readonly,
        }
    prefetch = None
    if "prefetch" in row:
        item = _fields(
            row["prefetch"], ("schema", "max_in_flight", "queue_capacity", "pairs", "independence"), "prefetch contract"
        )
        if item["schema"] != "merlin.async_prefetch.v1" or item["independence"] != "memory_disjoint":
            raise ValueError("prefetch requires its exact qualified memory-disjoint overlap schema")

        def capacity(reference, label):
            if reference is None:
                return None
            _fields(reference, ("fact",), label)
            path = reference["fact"]
            if (
                type(path) is not list
                or not path
                or any(not (type(p) is str and p or type(p) is int and p >= 0) for p in path)
            ):
                raise ValueError("prefetch capacity requires a structural fact path or null UNKNOWN")
            current = facts
            for part in path:
                try:
                    current = current[part]
                except (KeyError, IndexError, TypeError):
                    return None
            if current is None or current == "UNKNOWN":
                return None
            return resolve_fact_integer(reference, facts, label=label)

        if type(item["pairs"]) is not list or len(item["pairs"]) > 4096:
            raise ValueError("prefetch overlap pairs require a bounded explicit list")
        pairs = []
        for pair in item["pairs"]:
            _fields(pair, ("launch_instruction", "crossed_instruction"), "prefetch pair")
            launch, crossed = pair["launch_instruction"], pair["crossed_instruction"]
            if type(launch) is not str or type(crossed) is not str or (launch, crossed) in pairs:
                raise ValueError("prefetch overlap pairs require unique exact ISA instruction names")
            left, right = normalized.get(launch), normalized.get(crossed)
            if (
                left is None
                or right is None
                or left["completion"] != "asynchronous"
                or not left["exact_copy"]
                or right["completion"] != "synchronous"
                or left["nonmemory_effects"]
                or right["nonmemory_effects"]
            ):
                raise ValueError("prefetch pairs require an async exact copy and memory-only synchronous form")
            pairs.append((launch, crossed))
        prefetch = PrefetchAdmission(
            tuple(pairs),
            capacity(item["max_in_flight"], "prefetch max in flight"),
            capacity(item["queue_capacity"], "prefetch queue capacity"),
        )
    return TemporaryStorageContract(banks, external, tuple(reservations), _json(normalized), prefetch)
