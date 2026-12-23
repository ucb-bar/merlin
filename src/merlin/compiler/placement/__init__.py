"""Which unit runs each contraction, and what stays on the host.

Legality is Merlin's: for every unit (a design description), shared discovery
(``merlin.compiler.discovery.discover``) matches the regions that unit can run exactly.
That fixes, per contraction site, a menu of alternatives: the host (always legal) and each
unit's regions rooted at the site (a bare contraction, or with its bias preload, rectifier
and scaled exit absorbed). Pairs of products that share a retained operand are offered
separately.

The choice among legal alternatives is the plan's (``merlin.plan``, ``placement``):

    {"units": ["unit_a"],            # preference order; default: every unit, in the order given
     "prefer": "largest",             # or "smallest": how many operations a dispatch absorbs
     "shared_operands": false,        # merge two bare products that retain one operand
     "sites": {"matmul_7": "host", "matmul_9": {"unit": "unit_a", "variant": 0}}}

A plan can only choose from the menu; any other choice is refused. Float contractions are
listed as sites too, so the record says why each one stays on the host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from merlin.compiler.frontend import ir

HOST = "host"
PREFERENCES = ("largest", "smallest")
PLACEMENT_KEYS = {"units", "prefer", "shared_operands", "sites", "automatic", "execution"}


class PlacementError(ValueError):
    """A plan choice that is not among the legal alternatives."""


@dataclass
class Site:
    site: str
    op: int
    kind: str  # integer | float
    shape: list[int]
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    unit: str = HOST
    variant: int | None = None
    why: str = ""

    def record(self) -> dict[str, Any]:
        return {"site": self.site, "op": self.op, "kind": self.kind, "shape": self.shape, "placed": self.unit,
                "variant": self.variant, "why": self.why, "alternatives": self.alternatives}


@dataclass
class Placement:
    sites: list[Site]
    regions: list[tuple[str, dict[str, Any], list[str]]]  # (unit, discovered region, site names)
    shared: list[dict[str, Any]]
    units: dict[str, str]  # unit -> design sha256

    search: dict[str, Any] | None = None
    execution: str = "device"

    def record(self) -> dict[str, Any]:
        placed: dict[str, int] = {}
        for site in self.sites:
            placed[site.unit] = placed.get(site.unit, 0) + 1
        return {"schema": "merlin.placement", "units": self.units, "sites_by_placement": placed,
                **({"execution": self.execution, "device_execution": "unverified"} if self.execution != "device" else {}),
                "dispatches": len(self.regions),
                "shared_operand_dispatches": sum("retain" in r or "row_stack" in r for r in self.shared),
                **({"grouped_dispatches": self.shared} if self.shared else {}),
                "sites": [s.record() for s in self.sites]}


def _site_names(ops: list[Any], indices: list[int]) -> dict[int, str]:
    names: dict[int, str] = {}
    seen: dict[str, int] = {}
    for index in indices:
        region = ops[index].attributes.get("prov.region_id")
        base = region.data if region is not None else f"op{index}"
        seen[base] = seen.get(base, 0) + 1
        names[index] = base if seen[base] == 1 else f"{base}#{seen[base]}"
    return names


def _summary(region: dict[str, Any], variant: int, unit: str) -> dict[str, Any]:
    return {"unit": unit, "variant": variant, "mapping": region["mapping"], "exit": region["exit"],
            "absorbs": len(region["ops"]) - 1, "parameters": region["parameters"]}


def _validate(plan: dict[str, Any], units: list[str]) -> dict[str, Any]:
    unknown = set(plan) - PLACEMENT_KEYS
    if unknown:
        raise PlacementError(f"placement plan has unknown keys {sorted(unknown)}")
    order = plan.get("units", units)
    if not isinstance(order, list) or len(set(order)) != len(order) or not set(order) <= set(units):
        raise PlacementError(f"placement units {order} must be distinct units of {units}")
    if plan.get("prefer", "largest") not in PREFERENCES:
        raise PlacementError(f"prefer must be one of {PREFERENCES}")
    if type(plan.get("shared_operands", False)) is not bool:
        raise PlacementError("shared_operands is true or false")
    if not isinstance(plan.get("sites", {}), dict):
        raise PlacementError("sites maps a site name to 'host' or {unit, variant}")
    auto = plan.get("automatic")
    if auto is not None:
        if not isinstance(auto, dict) or set(auto) - {"limit", "selections", "cost_models", "tile_reuse", "priority"}:
            raise PlacementError("automatic accepts limit, selections, cost_models, tile_reuse and priority")
        if auto.get("priority", "round_robin") not in ("round_robin", "device_first"):
            raise PlacementError("automatic priority is round_robin or device_first")
        if not isinstance(auto.get("tile_reuse", {}), dict):
            raise PlacementError("tile_reuse must map a program key to a list of residency choices")
        if not isinstance(auto.get("cost_models", {}), dict):
            raise PlacementError("cost_models must map a program key to its cycle model")
        limit = auto.get("limit", 64)
        if type(limit) is not int or not 1 <= limit <= 4096 or not isinstance(auto.get("selections", {}), dict):
            raise PlacementError("automatic requires a limit in [1,4096] and a selections mapping")
    return {"automatic": auto, "units": order, "prefer": plan.get("prefer", "largest"),
            "shared_operands": plan.get("shared_operands", False), "sites": plan.get("sites", {})}


def place(text: str, designs: list[Any], plan: dict[str, Any] | None = None, *, benchmark=None, identity=None,
          dialects=(), virtual_inputs=None, ordered_mappings=None) -> Placement:
    """Place every contraction site of a normalized (and transformed) program."""
    from merlin.compiler.discovery import discover

    names = [d.name for d in designs]
    if len(set(names)) != len(names) or HOST in names:
        raise PlacementError(f"units must have distinct names other than {HOST!r}: {names}")
    execution = (plan or {}).get("execution", "device")
    if execution == "ordered" and not ordered_mappings:
        raise PlacementError("ordered placement requires declared dispatch_ordered mappings")
    if execution not in ("device", "virtual", "ordered") or (execution != "device") != (virtual_inputs is not None):
        raise PlacementError("virtual or ordered placement requires concrete inputs")
    if execution != "device":
        from merlin.common.digest import sha256_bytes

        if execution == "virtual" and benchmark is not None:
            raise PlacementError("virtual placement has no device timing runner")
        identity = [execution, identity, [(str(x.dtype), x.shape, sha256_bytes(x.tobytes())) for x in virtual_inputs]]
    plan = _validate(plan or {}, names)
    module = ir.parse(text, dialects=dialects)
    if execution != "device":
        module.verify()
    ops = list(ir.entry_function(module).body.block.ops)
    indices = [i for i, op in enumerate(ops) if ir.integer_contraction(op) or ir.float_contraction(op)]
    site_name = _site_names(ops, indices)
    sites = {i: Site(site_name[i], i, "integer" if ir.integer_contraction(ops[i]) else "float",
                     [d for v in ops[i].inputs for d in v.type.get_shape()]) for i in indices}
    menus: dict[int, dict[str, list[dict[str, Any]]]] = {i: {} for i in indices}
    pairs: list[tuple[str, dict[str, Any]]] = []
    stacks = []
    refusals = []
    for design in designs:
        if execution != "device":
            from merlin.compiler.discovery.virtual import (
                ordered_regions,
                virtual_regions,
            )

            found = (virtual_regions(design, module, virtual_inputs) if execution == "virtual" else
                     ordered_regions(design, module, virtual_inputs, ordered_mappings.get(design.name, ())))
            refusals.extend(dict(r, unit=design.name) for r in found["refusals"])
            for region in found["regions"]:
                for root in region["roots"]:
                    if root not in sites:
                        sites[root] = Site(f"op{root}", root, "float", list(ops[root].results[0].type.get_shape()))
                        menus[root] = {}
                if len(region["roots"]) > 1:
                    stacks.append((design.name, region))
                else:
                    menus[root].setdefault(design.name, []).append(region)
            continue
        found = discover(design, module, regions_only=True)
        refusals.extend(dict(r, unit=design.name) for r in found["refusals"])
        base = [r for r in found["regions"] if "retain" not in r["parameters"]]
        pairs.extend((design.name, r) for r in found["regions"] if "retain" in r["parameters"])
        if plan["automatic"] is not None:
            stacks.extend((design.name, r) for r in found.get("grouped_products", ()))
        for region in base:
            root = region["ops"][0]
            menus[root].setdefault(design.name, []).append(region)
    for index, site in sites.items():
        site.alternatives = [{"unit": HOST, "variant": None}] + [
            _summary(region, k, unit) for unit in names for k, region in enumerate(menus[index].get(unit, []))]

    unknown = set(plan["sites"]) - {s.site for s in sites.values()}
    if unknown:
        raise PlacementError(f"the plan names sites the program does not have: {sorted(unknown)[:5]}")
    chosen: dict[int, tuple[str, dict[str, Any]]] = {}
    for index, site in sites.items():
        choice = plan["sites"].get(site.site)
        if choice == HOST:
            site.why = "plan: host"
            continue
        if choice is not None:
            if not isinstance(choice, dict) or set(choice) != {"unit", "variant"}:
                raise PlacementError(f"{site.site}: a choice is 'host' or {{unit, variant}}, not {choice!r}")
            menu = menus[index].get(choice["unit"], [])
            if type(choice["variant"]) is not int or not 0 <= choice["variant"] < len(menu):
                raise PlacementError(f"{site.site}: {choice} is not a legal alternative "
                                     f"({len(menu)} on {choice['unit']!r})")
            unit, variant, why = choice["unit"], choice["variant"], "plan"
        else:
            unit = next((u for u in plan["units"] if menus[index].get(u)), None)
            if unit is None:
                site.why = ("no preferred unit has a legal region for it" if menus[index]
                            else "no unit has a legal region for it")
                continue
            sizes = [len(r["ops"]) for r in menus[index][unit]]
            target = max(sizes) if plan["prefer"] == "largest" else min(sizes)
            variant, why = sizes.index(target), f"default: {plan['prefer']} legal region on the first preferred unit"
        site.unit, site.variant, site.why = unit, variant, why
        chosen[index] = (unit, menus[index][unit][variant])

    shared: list[dict[str, Any]] = []
    if plan["shared_operands"]:
        for unit, pair in pairs:
            first, second = pair["ops"]
            if plan["automatic"] is not None and any(sites[i].site in plan["sites"] for i in (first, second)):
                continue
            if not all(i in chosen and chosen[i][0] == unit and chosen[i][1]["ops"] == [i]
                       and chosen[i][1]["mapping"] == pair["mapping"] and chosen[i][1]["exit"] == pair["exit"]
                       for i in (first, second)):
                continue
            del chosen[first], chosen[second]
            chosen[first] = (unit, pair)
            for i in (first, second):
                sites[i].why += f"; shares its {pair['parameters']['retain']} with {sites[second if i == first else first].site}"
            shared.append({"unit": unit, "sites": [sites[first].site, sites[second].site],
                           "retain": pair["parameters"]["retain"]})

    covered: set[int] = set()
    regions = []
    for index in sorted(chosen):
        unit, region = chosen[index]
        if covered & set(region["ops"]):
            raise PlacementError(f"regions overlap at {sites[index].site}")
        covered.update(region["ops"])
        regions.append((unit, region, [sites[i].site for i in region["ops"] if i in sites]))
    units = {d.name: d.sha256 for d in designs}
    result = Placement(list(sites.values()), regions, shared, units, execution=execution)
    auto = plan["automatic"]
    if auto is None:
        return result

    from .automatic import select
    result = select(text, ops, sites, menus, [*pairs, *stacks], plan, result, benchmark, identity, refusals)
    if execution != "device":
        result.search.update(execution=execution, device_execution="unverified")
    return result


__all__ = ["HOST", "Placement", "PlacementError", "Site", "place"]
