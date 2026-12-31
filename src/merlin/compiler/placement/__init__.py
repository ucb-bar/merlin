"""Which unit runs each contraction and linear region, and what stays on the host.

Legality is Merlin's: for every unit (a design description), shared discovery
(``merlin.compiler.discovery.discover``) matches the regions that unit can run exactly.
That fixes, per ordinary contraction site, a menu of alternatives: the host and each
unit's regions rooted at the site (a bare contraction, or with its bias preload, rectifier
and scaled exit absorbed). Pairs of products that share a retained operand are offered
separately.

Explicitly bound tiles enter placement with their capture's verified numerical recipe.
Their pinned device is preferred, and an executable standard MLIR body can run on the host.

The choice among legal alternatives is the plan's (``merlin.plan``, ``placement``):

    {"units": ["unit_a"],            # preference order; default: every unit, in the order given
     "prefer": "largest",             # or "smallest": how many operations a dispatch absorbs
     "shared_operands": false,        # merge two bare products that retain one operand
     "bound_tiles": "device",        # select "host" to use verified host bodies by default
     "shared_tiles": false,           # give equal bound tiles of straight code one definition
     "trace_origins": false,          # name on a fused or shared operation every site that came into it
     "sites": {"matmul_7": "host", "matmul_9": {"unit": "unit_a", "variant": 0}}}

A plan can only choose from the menu; any other choice is refused. Float contractions are
listed as sites too, so the record says why one stays on the host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from merlin.compiler.frontend import ir

HOST = "host"
PREFERENCES = ("largest", "smallest")
TRIAL_PRIORITIES = ("round_robin", "device_first")
PLACEMENT_KEYS = {"units", "prefer", "shared_operands", "sites", "automatic", "bound_tiles", "conditional", "loops", "tensor_loops",
                  "shared_tiles", "trace_origins"}


class PlacementError(ValueError):
    """A plan choice that is not among the legal alternatives."""


@dataclass
class Site:
    site: str
    op: int
    kind: str  # integer | float | bound_tile | elementwise | move | region
    shape: list[int]
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    unit: str = HOST
    variant: int | None = None
    why: str = ""
    output_shape: list[int] | None = None

    def record(self) -> dict[str, Any]:
        return {"site": self.site, "op": self.op, "kind": self.kind, "shape": self.shape, "placed": self.unit,
                **({"output_shape": self.output_shape} if self.output_shape is not None else {}),
                "variant": self.variant, "why": self.why, "alternatives": self.alternatives}


@dataclass
class Placement:
    sites: list[Site]
    regions: list[tuple[str, dict[str, Any], list[str]]]  # (unit, discovered region, site names)
    shared: list[dict[str, Any]]
    units: dict[str, str]  # unit -> design sha256

    search: dict[str, Any] | None = None

    def record(self) -> dict[str, Any]:
        placed: dict[str, int] = {}
        for site in self.sites:
            placed[site.unit] = placed.get(site.unit, 0) + 1
        return {"schema": "merlin.placement", "units": self.units, "sites_by_placement": placed,
                "dispatches": len(self.regions) + sum(s.kind == "bound_tile" and s.unit != HOST for s in self.sites),
                "shared_operand_dispatches": sum(bool(r.keys() & {"retain", "row_stack", "column_stack", "row_batches"})
                                                 for r in self.shared),
                **({"grouped_dispatches": self.shared} if self.shared else {}),
                "sites": [s.record() for s in self.sites]}

    @property
    def host_tiles(self) -> tuple[int, ...]:
        """Bound tile occurrences to materialize on the host in source order."""
        bound = (site for site in self.sites if site.kind == "bound_tile")
        return tuple(i for i, site in enumerate(bound) if site.unit == HOST)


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
            "absorbs": len(region["ops"]) - 1, "parameters": region["parameters"],
            **({"contract_sha256": region["contract_sha256"]} if "contract_sha256" in region else {})}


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
    if any(type(plan.get(key, False)) is not bool
           for key in ("conditional", "loops", "tensor_loops", "shared_tiles", "trace_origins")):
        raise PlacementError("conditional, loops, tensor_loops, shared_tiles and trace_origins are true or false")
    if not isinstance(plan.get("sites", {}), dict):
        raise PlacementError("sites maps a site name to 'host' or {unit, variant}")
    bound_tiles = plan.get("bound_tiles", "device")
    if bound_tiles not in ("device", HOST):
        raise PlacementError("bound_tiles must be device or host")
    auto = plan.get("automatic")
    if auto is not None:
        if any(plan.get(key) for key in ("conditional", "loops", "tensor_loops")):
            raise PlacementError("structured placement does not yet support automatic timing search")
        if not isinstance(auto, dict) or set(auto) - {"limit", "selections", "covers", "cost_models", "priority",
                                                     "tile_reuse", "unmatched", "fusion", "residency", "platform"}:
            raise PlacementError("automatic accepts limit, selections, covers, cost_models, priority, tile_reuse, "
                                 "unmatched, fusion, residency and platform")
        if "platform" in auto:
            from .timeline import validate

            validate(auto["platform"])
            if any(k in auto for k in ("cost_models", "fusion")):
                raise PlacementError("choose one of platform, cost_models or fusion")
        from .policy import validate, validate_residency

        validate(auto.get("fusion", {}))
        validate_residency(auto.get("residency", []))
        if "covers" in auto and ("selections" in auto or not isinstance(auto["covers"], dict)):
            raise PlacementError("automatic covers must map program keys to component choices and replace selections")
        if auto.get("unmatched", "refuse") not in ("refuse", "default"):
            raise PlacementError("automatic unmatched is refuse or default")
        if auto.get("priority", "round_robin") not in TRIAL_PRIORITIES:
            raise PlacementError("automatic priority is round_robin or device_first")
        if not isinstance(auto.get("cost_models", {}), dict):
            raise PlacementError("cost_models must map a program key to its cycle model")
        if not isinstance(auto.get("tile_reuse", {}), dict):
            raise PlacementError("tile_reuse must map a program key to selected residency candidates")
        limit = auto.get("limit", 64)
        if type(limit) is not int or not 1 <= limit <= 4096 or not isinstance(auto.get("selections", {}), dict):
            raise PlacementError("automatic requires a limit in [1,4096] and a selections mapping")
    return {"automatic": auto, "units": order, "prefer": plan.get("prefer", "largest"),
            "shared_operands": plan.get("shared_operands", False), "sites": plan.get("sites", {}),
            "bound_tiles": bound_tiles}


def place(text: str, designs: list[Any], plan: dict[str, Any] | None = None, *, benchmark=None,
          identity=None, dialects=(), tile_recipe=None, supports_region=None, elementwise=False) -> Placement:
    """Place contractions, bound tiles, admitted scalar regions and declared linear regions in a normalized program."""
    from merlin.compiler.discovery import discover
    from merlin.compiler.discovery.regions import linear_regions
    from merlin.compiler.interface.tiles import source_tiles
    from merlin.compiler.lower.quant.tile_body import supports_host

    names = [d.name for d in designs]
    if len(set(names)) != len(names) or HOST in names:
        raise PlacementError(f"units must have distinct names other than {HOST!r}: {names}")
    plan = _validate(plan or {}, names)
    module = ir.parse(text, dialects=dialects)
    ops = list(ir.entry_function(module).body.block.ops)
    integer = {i for i, op in enumerate(ops) if ir.integer_contraction(op)}
    positions = {op: i for i, op in enumerate(ops)}
    bound, host_tiles = {}, set()
    for op, design, attrs in source_tiles(module, designs, tile_recipe):
        if op not in positions:
            raise PlacementError("a bound tile must be in the entry block")
        position = positions[op]
        bound[position] = attrs
        if supports_host(design, attrs["mapping"]):
            host_tiles.add(position)
    discovered = [(design, discover(design, module, regions_only=True, limit=None)) for design in designs]
    moved = [row["ops"] for _, report in discovered for row in report.get("moves", ()) if elementwise]
    move_regions, claimed = {row[-1] for row in moved}, {i for row in moved for i in row}
    for _, report in discovered:  # An operation of a marked region belongs to no other candidate.
        for key in {"regions", "elementwise", "direct_convolutions", "grouped_products", "float_products"} & report.keys():
            report[key] = [row for row in report[key] if claimed.isdisjoint(row["ops"])]
    scalar_regions = ({row["ops"][-1] for _, report in discovered for row in report.get("elementwise", ())}
                      if elementwise else set())
    by_name = {design.name: design for design in designs}
    linear = (linear_regions([by_name[unit] for unit in plan["units"]], ops, [report for _, report in discovered],
                             supports_region) if elementwise else {})
    linear_roots = sorted(row["ops"][-1] for rows in linear.values() for row in rows)
    indices = [i for i, op in enumerate(ops)
               if i in bound or i in integer or i in scalar_regions or i in move_regions or ir.float_contraction(op)]
    indices += linear_roots
    site_name = _site_names(ops, indices)
    sites = {}
    refusals = []
    menus: dict[int, dict[str, list[dict[str, Any]]]] = {i: {} for i in indices}
    for i in indices:
        op = ops[i]
        if i in scalar_regions or i in move_regions or i in linear_roots:
            kind = "region" if i in linear_roots else "move" if i in move_regions else "elementwise"
            sites[i] = Site(site_name[i], i, kind, list(op.results[0].type.get_shape()))
        else:
            kind = "bound_tile" if i in bound else "integer" if i in integer else "float"
            inputs = op.operands if i in bound else op.inputs
            sites[i] = Site(site_name[i], i, kind, [d for v in inputs for d in v.type.get_shape()])
            if kind == "integer" and len(op.iterator_types) == 7:
                # A window's output domain carries the effect of stride, dilation and padding.
                sites[i].output_shape = list(op.results[0].type.get_shape())
        if i in bound:
            attrs = bound[i]
            region = {
                "ops": [i], "mapping": attrs["mapping"], "exit": None, "parameters": {},
                "contract_sha256": attrs["contract_sha256"], "kind": "bound_tile",
            }
            if attrs["unit"] in plan["units"] and (supports_region is None or supports_region(region)):
                menus[i][attrs["unit"]] = [region]
            elif attrs["unit"] in plan["units"]:
                refusals.append({"code": "backend_capability", "unit": attrs["unit"], "ops": [i],
                                 "sites": [site_name[i]], "kind": "bound_tile",
                                 "mapping": attrs["mapping"], "parameters": {}})
    pairs: list[tuple[str, dict[str, Any]]] = []
    stacks = []
    reasons: dict[int, dict[str, list[str]]] = {}  # site -> unit -> distinct refusal codes
    for design, found in discovered:
        refusals.extend(dict(r, unit=design.name) for r in found["refusals"])
        for r in found["refusals"]:
            codes = reasons.setdefault(r["root"], {}).setdefault(design.name, [])
            if r["code"] not in codes:
                codes.append(r["code"])

        def admitted(regions):
            for region in regions:
                if supports_region is None or supports_region(region):
                    yield region
                else:
                    # Discovery can reject an optional epilogue while the raw product is legal.
                    # Tell the author when the backend excluded that legal route.
                    for i in region["ops"]:
                        if i in site_name:
                            codes = reasons.setdefault(i, {}).setdefault(design.name, [])
                            if "backend_capability" not in codes:
                                codes.insert(0, "backend_capability")
                    refusals.append({"code": "backend_capability", "unit": design.name, "ops": region["ops"],
                                     "sites": [site_name[i] for i in region["ops"] if i in site_name],
                                     "mapping": region["mapping"], "parameters": region["parameters"]})

        available = list(admitted(found["regions"]))
        base = [r for r in available if "retain" not in r["parameters"]]
        pairs.extend((design.name, r) for r in available if "retain" in r["parameters"])
        if plan["automatic"] is not None:
            stacks.extend((design.name, r) for r in admitted(found.get("grouped_products", ())))
        for region in (*base, *(admitted(found.get("float_products", ())) if elementwise else ())):
            root = region["ops"][0]
            menus[root].setdefault(design.name, []).append(region)
        for region in admitted(found.get("direct_convolutions", ())):
            menus[region["ops"][0]].setdefault(design.name, []).append(region)
        if elementwise:
            for region in admitted((*found.get("elementwise", ()), *found.get("moves", ()), *linear.get(design.name, ()))):
                menus[region["ops"][-1]].setdefault(design.name, []).append(region)
    for index, site in sites.items():
        site.alternatives = [
            _summary(region, k, unit) for unit in names for k, region in enumerate(menus[index].get(unit, []))]
        if index not in bound or index in host_tiles:
            host = {"unit": HOST, "variant": None}
            if index in bound:
                host.update({key: bound[index][key] for key in ("mapping", "design_sha256", "contract_sha256")})
            site.alternatives.insert(0, host)

    unknown = set(plan["sites"]) - {s.site for s in sites.values()}
    if unknown:
        raise PlacementError(f"the plan names sites the program does not have: {sorted(unknown)[:5]}")
    chosen: dict[int, tuple[str, dict[str, Any]]] = {}
    for index, site in sites.items():
        choice = plan["sites"].get(site.site)
        if index in bound:
            device = bound[index]["unit"]
            if choice == HOST or choice is None and (plan["bound_tiles"] == HOST or not menus[index]):
                if index not in host_tiles:
                    raise PlacementError(f"{site.site}: the bound numerical recipe has no verified host body")
                site.why = "bound numerical recipe: host"
            else:
                if not menus[index] or (choice is not None and (choice != {"unit": device, "variant": 0}
                                                               or type(choice["variant"]) is not int)):
                    raise PlacementError(f"{site.site}: the bound tile has no verified route for {choice!r}")
                site.unit, site.variant, site.why = device, 0, "bound numerical recipe"
            continue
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
                if not menus[index] and index in reasons:
                    site.why += " (" + "; ".join(f"{u}: {', '.join(c)}" for u, c in reasons[index].items()) + ")"
                continue
            sizes = [len(r["ops"]) for r in menus[index][unit]]
            target = max(sizes) if plan["prefer"] == "largest" else min(sizes)
            variant = sizes.index(target)
            if plan["automatic"] is None:
                variant = next((i for i, region in enumerate(menus[index][unit]) if sizes[i] == target
                                and "direct_convolution" in region["parameters"]), variant)
            why = f"default: {plan['prefer']} legal region on the first preferred unit"
        site.unit, site.variant, site.why = unit, variant, why
        chosen[index] = (unit, menus[index][unit][variant])

    shared: list[dict[str, Any]] = []
    if plan["shared_operands"]:
        for unit, pair in pairs:
            if len(pair["ops"]) != 2 or "products" in pair:
                continue  # The flag applies only to pairs of bare products.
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
    result = Placement(list(sites.values()), regions, shared, units)
    auto = plan["automatic"]
    if auto is None:
        return result

    from .automatic import select
    from merlin.compiler.discovery.connections import connections, uncovered_reductions

    placed = select(text, ops, sites, menus, [*pairs, *stacks], plan, result, benchmark, identity, refusals, designs)
    placed.search["source_connections"] = connections(ops, sites, discovered, supports_region)
    placed.search["host_reductions"] = uncovered_reductions(ops, placed.search)
    return placed


__all__ = ["HOST", "Placement", "PlacementError", "Site", "place"]
