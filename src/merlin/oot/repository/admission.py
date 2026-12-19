"""Join ATen sites to device candidates and report conditional precision options."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import contract_digest
from merlin.contracts.dialects.virtual import virtual_tile_signatures

from .dispatch_catalog import _file, read_catalog


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _binding_rows(source_sites, positions_by_site, received_sites, covered, proposals, *, has_provenance):
    sites = []
    for site in source_sites:
        positions = sorted(positions_by_site[site["site"]])
        device = [i for i in positions if covered[i]]
        pending = sorted({mapping for i in positions for mapping in proposals.get(i, ())})
        if not has_provenance:
            state = "capture_has_no_framework_to_deployed_binding"
        elif not positions:
            state = "lost_live_binding_before_placement" if site["site"] in received_sites else "no_imported_ssa_binding"
        elif len(device) == len(positions):
            state = "all_pieces_have_device_candidates"
        elif device:
            state = "some_pieces_have_device_candidates"
        else:
            state = "precision_proposal" if pending else "no_device_candidate"
        sites.append({"site": site["site"], "overload": site["overload"], "ssa_positions": positions,
                      "received_binding": site["site"] in received_sites, "device_positions": device,
                      "pending_precision_mappings": pending, "state": state})
    return {"counts": dict(Counter(row["state"] for row in sites)), "sites": sites}


def _framework_positions(bridge, original, deployed, positions):
    if bridge is None:
        return positions if original == deployed else defaultdict(set)
    source_ids = {row["site"] for row in original}
    deployed_ids = {row["site"] for row in deployed}
    result = defaultdict(set)
    for deployment, sources in bridge.items():
        if deployment not in deployed_ids or not set(sources) <= source_ids:
            raise ValueError("framework ATen bindings differ from the captured call inventories")
        for site in sources:
            result[site].update(positions[deployment])
    return result


def _original_sites(operation):
    return [site.data for site in operation.attributes.get("prov.original_sites", ())]


def _normalized_origins(bundle, program, candidate, lowering):
    """Replay normalization and the lowering's transforms with provenance; prove the result is the catalog's SSA."""
    from merlin.compiler.frontend import open_bundle
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.normalize import normalize
    from merlin.compiler.normalize.canonical import canonicalize, eliminate_dead
    from merlin.compiler.normalize.cse import eliminate_common
    from merlin.compiler.normalize.weights import STORED, bind_weight_layouts
    from merlin.compiler.pipeline import TRANSFORMS

    admitted = open_bundle(bundle)
    prepared = prepare_program(admitted.program(program), admitted.format)
    traced = normalize(prepared, trace_origins=True)
    arguments = prepared.program.arguments if prepared.program is not None else ()
    kinds = {a.index: a.kind for a in arguments}
    # The pipeline's transform and cleanup phases, on the traced module. A recreated operation keeps
    # its attributes, so its origins follow it; the equivalence check below catches any difference.
    applied = [row for row in lowering.get("transforms", ()) if row["status"] == "applied"]
    for row in applied:
        TRANSFORMS[row["pass"]].apply(traced.module, **row["options"],
                                      stored_arguments=frozenset(i for i, kind in kinds.items() if kind in STORED))
    function = ir.entry_function(traced.module)
    canonicalize(function)
    eliminate_common(function, trace_origins=True)
    eliminate_dead(function)
    if applied:
        bind_weight_layouts(function, kinds, {a.index: a.name for a in arguments})
    origins = {position: _original_sites(op) for position, op in enumerate(function.body.block.ops)}
    baseline = candidate.clone()
    for module in (traced.module, baseline):
        for op in module.walk():
            op.attributes.pop("prov.original_sites", None)
    if not traced.module.is_structurally_equivalent(baseline):
        raise ValueError(f"{program}: traced normalization differs from the catalog's SSA")
    return origins


def _add_lineage(captured, replay, name):
    for field in ("original_aten_sites", "deployed_aten_sites"):
        if replay[field] != captured[field]:
            raise ValueError(f"{name}: provenance replay changed {field}")
    original_files = {key: pin for key, pin in captured["files"].items() if key != "source.pt2"}
    replay_files = {key: pin for key, pin in replay["files"].items() if key != "source.pt2"}
    if original_files != replay_files:
        raise ValueError(f"{name}: provenance replay changed the captured program or tensors")
    return {**captured, "framework_aten_bindings": replay["framework_aten_bindings"]}


def publish_aten_admission(repository, design, *, catalog_name=None, provenance_replays=None):
    """Record the observed operations, their checked covers and pending precision variants."""
    root = Path(repository) / "experiment/dispatch"
    index = {}
    for catalog in sorted(root.glob("*/catalog.json")):
        if catalog.parent.name == "witnesses" and catalog_name is None:
            continue
        if catalog_name is not None and catalog.parent.name != catalog_name:
            continue
        directory, bundle, inventory = read_catalog(repository, catalog.parent.name, design)
        bundle_path = bundle / "bundle.json"
        bundle_programs = {row["name"]: row for row in _read_json(bundle_path)["programs"]}
        replay_path = (provenance_replays or {}).get(catalog.parent.name)
        if replay_path is not None:
            from merlin.compiler.frontend import open_bundle

            replay_programs = {program.name: program.record for program in open_bundle(replay_path.parent).programs}
            if replay_programs.keys() != bundle_programs.keys():
                raise ValueError(f"{replay_path}: provenance replay changed the program inventory")
            bundle_programs = {name: _add_lineage(row, replay_programs[name], name)
                               for name, row in bundle_programs.items()}
        precision_path = catalog.parent / "precision-proposals.json"
        precision = {}
        if precision_path.is_file():
            record = _read_json(precision_path)
            keys = ("design_sha256", "bundle_sha256")
            if any(record[key] != inventory[key] for key in keys):
                raise ValueError(f"{precision_path} describes a different bundle or design")
            precision = record["programs"]
        programs = {}
        for program, entry in inventory["programs"].items():
            source = _file(directory, entry, "placement_input")
            search_path = _file(directory, entry, "search")
            source_pin = sha256_file(source)
            search = _read_json(search_path)
            covers = defaultdict(list)
            for candidate in search["alternatives"]:
                if candidate["unit"] != "host":
                    for position in candidate["ops"]:
                        covers[position].append(candidate["id"])
            options = {p["operation"]: [f["mapping"] for f in p["options"] if f["full_panel_products"]]
                       for p in precision.get(program, ())}
            module = ir.parse(source.read_text())
            operations = ir.entry_function(module).body.block.ops
            capture = bundle_programs[program]
            bridge = capture.get("framework_aten_bindings")
            traced = {}
            if bridge:
                traced = _normalized_origins(bundle_path.parent, program, module,
                                             _read_json(source.parent / "lowering.json"))
            operators = defaultdict(list)
            positions_by_site = defaultdict(set)
            for position, op in enumerate(operations):
                sites = traced.get(position, _original_sites(op))
                for site in sites:
                    positions_by_site[site].add(position)
                if (original := op.attributes.get("prov.aten")) is None:
                    continue
                operators[original.data].append({
                    "operation": position, "source_sites": sites,
                    "ir_op": ir.op_name(op), "exact_region_ids": covers[position],
                    "pending_precision_mappings": options.get(position, []),
                })
            original = capture.get("original_aten_sites") or []
            deployed = capture.get("deployed_aten_sites") or original
            received_path = bundle_path.parent / capture["dir"] / "model.mlir"
            if sha256_file(received_path) != capture["files"]["model.mlir"]["sha256"]:
                raise ValueError(f"{received_path} differs from the capture pin")
            received = {site for op in ir.parse(received_path.read_text()).walk() for site in _original_sites(op)}
            framework_received = received if bridge is None and original == deployed else {
                site for deployment, sources in (bridge or {}).items() if deployment in received for site in sources
            }
            framework_positions = _framework_positions(bridge, original, deployed, positions_by_site)
            original_bindings = _binding_rows(original, framework_positions, framework_received, covers, options,
                                              has_provenance=bridge is not None or original == deployed)
            deployed_bindings = _binding_rows(deployed, positions_by_site, received, covers, options, has_provenance=True)
            if operators or original or deployed:
                programs[program] = {"placement_input_sha256": source_pin,
                                     "aten": dict(operators), "original_sites": original_bindings,
                                     "deployed_sites": deployed_bindings,
                                     **({"framework_aten_bindings": bridge} if bridge is not None else {})}
        if programs:
            path = catalog.parent / "aten-admission.json"
            replay_pin = ({"provenance_replay_sha256": sha256_file(replay_path)} if replay_path is not None else {})
            _write_json(path, {"design_sha256": inventory["design_sha256"],
                              "bundle_sha256": inventory["bundle_sha256"], "programs": programs, **replay_pin})
            index[catalog.parent.name] = str(path.relative_to(root))
    return index


def _floating_mappings(design):
    return [
        (name, signature, contract_digest(design, name))
        for name, signature in virtual_tile_signatures(design).items()
        if signature.element == "f8E4M3FN" or signature.lane_precision
    ]


def _precision_proposals(text, mappings):
    """Report candidate panel geometry from SSA and the selected tile contracts."""
    if not mappings:
        return []
    function = ir.entry_function(ir.parse(text))
    rows = []
    for index, op in enumerate(function.body.block.ops):
        if not ir.float_contraction(op):
            continue
        name = {key: getattr(op.attributes.get(f"prov.{key}"), "data", None)
                for key in ("region_id", "fqn", "aten")}
        record = {"operation": index, **name, "options": []}
        rows.append(record)
        batched = ir.fp32_batched_matmul(op)
        if not (batched or ir.fp32_matmul(op)) or any(
            getattr(scalar.properties.get("fastmath"), "data", ()) for scalar in op.body.block.ops
        ):
            record["reason"] = "requires ordered, zero-initialized FP32 matrix products"
            continue
        lhs, rhs = (value.type.get_shape() for value in op.inputs)
        batch_axes, (m, k), (reduction, n) = lhs[:-2], lhs[-2:], rhs[-2:]
        expected_shape = (*batch_axes, m, n)
        if rhs[:-2] != batch_axes or reduction != k or op.results[0].type.get_shape() != expected_shape:
            record["reason"] = "requires identical batch axes and matching matrix dimensions"
            continue
        if name["aten"] == "aten.convolution.default":
            if batched or getattr(op.attributes.get("prov.conv_path"), "data", None) != "im2col_matmul":
                record["reason"] = "requires a verified im2col operand layout"
                continue
            m, n = n, m
            record["source_order"] = ["weight[N,K]", "patches[K,M]"]
        elif batched:
            record["source_order"] = ["left[B,M,K]", "right[B,K,N]"]
        else:
            record["source_order"] = ["left[M,K]", "right[K,N]"]
        if min(*batch_axes, m, n, k) <= 0:
            record["reason"] = "requires positive static dimensions"
            continue
        batch = batch_axes[0] if batched else 1
        record.update(logical_mnk=[m, n, k], batch=batch)
        for mapping, signature, digest in mappings:
            tm, tn, tk = signature.mnk
            complete_panels = [m // tm, n // tn, k // tk]
            tails = [m % tm, n % tn, k % tk]
            record["options"].append({
                "mapping": mapping, "contract_sha256": digest, "tile_mnk": list(signature.mnk),
                "full_panel_grid_mnk": complete_panels, "tail_mnk": tails,
                "full_panel_products": batch * complete_panels[0] * complete_panels[1] * complete_panels[2],
                "requires": ["authorize the operand format and compare with the original output",
                             "encode concrete operands within the declared numerical domain",
                             *([] if complete_panels[2] == 1 and not tails[2] else
                               ["define how the complete K reduction is combined"]),
                             *([] if not any(tails) else ["authorize padding or a tail fallback"])],
                "status": "requires_precision_authorization" if all(complete_panels) else "no_full_tile",
            })
    return rows


def publish_precision_proposals(repository, design, *, catalog_name=None):
    """Index conditional precision paths separately from measured or exact alternatives."""
    root = Path(repository) / "experiment/dispatch"
    index = {}
    mappings = _floating_mappings(design)
    for path in sorted(root.glob("*/catalog.json")):
        if catalog_name is not None and path.parent.name != catalog_name:
            continue
        directory, _, manifest = read_catalog(repository, path.parent.name, design)
        report = {}
        for program, row in manifest["programs"].items():
            source = _file(directory, row, "placement_input")
            proposals = _precision_proposals(source.read_text(), mappings)
            if proposals:
                report[program] = proposals
        if report:
            destination = path.parent / "precision-proposals.json"
            _write_json(destination, {"design_sha256": design.sha256, "bundle_sha256": manifest["bundle_sha256"],
                                     "programs": report})
            index[path.parent.name] = str(destination.relative_to(root))
    return index
