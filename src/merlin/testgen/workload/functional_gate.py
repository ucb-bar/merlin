"""Select and replay a small CPU/interface gate from generated study evidence."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from math import prod
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json


def _read(path):
    return json.loads(path.read_text())


def _artifact(path, digest=None):
    actual = sha256_file(path)
    if digest is not None and actual != digest:
        raise ValueError(f"{path}: artifact differs from its recorded digest")
    return {"path": path, "sha256": actual}


def _placement(interface):
    if not interface.get("dispatches"):
        return "host"
    return "mixed" if interface.get("host_ops") else "device_only"


def _register(cases, name, family, artifacts, *, interface, cost, **metadata):
    if name in cases:
        raise ValueError(f"duplicate functional gate case {name}")
    cases[name] = {"family": family, "placement": _placement(interface), "execution": "cpu_interface",
                   "cost": max(1, cost), "artifacts": artifacts, "covers": set(), **metadata}
    return cases[name]


def _obligation(required, family, detail, case=None):
    level = case["placement"] if case else "uncovered"
    body = {"family": family, "detail": detail, "placement": level, "execution": "cpu_interface"}
    key = canonical_sha256(body)
    required[key] = body
    if case is not None:
        case["covers"].add(key)


def _cost(shapes):
    return sum(prod(shape) for shape in shapes)


def _bundle_files(bundle, program, interface, digest, *, declaration=None, export=None):
    manifest = bundle / "bundle.json"
    record = next(row for row in _read(manifest)["programs"] if row["name"] == program)
    directory = bundle / record["dir"]
    files = record["files"]
    if export is None:
        export = directory / next(name for name in ("source.pt2", "program.pt2") if name in files)
    artifacts = {"bundle": _artifact(manifest), "export": _artifact(export, files[export.name]["sha256"]),
                 "interface": _artifact(interface, digest)}
    golden, = {row["golden"] for row in record["results"]}
    artifacts["golden"] = _artifact(directory / golden, files[golden]["sha256"])
    if declaration is not None:
        artifacts["declaration"] = declaration
    elif "program.py" in files:
        artifacts["declaration"] = _artifact(directory / "program.py", files["program.py"]["sha256"])
    return record, artifacts


def _aten(cases, required, excluded, index, support):
    attest = _read(support)
    indexed = _read(index)["cases"]
    by_program = {row["program"]: row for row in indexed}
    by_index = {}
    for position, row in enumerate(attest["cases"]):
        program = "shared_rhs" if row["form"] == "shared_rhs" else f"case_{position:03d}"
        if program not in by_program:
            if row["status"] == "checked":
                raise ValueError(f"{program}: missing checked ATen case for {row['overload']}")
            excluded.append({"family": "aten", "overload": row["overload"], "status": row["status"]})
            continue
        entry = by_program[program]
        if row["status"] != "checked":
            raise ValueError(f"{program}: packaged ATen case has no checked registry witness")
        checked = {key: _artifact(index.parent / entry[key], digest) for key, digest in entry["sha256"].items()}
        directory = support.parent / row["directory"]
        if checked["pytorch"]["sha256"] != sha256_file(directory / "program.pt2"):
            raise ValueError(f"{program}: registry export differs from the packaged ATen case")
        lowering = _read(checked["lowering"]["path"])
        if not lowering["check"]["final"]["ok"]:
            raise ValueError(f"{program}: the packaged ATen interface did not pass")
        base, artifacts = _bundle_files(checked["bundle"]["path"].parent, program, checked["interface"]["path"],
                                       checked["interface"]["sha256"], declaration=checked.get("pytorch_source"),
                                       export=checked["pytorch"]["path"])
        case = _register(cases, f"aten/{program}", "aten", artifacts, interface=lowering["interface"],
                         cost=_cost(v["shape"] for v in base["arguments"]), program=program,
                         comparison="exact", discovery={"mapping": row["mapping"], "overload": row["overload"],
                                                        "sites": base.get("deployed_aten_sites", row["sites"])})
        by_index[position] = case
        if row["form"] == "raw":
            detail = {key: row[key] for key in ("mapping", "overload", "batched", "widened", "exit")}
            _obligation(required, "aten", detail, case)
    for mapping in attest["mappings"]:
        for requirement in mapping["obligations"]:
            detail = {key: value for key, value in requirement.items() if key not in {"case", "status"}}
            case = by_index.get(requirement.get("case")) if requirement["status"] == "satisfied" else None
            _obligation(required, "aten", detail, case)
            if case is not None:
                case.setdefault("discovery_requirements", []).append(detail)


def _conv_labels(row, tile):
    from merlin.testgen.workload.study_geometry import convolution_output

    inp, weight, *_ = row["input_shapes"]
    batch, _, height, width = inp
    out, per_group, kh, kw = weight
    options = row["options"]
    oh, ow = convolution_output((height, width), (kh, kw), options["stride"], options["padding"], options["dilation"])
    mkn = batch * oh * ow, per_group * kh * kw, out // options["groups"]
    yield {"overload": row["overload"], "mapping": row["mapping"], "kernel": [kh, kw],
           "bias": len(row["input_shapes"]) == 3, "options": options}
    # Preserve each axis's distinct shape classes for each overload and mapping.
    boundary = {axis: ("below" if dim < step else "aligned" if dim % step == 0 else "tail")
                for axis, dim, step in zip(("m", "k", "n"), mkn, tile, strict=True)}
    by_axis = {"input_channels_per_group": "k", "output_channels_per_group": "n",
               "batch": "m", "height": "m", "width": "m"}
    for axis in sorted({origin["obligation"] for origin in row["origins"]} - {"captured_options"}):
        yield {"axis": axis, "overload": row["overload"], "mapping": row["mapping"],
               "regime": boundary[by_axis[axis]]}


def _attention_labels(row):
    case = row["case"]
    q, k, _ = row["input_shapes"][:3]
    conventions = {"causal": case["causal"], "mask_dtype": case["mask_dtype"],
                   "mask_broadcast": [dim == 1 for dim in (case["mask"] or [])],
                   "grouped_heads": q[-3] != k[-3] if len(q) >= 3 else False}
    for mapping in row["mappings"]:
        yield conventions | {"mapping": mapping}
        for label in row["obligations"]:
            axis, _, extent = label.partition(":")
            regime = ("singleton" if extent == "1" else "multiple") if axis == "kv_heads" else extent
            yield {"mapping": mapping, "axis": axis, "regime": regime}


def _operators(cases, required, excluded, path, panel, family):
    tiles = {row["mapping"]: row["logical_tile_mkn"] for row in panel["functional_mapping_contracts"]
             if "logical_tile_mkn" in row}
    evidence = _read(path)
    for unresolved in evidence.get("unresolved", []):
        excluded.append({"family": family, **unresolved})
    for row in evidence["cases"]:
        if row["status"] != "checked":
            excluded.append({"family": family, "overload": row["overload"], "status": row["status"]})
            continue
        directory = path.parent / row["directory"]
        artifacts = {key: _artifact(directory / filename) for key, filename in
                     {"declaration": "program.py", "export": "program.pt2", "tensors": "tensors.npz"}.items()}
        artifacts["mlir"] = _artifact(directory / "program.mlir", row["mlir_sha256"])
        artifacts["interface"] = _artifact(directory / "interface.mlir", row["interface"]["sha256"])
        artifacts["golden"] = artifacts["tensors"]
        case = _register(cases, f"{family}/{directory.name}", family, artifacts, interface=row["interface"],
                         cost=_cost(row["input_shapes"]), program="forward", inputs=row["arguments"],
                         outputs=row["outputs"], comparison="exact" if family == "op" else "float_policy")
        labels = _conv_labels(row, tiles[row["mapping"]]) if family == "op" else _attention_labels(row)
        for label in labels:
            _obligation(required, family, label, case)


def _quantization(cases, required, excluded, path):
    report = _read(path)
    mappings = dict(report["mappings"])
    for mapping, row in report["mappings"].items():
        if "torchao" in row:
            mappings[f"{mapping}-torchao"] = row["torchao"] | {"status": "cpu_iface_checked"}
    if "torchao" in report:
        mappings["torchao-logical"] = report["torchao"] | {"status": "cpu_iface_checked"}
    for mapping, row in mappings.items():
        probes = row.get("arms") or [row]
        for arm in probes:
            if arm["status"] != "cpu_iface_checked" or not arm.get("programs"):
                detail = {"mapping": mapping, "parameters": arm.get("parameters", {})}
                if "recipe_sha256" in arm:
                    detail["recipe_sha256"] = arm["recipe_sha256"]
                _obligation(required, "quantization", detail)
                excluded.append({"family": "quantization", **detail, "status": arm["status"]})
                continue
            base = path.parent / row["path"] if "arms" in row else path.parent
            bundle = base / arm["bundle"]
            for result in arm["programs"]:
                program = result["name"]
                detail = {"mapping": mapping, "program": program, "parameters": arm.get("parameters", {})}
                if not result["final_check"]:
                    _obligation(required, "quantization", detail)
                    continue
                interface = bundle.parent / "lowered" / program / "interface.mlir"
                record, artifacts = _bundle_files(bundle, program, interface, result["interface"]["sha256"])
                if (recipe := bundle / "recipe.json").is_file():
                    artifacts["recipe"] = _artifact(recipe)
                if (reference := bundle / "pytorch-reference.json").is_file():
                    artifacts["tile_reference"] = _artifact(reference)
                    artifacts["tile_reference_source"] = _artifact(bundle / "pytorch_tile_reference.py")
                if "arms" in row and (source := base / "model.py").is_file():
                    artifacts["workload_source"] = _artifact(source)
                    artifacts["workload_config"] = _artifact(base / "workload.toml")
                if record.get("quantization", {}).get("int8_conversions"):
                    reference = record["files"].get("reference_fp32.npz")
                    if reference is not None:
                        artifacts["fp32_reference"] = _artifact(bundle / record["dir"] / "reference_fp32.npz",
                                                               reference["sha256"])
                identity = arm.get("recipe_sha256", mapping)
                case = _register(cases, f"quantization/{identity}/{program}", "quantization", artifacts,
                                 interface=result["interface"], cost=_cost(v["shape"] for v in record["arguments"]),
                                 program=program, comparison="capture_policy", elements=arm.get("elements", []))
                _obligation(required, "quantization", detail, case)


def require_complete(record):
    """Reconcile each selected witness with its obligations and actual replay."""
    if (record.get("schema") != "merlin.functional_gate.v1" or record.get("uncovered") != []
            or record.get("replay", {}).get("ok") is not True):
        raise ValueError("expected a passing functional gate with complete modeled coverage")
    if any(row.get("family") == "quantization" for row in record.get("excluded_evidence", ())):
        raise ValueError("functional gate omits requested quantization evidence. Regenerate the numerical probes.")
    selected = record.get("selected")
    cases = record.get("full_cases")
    if (not isinstance(selected, list) or not selected or not isinstance(cases, dict)
            or any(not isinstance(name, str) or name not in cases for name in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("invalid functional gate selection")
    if "obligations" in record:
        covered = {key for name in selected for key in cases[name]["covers"]}
        if not covered or covered != set(record["obligations"]):
            raise ValueError("functional gate selection disagrees with declared obligations")
    replay = record["replay"]
    if "cases" in replay or "obligations" in record:
        rows = replay.get("cases", [])
        if (len(rows) != len(selected) or {row.get("case") for row in rows} != set(selected)
                or any(row.get("ok") is not True for row in rows)):
            raise ValueError("functional gate replay does not confirm every selected case")


def plan(design, *, panels, aten_index=None, aten_support=None, operators=None, attention=None, quantization=None):
    """Select CPU/interface witnesses while preserving the full supplied evidence inventory."""
    from merlin.testgen.workload.study_panel import _cover

    if (aten_index is None) != (aten_support is None):
        raise ValueError("--aten-index and --aten-support must be provided together")
    if not any((aten_index, operators, attention, quantization)):
        raise ValueError("provide at least one functional evidence report")
    panels = tuple(panels)
    records = [_read(path) for path in panels]
    if not records or any(row["design_sha256"] != design.sha256 or row["target"] != design.name for row in records):
        raise ValueError("study panels must identify the selected design")
    if len({(row["machine_sha256"], row["facts_sha256"]) for row in records}) != 1:
        raise ValueError("study panels describe different hardware or RTL facts")
    by_digest = {canonical_sha256(row): row for row in records}

    def parent(path):
        digest = _read(path)["study_panel_sha256"]
        if digest not in by_digest:
            raise ValueError(f"{path}: study panel {digest} was not supplied")
        return by_digest[digest]

    cases, required, excluded = {}, {}, []
    if aten_index is not None:
        if _read(aten_index)["target"] != design.name or _read(aten_support)["design_sha256"] != design.sha256:
            raise ValueError("ATen evidence must identify the selected design")
        _aten(cases, required, excluded, aten_index, aten_support)
    if operators is not None:
        _operators(cases, required, excluded, operators, parent(operators), "op")
    if attention is not None:
        _operators(cases, required, excluded, attention, parent(attention), "attention")
    if quantization is not None:
        parent(quantization)
        _quantization(cases, required, excluded, quantization)
    selected = _cover(cases, required)
    return {"schema": "merlin.functional_gate.v1", "target": design.name, "design_sha256": design.sha256,
            "machine_sha256": records[0]["machine_sha256"], "facts_sha256": records[0]["facts_sha256"],
            "sources": [_artifact(path) for path in (*panels, aten_index, aten_support, operators, attention, quantization)
                        if path is not None],
            "selected": selected["selected"], "uncovered": selected["uncovered"], "obligations": required,
            "full_cases": {name: case | {"covers": sorted(case["covers"])}
                           for name, case in cases.items()},
            "excluded_evidence": excluded}


def _relative(value, directory):
    if isinstance(value, Path):
        return relpath(value, directory)
    if isinstance(value, list):
        return [_relative(item, directory) for item in value]
    if isinstance(value, dict):
        return {key: _relative(item, directory) for key, item in value.items()}
    return value


def _freeze_bundle(design, case, artifacts, scratch):
    from m2m.api import convert
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census
    from merlin.api import load_bundle
    from merlin.verification.numerical import read_npz

    import torch

    arrays = read_npz(artifacts["tensors"])
    inputs = [arrays[f"arg{i}"] for i in range(case["inputs"])]
    goldens = [arrays[f"out{i}"] for i in range(case["outputs"])]
    arguments = tuple(torch.from_numpy(array.copy()) for array in inputs)
    export = torch.export.load(artifacts["export"])
    model = convert(export, arguments)
    model.module.verify()
    if model.opaque_calls:
        raise ValueError(f"fresh import has opaque calls {model.opaque_calls}")
    program = case["program"]
    arguments = model.arguments
    entry = write_program(scratch / program, mlir_text=model.mlir_text, arguments=arguments, outputs=goldens)
    write_manifest(scratch, {
        "format": "as_authored", "workload": {"name": f"{design.name}_functional_gate"},
        "programs": [{"name": program, "dir": program, "census": census(model.module), **entry}],
    })
    return load_bundle(scratch)


def _recapture_quantized(case, artifacts, scratch, original):
    from merlin.api import load_bundle
    from merlin.verification.numerical import FloatPolicy, compare, load_program
    from merlin.verification.tile import exact_words

    source = artifacts["workload_source"]
    config = artifacts["workload_config"]
    if source.parent != config.parent:
        raise ValueError("authored quantization workload and configuration must share a directory")
    from merlin.testgen.workload.study_quantization import capture_chain

    captured = capture_chain(source.parent, artifacts["recipe"], scratch / "recapture")
    fresh = load_bundle(captured)
    program = case["program"]
    actual = load_program(fresh.path, program)
    expected = load_program(original.path, program)
    if not all(exact_words(a, e) for a, e in zip(actual.arguments, expected.arguments, strict=True)):
        raise ValueError("fresh TorchAO capture changed saved weights, scales, or inputs")
    if not all(exact_words(a, e) for a, e in zip(actual.int8_conversions, expected.int8_conversions, strict=True)):
        raise ValueError("fresh TorchAO capture changed recorded INT8 conversions")
    for values, reference in ((actual.goldens, expected.goldens), (actual.reference_fp32, expected.reference_fp32)):
        if not all(compare(a, e, FloatPolicy())["ok"] for a, e in zip(values, reference, strict=True)):
            raise ValueError("fresh capture changed the saved CPU golden")
    export = fresh.program(program).directory / "source.pt2"
    return fresh, artifacts | {"export": export}, {
        "recipe_sha256": fresh.manifest["quantization"]["recipe"]["sha256"],
        "input_and_weight_bits_match": True, "conversion_bits_match": True, "output_matches": True,
    }


def _check_pytorch(bundle, case, artifacts):
    import numpy as np
    import torch
    from m2m.bundle import portable_tensor
    from safetensors.torch import load_file
    from merlin.testgen.workload.aten_source import load_declaration
    from merlin.verification.numerical import FloatPolicy, compare, load_program
    from merlin.verification.tile import exact_words

    program = bundle.program(case["program"])
    data = load_program(bundle.path, program.name)
    arguments = []
    descriptors = zip(program.arguments, data.arguments, strict=True)
    for arg, value in descriptors:
        if arg.kind != "input":
            continue
        if arg.tensor.dtype in {"bf16", "f8E4M3FN", "f8E5M2"}:
            tensor = load_file(program.directory / arg.tensor.file)[arg.tensor.key]
        else:
            tensor = torch.from_numpy(np.array(value, copy=True))
        arguments.append(tensor)
    if data.int8_conversions is not None:
        from torch.ao.quantization.fx import _decomposed  # noqa: F401
    if any(op.startswith("m2m_float.") for op in program.record.get("aten_ops", ())):
        from m2m.ir import float_storage  # noqa: F401

    policy = FloatPolicy()
    tolerance = case["comparison"] != "exact"
    if "tile_reference" in artifacts:
        # The saved workload validates the independent reference and any pinned
        # upstream numerical implementation before registering the PyTorch tile.
        from merlin.testgen.workload.saved_pytorch_workload import load_programs

        selected, = load_programs(bundle.path, program=program.name)
        models = {"export": selected.module.module()}
    else:
        models = {"export": torch.export.load(artifacts["export"]).module()}
    if "declaration" in artifacts:
        models["declaration"] = load_declaration(artifacts["declaration"])
    checks = {}
    for label, model in models.items():
        with torch.no_grad():
            result = torch.utils._pytree.tree_leaves(model(*arguments))
        scores = []
        for actual, expected in zip(result, data.goldens, strict=True):
            value = portable_tensor(actual)
            if isinstance(value, torch.Tensor):
                dtype = torch.uint16 if value.dtype == torch.bfloat16 else torch.uint8
                observed = value.view(dtype).numpy()
                exact = exact_words(observed, np.asarray(expected).view(observed.dtype))
                score = {"ok": exact, "exact": exact}
            else:
                observed = value
                exact = exact_words(observed, expected)
                score = compare(observed, expected, policy) if tolerance else {"ok": exact, "exact": exact}
            scores.append(score)
        checks[label] = scores
    if not all(score["ok"] for scores in checks.values() for score in scores):
        raise ValueError(f"PyTorch replay differs from the CPU golden: {checks}")
    return checks, data.goldens


def _check_discovery(design, case, model):
    from merlin.compiler.discovery.space import analyze_dispatch
    from merlin.testgen.support.generate import satisfies

    requirements = case.get("discovery_requirements", ())
    if not requirements:
        return []
    pins = case["discovery"]
    result = analyze_dispatch(design, model.mlir_path.read_text(), pins["sites"])["candidates"]
    report = {"status": "checked", "overload": pins["overload"], "sites": pins["sites"]}
    for source, dest in (("regions", "regions"), ("grouped_products", "groups")):
        report[dest] = [{"exit": row["exit"], "parameters": row["parameters"], "sites": row["original_sites"]}
                        for row in result.get(source, ()) if row["mapping"] == pins["mapping"]]
    outcomes = [{"form": req["form"], "expect_match": req["expect_match"], "ok": satisfies(report, req)}
                for req in requirements]
    if not all(outcome["ok"] for outcome in outcomes):
        raise ValueError(f"declared discovery/admission changed: {outcomes}")
    return outcomes


def _check_interface(design, bundle, case, goldens):
    from merlin.compiler.frontend import prepare
    from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
    from merlin.compiler.pipeline import lower
    from merlin.verification import reference
    from merlin.verification.numerical import FloatPolicy, compare, load_program, verify_program
    from merlin.verification.tile import exact_words

    model = bundle.program(case["program"])
    # Use only this witness from a packaged multi-program corpus.
    if bundle.bindings:
        raise ValueError("a bound application session needs a layer/model gate")
    bundle = replace(bundle, programs=(model,))
    plan = {"schema": "merlin.plan", "placement": {"units": [design.name]}}
    elements = frozenset(case.get("elements", ()))
    result, = lower(bundle, [design], plan, check_level="final", elements=elements, outlined=True)
    placement = _placement(result.record["interface"])
    if placement != case["placement"]:
        raise ValueError(f"expected {case['placement']} placement; obtained {placement}")
    policy = FloatPolicy()
    if case["comparison"] == "capture_policy":
        bound = result.record["check"]["final"].get("cpu_golden_bit_exact")
        if bound is not None:
            outputs = [{"ok": exact, "exact": exact} for exact in bound]
        else:
            # For PT2E, the pipeline checks the prepared and lowered conversions bit-for-bit.
            # The prepared program is independently checked against the captured
            # PyTorch output using the bundle's existing numerical verification.
            prepared, = prepare(bundle, elements=elements)
            receipt = verify_program(bundle.path, model.name, prepared.received_text, prepared.prepared_text,
                                     policy=policy)
            outputs = receipt.get("anchored", {}).get("outputs", receipt["capture"])
            if not receipt["ok"]:
                raise ValueError(f"prepared program differs from the capture: {receipt}")
    else:
        layouts = [WeightLayout(**{**row, "stored_shape": tuple(row["stored_shape"])})
                   for row in result.record["normalized"]["weight_layouts"]]
        data = load_program(bundle.path, model.name, io_only=True)
        values = reference.evaluate(reference.parse(result.text), bind_layouts(layouts, data.arguments))
        outputs = []
        for value, golden in zip(values, goldens, strict=True):
            if case["comparison"] == "float_policy":
                outputs.append(compare(value, golden, policy))
            else:
                exact = exact_words(value, golden)
                outputs.append({"ok": exact, "exact": exact})
    if not all(row["ok"] for row in outputs):
        raise ValueError(f"Merlin interface differs from the CPU golden: {outputs}")
    return result.record["interface"] | {"placement": placement, "outputs": outputs,
                                         "rewrite": result.record["check"]["final"]}, result.text


def replay(design, gate, destination):
    """Rerun selected shape witnesses through PyTorch and a fresh Merlin lowering."""
    from merlin.api import load_bundle

    import torch

    torch.set_num_threads(1)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in gate["selected"]:
        case = gate["full_cases"][name]
        artifacts = {key: record["path"] for key, record in case["artifacts"].items()}
        row = {"case": name}
        try:
            for record in case["artifacts"].values():
                _artifact(record["path"], record["sha256"])
            with TemporaryDirectory(prefix="functional-gate-", dir=destination) as scratch:
                bundle = (load_bundle(artifacts["bundle"].parent) if "bundle" in artifacts
                          else _freeze_bundle(design, case, artifacts, Path(scratch)))
                if "workload_source" in artifacts:
                    bundle, artifacts, row["torchao_recapture"] = _recapture_quantized(case, artifacts, Path(scratch),
                                                                                     bundle)
                row["pytorch"], goldens = _check_pytorch(bundle, case, artifacts)
                discovery = _check_discovery(design, case, bundle.program(case["program"]))
                if discovery:
                    row["discovery"] = discovery
                row["interface"], text = _check_interface(design, bundle, case, goldens)
                path = destination / "interfaces" / name / "interface.mlir"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                row["interface"]["artifact"] = _artifact(path, row["interface"]["sha256"])
            row["ok"] = True
        except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError) as error:
            row.update(ok=False, failure=str(error))
        rows.append(row)
    return {"ok": all(row["ok"] for row in rows), "cases": rows}


def configure(parser):
    parser.add_argument("spec", type=Path)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    for name in ("aten-index", "aten-support", "operators", "attention", "quantization"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="JSON gate manifest")
    parser.add_argument("--run", action="store_true", help="rerun selected PyTorch and Merlin interface checks on CPU")


def run(args):
    from merlin.contracts import load_design

    design = load_design(args.spec)
    gate = plan(design, panels=args.panel, aten_index=args.aten_index, aten_support=args.aten_support,
                operators=args.operators, attention=args.attention, quantization=args.quantization)
    if args.run:
        gate["replay"] = replay(design, gate, args.out.parent)
    write_pretty_json(args.out, _relative(gate, args.out.parent), mkdir=True)
    counts = Counter(gate["full_cases"][name]["family"] for name in gate["selected"])
    print(f"{len(gate['selected'])} of {len(gate['full_cases'])} cases selected ({dict(sorted(counts.items()))}); "
          f"{len(gate['uncovered'])} uncovered obligations")
    if gate["uncovered"] or (args.run and not gate["replay"]["ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    run(parser.parse_args())
