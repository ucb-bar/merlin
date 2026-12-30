"""Build bounded ATen probes from mathematical operations and logical tile sizes."""

from math import prod
from pathlib import Path

from merlin.common.digest import canonical_sha256, write_pretty_json
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.arithmetic import bounded_signed_dot, floating
from merlin.contracts.numerics.elementwise import BINARY, PREDICATES
from merlin.testgen.qualification.operations import catalog, operations
from merlin.testgen.workload.study_geometry import MAX_PROBE_MACS


def model_shapes(bundle):
    """Return contraction geometries only. The generated dot is not a replay of model arithmetic."""
    from merlin.compiler.frontend import open_bundle
    from merlin.testgen.workload.study_geometry import logical_products

    capture = open_bundle(bundle)
    shapes = {}
    for program in capture.programs:
        for signature in program.record.get("original_aten_sites", ()):
            for product in logical_products(signature):
                key = tuple(product["mkn"])
                shapes.setdefault(key, []).append([program.name, signature["site"], product["kind"]])
    return shapes


def _window(channels, filters):
    """Small strided, padded convolution with a reduction crossing one tile."""
    from merlin.testgen.support.windows import WindowProduct

    return WindowProduct((1, channels, 9, 9), (filters, channels, 3, 3), (2, 2), (1, 1), (1, 1))


def plan(design, *, connected=False, shapes_from=None, max_macs=MAX_PROBE_MACS):
    """Nominate source programs. Placement checks rounding, geometry and instructions."""
    probes, missing, skipped = {}, {}, {}
    signatures = virtual_tile_signatures(design)
    shapes = model_shapes(shapes_from) if shapes_from else {}
    for name, operation in operations(design):
        if operation.family == "product":
            signature = signatures.get(name)
            if signature is None:
                missing[name] = "no virtual tile signature"
                continue
            m, k, n = operation.geometry
            if (signature.element, signature.result) != ("i8", "i32") or not bounded_signed_dot(design, name, k):
                missing[name] = "requires a separate numerical recipe"
                continue
            for depth in sorted({1 << i for i in range(k.bit_length() + 1)} | {k, k + 1}):
                if bounded_signed_dot(design, name, depth):
                    probes.setdefault(("dot", m, depth, n), []).append(name)
            probes.setdefault(("dot", 2 * m + 1, k, 2 * n + 2), []).append(name)
            for (rows, depth, columns), sources in shapes.items():
                if (min(rows, depth, columns) <= 0 or rows * depth * columns > max_macs
                        or not bounded_signed_dot(design, name, depth)):
                    skipped[f"{name}_{rows}_{depth}_{columns}"] = sources
                else:
                    probes.setdefault(("dot", rows, depth, columns), []).append(name)
            if connected:
                window = _window(k // 9 + 1, n + 1)
                if prod(window.mkn) <= max_macs and bounded_signed_dot(design, name, window.mkn[1]):
                    probes.setdefault(("window", window.image[1], window.weights[0]), []).append(name)
                probes.setdefault(("chain", m, k, k), []).append(name)
                probes.setdefault(("boundary", m, k, n), []).append(name)
                probes.setdefault(("bias", m, k, n), []).append(name)
            continue
        if (not operation.geometry or operation.formats.get("lane") != floating("bf16.raw", 16)
                or not BINARY.intersection(operation.operations)):
            missing[name] = "no matching binary tensor probe"
            continue
        limit, columns = operation.geometry
        for op in sorted(BINARY.intersection(operation.operations)):
            for rows in (limit, limit + 1):
                probes.setdefault((op, rows, columns), []).append(name)
                if op in PREDICATES:
                    for kind in ("small", "large"):
                        probes.setdefault((op + "_" + kind, rows, columns), []).append(name)
            if connected and op in PREDICATES:
                probes.setdefault((op + "_chain", limit, columns), []).append(name)
    cases = {}
    for (op, *dims), names in sorted(probes.items()):
        key = "_".join(map(str, (op, *dims)))
        calls = 2 if op == "chain" or op.endswith("_chain") else 1
        cases[key] = {"op": op, "shape": dims, "requested": sorted(names), "calls": calls}
        if op == "window":
            from merlin.oot.repository.forms import DIRECT_CONVOLUTION

            cases[key]["required_schedule"] = DIRECT_CONVOLUTION
            cases[key]["derivations"] = {name: _window(*dims).derive(design, name) for name in names}
        if op == "bias":
            cases[key]["required_form"] = "dispatch_bias"
        if op == "dot" and tuple(dims) in shapes:
            cases[key]["model_sites"] = shapes[tuple(dims)]
    return {"cases": cases, "missing": missing, "skipped_model_shapes": skipped}


def masked_steps(module, inputs):
    """Zero each FX computation in isolation. A silent fault makes a poor connected probe."""
    import torch

    graph = torch.fx.symbolic_trace(module)
    expected = module(*inputs)

    class Fault(torch.fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            return torch.zeros_like(result) if node is self.site else result

    fault = Fault(graph)
    for site in graph.graph.nodes:
        if site.op in {"call_function", "call_method", "call_module"}:
            fault.site = site
            if torch.equal(fault.run(*inputs), expected):
                yield site.name


def build(params, *, seed):
    """model2MLIR workload entry. Removing an unrelated case leaves every input unchanged."""
    import torch
    from m2m.workload import Program

    operations = {"dot": torch.ops.aten._int_mm.default, "maximum": torch.maximum, "minimum": torch.minimum,
                  "subtract": torch.sub, "add": torch.add, "multiply": torch.mul}

    class Binary(torch.nn.Module):
        def __init__(self, op):
            super().__init__()
            operation, _, form = op.partition("_")
            self.op = operations[operation]
            self.literal = 1.5 if form == "large" else 0.5

        def forward(self, x, y=None):
            return self.op(x, self.literal if y is None else y)

    class ProductChain(torch.nn.Module):
        def forward(self, x, weight):
            first = torch.ops.aten._int_mm.default(x, weight)
            return torch.ops.aten._int_mm.default(first.to(torch.int8), weight)

    class Boundary(torch.nn.Module):
        def forward(self, x, weight):
            return torch.ops.aten._int_mm.default(x + 1, weight) + 2

    class Bias(torch.nn.Module):
        def forward(self, x, weight, bias):
            return torch.ops.aten._int_mm.default(x, weight) + bias

    class VectorChain(Binary):
        def forward(self, x):
            return self.op(-self.op(x, 1.5), 1.5)

    def program(name, row):
        rng = torch.Generator().manual_seed(int(canonical_sha256([seed, name])[:16], 16))
        op = row["op"]
        if op == "window":
            from merlin.testgen.support.registry import WindowCall

            window = _window(*row["shape"])
            model = WindowCall(torch.ops.aten.convolution.default, window, same=False, generic=True)

            def draw():
                return tuple(torch.randint(-8, 8, shape, generator=rng, dtype=torch.int8)
                             for shape in (window.image, window.weights))
        elif op in ("dot", "chain", "boundary", "bias"):
            model = {"dot": lambda: Binary("dot"), "chain": ProductChain, "boundary": Boundary, "bias": Bias}[op]()
            m, k, n = row["shape"]
            def draw():
                pair = tuple(torch.randint(-8, 8, shape, generator=rng, dtype=torch.int8)
                             for shape in ((m, k), (k, n)))
                if op == "bias":
                    return (*pair, torch.randint(-32, 32, (n,), generator=rng, dtype=torch.int32))
                return pair
        else:
            model = VectorChain(op) if op.endswith("_chain") else Binary(op)
            count = 1 if "_" in op else 2

            def draw():
                return tuple(torch.randn(row["shape"], generator=rng).bfloat16() for _ in range(count))

        # The sensitivity check of ucb-bar/merlin commit c632b58923, using the exact ATen probe oracle.
        connected = op in {"chain", "bias", "boundary"} or op.endswith("_chain")
        for _ in range(16):
            args = draw()
            if not connected or not (hidden := list(masked_steps(model, args))):
                break
        else:
            raise ValueError(f"{name}: zeroing {hidden} did not change the output after 16 draws")
        return Program(name, model.eval(), args)

    return [program(name, row) for name, row in params["cases"].items()]


def generate(design, out, *, seed, repository=None, **options):
    """Save the executable PyTorch workload, then measure actual placement for each request."""
    from m2m.capture import capture

    from merlin.testgen.qualification.panel import qualify

    out = Path(out)
    out.mkdir(parents=True)
    write_pretty_json(out / "operations.json", catalog(design))
    selection = plan(design, **options)
    write_pretty_json(out / "selection.json", selection)
    if not selection["cases"]:
        raise ValueError("no plain ATen probes, see selection.json for numerical recipe requirements")
    workload = out / "workload"
    workload.mkdir()
    (workload / "model.py").write_text("from merlin.testgen.qualification.probes import build\n")
    (workload / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "operator_probes"\nentry = "model:build"\n'
        f"seed = {seed}\n" + "".join(
            f'\n[params.cases.{name}]\nop = "{row["op"]}"\nshape = {row["shape"]}\n'
            for name, row in selection["cases"].items()))
    bundle = capture(workload, format="as_authored", out=out / "bundle", keep_exports=True, emit_fx=True)
    requests = {name: row["requested"] * row["calls"] for name, row in selection["cases"].items()}
    forms = {name: row["required_form"] for name, row in selection["cases"].items() if "required_form" in row}
    schedules = {name: row["required_schedule"] for name, row in selection["cases"].items() if "required_schedule" in row}
    return qualify(design, bundle, out / "qualification", elements={"bf16"}, required_forms=forms,
                   required_schedules=schedules,
                   requests=requests, repository=repository)


def packing_cases(design, out, *, seed):
    """Pair a declared BF16 to E4M3 interface with an independent unit-scale TorchAO capture."""
    import torch

    from merlin.compiler.frontend import ir
    from merlin.compiler.interface.elementwise import witness
    from merlin.compiler.quantization.anchored import _encode
    from merlin.contracts.isa.policy import forbidden
    from merlin.testgen.workload.pytorch_corpus import capture_cases
    from merlin.verification import reference

    class Pack(torch.nn.Module):
        def forward(self, x):
            return _encode(x, 0, 0)

    rng = torch.Generator().manual_seed(seed)
    # Include halfway cases, excursions past saturation and both sides of the normal boundary.
    edges = torch.tensor([0., -0., 1.0625, -1.1875, 448., -512., 2**-7, 2**-6], dtype=torch.bfloat16)
    exports, interfaces = [], {}
    banned = forbidden(design)
    for name, op in operations(design):
        if (op.family != "elementwise" or not op.geometry or not op.instructions
                or banned.keys() & set(op.instructions) or op.formats["lane"] != floating("bf16.raw", 16)):
            continue
        rule = design.numerics["elementwise"][op.semantics]
        if (rule["rounding"] != "function"
                or design.numerics["formats"][rule["output"]] != floating("fp8.e4m3.raw", 8)):
            continue
        args = design.numerics["functions"][rule["function"]]["arguments"]
        if [list(arg[1:]) for arg in args] != [[16, False], [8, False]]:
            continue
        operation, = op.operations
        text = witness(design, name, operation, op.geometry[0])
        x = torch.randn(op.geometry, generator=rng).bfloat16()
        count = min(len(edges), x.numel() // 2)
        x.flatten()[:count] = edges[:count]
        words = x.view(torch.uint16).numpy().view(reference.storage_dtype("bf16"))
        expected, = reference.evaluate(ir.parse(text), [words])
        key = f"unit_scale_{name}"
        folder = out / key
        folder.mkdir(parents=True)
        torch.export.save(torch.export.export(Pack(), (x,)), folder / "program.pt2")
        interfaces[key] = folder / "interface.mlir"
        interfaces[key].write_text(text)
        exports.append((key, folder, (x,), [expected.view("u1")]))
    if not exports:
        raise ValueError("no admitted BF16 to E4M3 packing lane with a byte scale")
    bundle = capture_cases(out, exports)
    return [(name, interface, bundle, name) for name, interface in interfaces.items()]


def main():
    import argparse

    from merlin.contracts import load_design
    from merlin.testgen.workload.study_quantization import emit_quantization

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, help="draw plain ATen examples")
    source.add_argument("--codes", action="store_true", help="check raw element and scale words against --reference")
    source.add_argument("--bound", action="store_true", help="use the existing numerical recipe suite and its fixed inputs")
    parser.add_argument("--reference", type=Path, help="pinned block quantization reference source for --bound")
    parser.add_argument("--oot", type=Path, help="OOT numerical contract for --bound")
    parser.add_argument("--compiler", type=Path, help="check declared OOT admission before crediting placement")
    parser.add_argument("--packing", action="store_true", help="pin unit-scale TorchAO pack checks for image grading")
    parser.add_argument("--connected", action="store_true", help="include producer-consumer and boundary programs")
    parser.add_argument("--shapes-from", type=Path, help="draw additional dot geometries from a captured model")
    parser.add_argument("--max-macs", type=int, default=MAX_PROBE_MACS, help="per model-derived dot budget")
    parser.add_argument("--require-mapping", action="store_true", help="fail if any requested placement is missing")
    args = parser.parse_args()
    design = load_design(args.spec)
    if args.packing:
        from merlin.oot.grading import image_panel
        from merlin.testgen.qualification.device import pinned_runner

        if any((args.bound, args.codes, args.compiler, args.oot, args.reference, args.connected,
                args.shapes_from, args.require_mapping)):
            parser.error("--packing takes a seed and no placement or recipe options")
        runner = pinned_runner()
        cases = packing_cases(design, args.out, seed=args.seed or 0)
        image_panel.create_panel(args.spec, runner, cases, args.out / "image-panel.json")
        print(f"{len(cases)} checked unit-scale packing interfaces")
        return 0
    if args.codes:
        from merlin.testgen.qualification.quantization import check_codes

        if not args.reference or args.compiler or args.oot or args.connected or args.shapes_from or args.require_mapping:
            parser.error("--codes needs --reference and runs without placement options")
        report = check_codes(design, args.reference, args.out)
        print(report["eager"])
        return 0
    if args.bound:
        if args.connected or args.shapes_from:
            parser.error("connected and model probes require plain ATen inputs")
        rows = [{"mapping": name, "logical_tile_mkn": list(op.geometry)}
                for name, op in operations(design) if op.family == "product" and op.geometry]
        panel = {"design_sha256": design.sha256, "functional_mapping_contracts": rows}
        report = emit_quantization(design, panel, args.out, calibration_count=4,
                                   repository=args.oot, mxq=args.reference)
        from merlin.testgen.qualification.panel import qualify

        write_pretty_json(args.out / "operations.json", catalog(design))
        failed = False
        for name, row in report["mappings"].items():
            print(name, row["status"])
            if "bundle" in row:
                result = qualify(design, args.out / row["bundle"], args.out / name / "qualification",
                                 repository=args.compiler)
                failed |= result["checked"] != result["programs"] or bool(result.get("unplaced_requests"))
            elif args.compiler or args.require_mapping:
                failed = True
        return int(failed or not rows or any(row["status"] not in {"cpu_iface_checked", "probed"}
                                   or any(arm["status"] != "cpu_iface_checked" for arm in row.get("arms", ()))
                                   for row in report["mappings"].values()))
    if args.reference or args.oot:
        parser.error("--reference and --oot are only used with --bound")
    report = generate(design, args.out, seed=args.seed or 0, repository=args.compiler,
                      connected=args.connected, shapes_from=args.shapes_from, max_macs=args.max_macs)
    print(f"{report['checked']}/{report['programs']} checked, {report['checked_with_dispatch']} with dispatch, "
          f"{len(report['unplaced_requests'])} unplaced requests")
    return int(report["checked"] != report["programs"] or bool(args.require_mapping and report["unplaced_requests"]))


if __name__ == "__main__":
    raise SystemExit(main())
