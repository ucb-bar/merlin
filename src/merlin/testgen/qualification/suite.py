"""Enumerate spec obligations before filtering by compiler support. No evaluator plug-in is required."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from merlin.common.digest import (
    canonical_sha256,
    sha256_file,
    sha256_text,
    write_pretty_json,
)
from merlin.compiler.frontend import ir
from merlin.compiler.interface import elementwise
from merlin.compiler.interface.tiles import tile_program
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import sample_virtual_tile
from merlin.contracts.isa.encoding import decode, decode_payload, encode, encode_payload
from merlin.contracts.numerics.elementwise import MAX_POOL, SUM
from merlin.oot.repository.forms import forms_of
from merlin.testgen.qualification import (
    application,
    guards,
    obligations,
    protocols,
    resources,
    state,
)
from merlin.testgen.qualification.admission import Admission
from merlin.testgen.qualification.operations import catalog
from merlin.testgen.qualification.windows import connect
from merlin.verification import reference


def _limits(fields, selector=None):
    low, high = {}, {}
    for field in fields:
        name, step = field["name"], field.get("step", 1)
        first = field.get("minimum", 0)
        last = field.get("maximum", (1 << field["width"]) - 1)
        low[name], high[name] = -(-first // step) * step, last // step * step
        if selector and selector["field"] == name:
            low[name] = high[name] = selector["value"]
    return low, high


def _boundaries(groups):
    """Vary one field at a time. Include values outside its domain and misaligned values."""
    low = {k: v[0] for k, v in groups.items()}
    yield "first", low, True
    yield "last", {k: v[1] for k, v in groups.items()}, True
    for key, (first, last) in groups.items():
        for field, hi in last.items():
            lo = first[field]
            for value in dict.fromkeys((hi, lo - 1, hi + 1)):
                if value != lo:
                    yield f"{key}.{field}={value}", {**low, key: {**first, field: value}}, value == hi


def _wire(modes, mode, form, args):
    fields = args["word"]
    word = encode(modes, mode["id"], fields)
    if decode(modes, word) != (mode["id"], fields):
        raise ValueError("word changes instruction or operands")
    sample = {"word": word}
    if form:
        registers = {k: v for k, v in args.items() if k != "word"}
        payload = encode_payload(mode, form["name"], registers)
        if decode_payload(mode, payload) != (form["name"], registers):
            raise ValueError("payload changes selector or operands")
        sample["registers"] = payload
    return sample


def encodings(isa):
    """Check word and register encodings only. Boundary bit patterns need not be legal commands."""
    modes = isa["instructions"]
    for mode in modes:
        for form in mode.get("payloads") or [None]:
            name = mode["id"] + ("." + form["name"] if form else "")
            row = {"samples": [], "rejected": [], "status": "checked"}
            groups = {"word": _limits(mode.get("operands", ()))}
            if form:
                selector = form.get("selector")
                for register in form["registers"]:
                    reg = register["register"]
                    fixed = selector if selector and selector["register"] == reg else None
                    groups[reg] = _limits(register["fields"], fixed)
            for label, args, valid in _boundaries(groups):
                try:
                    sample = _wire(modes, mode, form, args)
                except ValueError as error:
                    if valid:
                        row.update(status="blocked", reason=f"{label}: {error}")
                        break
                    row["rejected"].append(label)
                else:
                    if not valid:
                        row.update(status="blocked", reason=f"accepted invalid {label}")
                        break
                    row["samples"].append({"probe": label, **sample})
            yield name, row


def _move(design, name, shape, fmt):
    """Exercise one nonzero-offset copy for each permitted element type."""
    from xdsl.dialects import builtin, func, tensor
    from xdsl.ir import Block, Region

    from merlin.compiler.interface.moves import recognize
    from merlin.compiler.interface.tiles import _element
    from merlin.compiler.placement import outlined

    element = _element(fmt)
    target = builtin.TensorType(element, shape)
    source = builtin.TensorType(element, (shape[0] + 1, *shape[1:]))
    entry = func.FuncOp("forward", ([source], [target]))
    module = builtin.ModuleOp([entry], {outlined.UNITS: builtin.DictionaryAttr({
        design.name: builtin.StringAttr(design.sha256)})})
    body = Block(arg_types=[source])
    copy = tensor.ExtractSliceOp(body.args[0], [1] + [0] * (len(shape) - 1), shape, [1] * len(shape), target)
    body.add_ops((copy, func.ReturnOp(copy.result)))
    call = outlined.insert_boundary(module, list(entry.args), Region(body), design.name, name, "move",
                                    sha256=recognize(body).sha256)
    entry.body.block.add_ops((call, func.ReturnOp(*call.results)))
    outlined.verify(module, [design])
    return ir.print_generic(module)


def _program(design, name, entry, operation):
    if entry["family"] == "product":
        if not entry["geometry"]:
            raise ValueError("missing executable logical tile contract")
        return tile_program(design, name, outlined=True)
    if entry["family"] == "move":
        return _move(design, name, entry["geometry"], entry["formats"][operation])
    if operation == SUM:
        return elementwise.sum_witness(design, name, (3, 5), 1)
    if operation == MAX_POOL:
        window = Window2D((1, 5, 5, 4), (2, 2), (2, 2), (1, 1), (0, 0, 0, 0))
        return elementwise.pool_witness(design, name, window)
    if not entry["geometry"]:
        raise ValueError("missing lane geometry")
    return elementwise.witness(design, name, operation, entry["geometry"][0])


def _inputs(module, rng, operation):
    for arg in ir.entry_function(module).args:
        shape = arg.type.get_shape()
        element = str(arg.type.element_type)
        dtype = reference.storage_dtype(element)
        if element.startswith("i"):
            values = rng.integers(-4, 5, size=shape).astype(dtype)
            if operation == SUM:
                values.flat[:2] = [-128, 127]
            yield values
        else:
            values = rng.uniform(0.125, 1.5, size=shape)
            if operation not in ("log2", "sqrt", "rsqrt"):
                values.flat[1::2] *= -1
            yield values.astype(dtype)


def _exercise(design, name, entry, operation, folder, rng, backend, producer=None):
    if producer:
        text = connect(design, producer, name, entry["geometry"], entry["formats"][operation])
        if text is None:
            return None
    else:
        text = _program(design, name, entry, operation)
    forms = forms_of(text)
    if (len(forms) != (2 if producer else 1) or forms[-1].get("mapping") != name
            or any(form["unit"] != design.name for form in forms)):
        raise ValueError("generated interface lost its mapping or unit")
    module = ir.parse(text)
    args = sample_virtual_tile(design, name, rng) if entry["family"] == "product" else None
    args = list(_inputs(module, rng, operation)) if args is None else args
    outputs = reference.evaluate(module, args)
    if not outputs or not all(value.size for value in outputs):
        raise ValueError("no observable output")
    if entry["family"] == "move":
        expected = args[0][1:]
        if producer:
            rows, cols = entry["geometry"]
            codes, = reference.evaluate(ir.parse(producer), args)
            image = codes.reshape(cols // 4, 2, 2 * rows)
            expected = np.stack([image[:, :, 2*i:2*i+2].reshape(-1) for i in range(rows)])
        if not np.array_equal(expected, outputs[0]):
            raise ValueError("reference move disagrees with the requested elements")
    folder.mkdir()
    (folder / "interface.mlir").write_text(text)
    tensors = {f"{key}_{i}": value for key, values in (("arg", args), ("out", outputs))
               for i, value in enumerate(values)}
    # Store raw bytes. NumPy archive metadata loses nonstandard floating-point dtypes.
    np.savez(folder / "words.npz", **{k: np.frombuffer(v.tobytes(), np.uint8) for k, v in tensors.items()})
    evidence = {"status": "evaluated", "directory": folder.name, "interface_sha256": sha256_text(text),
                "words_sha256": sha256_file(folder / "words.npz"),
                "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
                "compiler_form": "unmeasured", "device_execution": "unmeasured"}
    if backend:
        try:
            backend.check(forms)
            evidence["compiler_form"] = "accepted"
        except ValueError as error:
            evidence.update(compiler_form="refused", refusal=str(error))
    return evidence


def generate(design, out, *, seed=0, compiler=None, command_programs=False, target=None, engine=None,
             check_omissions=False, sims=None):
    """Produce one executable interface per mathematical operation and expose every gap."""
    if check_omissions and not engine:
        raise ValueError("checking omissions requires a simulator")
    out = Path(out)
    out.mkdir(parents=True)
    table = catalog(design)
    table["parallelism"] = resources.describe(design)
    if target is not None:
        if not target.spec or target.spec["sha256"] != design.sha256:
            raise ValueError("storage binding does not match this spec")
        table["forms"] = {key: {**form, **target.spec["semantics"]["instructions"][key]}
                          for key, form in table["forms"].items()}
        table["facts_sha256"] = target.facts_sha256
    write_pretty_json(out / "operations.json", table)
    backend, refusal = None, None
    if compiler:
        try:
            backend = Admission.read(Path(compiler), design, None)
        except (ValueError, OSError) as error:
            refusal = str(error)
    words = dict(encodings(design.isa))
    if words.keys() != table["forms"].keys():
        raise ValueError("encoding census differs from the declared ISA forms")
    protocols.padding(design.isa, words)
    controllers = protocols.controllers(design.isa, words)
    padding = Counter()
    for entry in words.values():
        for counts in entry.get("padding", {}).values():
            padding.update(counts)
    rows = []

    def draw(name, entry, op, source=None):
        row = {"mapping": name, "operation": op, "semantics_sha256": entry["semantics_sha256"]}
        producer = None
        if source:
            row["producer"] = source["mapping"]
            row["producer_operation"] = source["operation"]
            producer = (out / source["directory"] / "interface.mlir").read_text()
        rng = np.random.default_rng(int(canonical_sha256([seed, row])[:16], 16))
        try:
            if entry["family"] == "indexed":
                from merlin.contracts.kernels import Kernel
                from merlin.testgen.qualification.indexed import exercise

                equation = Kernel.read(name, design.software["indexed"][name]).equation
                row.update(exercise(equation, out / f"case-{len(rows)}", rng))
                row["compiler_form"] = "unverified"
                rows.append(row)
                return
            evidence = _exercise(design, name, entry, op, out / f"case-{len(rows)}", rng, backend, producer)
            if evidence is None:
                return
            row.update(evidence)
            if refusal is not None:
                row.update(compiler_form="refused", refusal=refusal)
        except (ValueError, reference.ReferenceError, NotImplementedError) as error:
            row.update(status="blocked", reason=str(error))
        rows.append(row)

    for name, entry in table["mappings"].items():
        for op in entry["formats"] if entry["family"] == "move" else entry["operations"]:
            draw(name, entry, op)
    checked = {(r["mapping"], r["operation"]) for r in rows if r["status"] == "evaluated"}
    producers = [r for r in rows if r["status"] == "evaluated"
                 and table["mappings"][r["mapping"]]["family"] == "elementwise"]
    for name, entry in table["mappings"].items():
        if entry["family"] == "move":
            for fmt in entry["formats"]:
                if (name, fmt) not in checked:
                    continue
                for source in producers:
                    draw(name, entry, fmt, source)
    predicates = list(guards.generate(design.isa))
    programs = None
    if command_programs or engine:
        from merlin.testgen.qualification import streams

        programs = streams.generate(design, out / "commands", seed=seed, engine=engine, sims=sims,
                                    check_omissions=check_omissions)
    coverage = obligations.evaluate(design, table["forms"], words, controllers, predicates, target, programs)
    write_pretty_json(out / "obligations.json", coverage)
    missing = [key for key, row in coverage["forms"].items() if row["gaps"]]
    absent = sorted({fact for row in coverage["forms"].values() for fact in row.get("missing_storage_facts", ())})
    examples = application.generate(design, out)
    for row in rows:
        if row["status"] == "blocked" and table["mappings"][row["mapping"]]["family"] == "product":
            row["application_references"] = [e["directory"] for e in examples
                                             if e["case"]["mapping"] == row["mapping"] and e["status"] == "evaluated"]
    settings = state.generate(design, seed=seed)
    write_pretty_json(out / "settings.json", settings)
    unresolved = {key: view["unresolved"] for key, view in design.record().items()
                  if isinstance(view, dict) and view.get("unresolved")}
    result = {"schema": "merlin.spec_probes.v1", "seed": seed, "design_sha256": design.sha256,
              "compiler": backend.identity if backend else None, "compiler_refusal": refusal,
              "encodings": words, "guards": predicates, "padding": dict(padding), "controllers": controllers,
              "unresolved": unresolved, "missing_effects": missing,
              "missing_storage_facts": absent,
              "obligations": coverage["totals"], "obligations_sha256": sha256_file(out / "obligations.json"),
              "applications": dict(Counter(row["status"] for row in examples)),
              "applications_sha256": sha256_file(out / "applications.json"),
              "settings_sha256": sha256_file(out / "settings.json"),
              "cases": rows, "counts": dict(Counter(row["status"] for row in rows)),
              "scope": "encoding round trips, predicate replay and mathematical interface execution on the CPU"}
    if programs:
        result["commands"] = {"predictions": programs["predictions"], "execution": programs["execution"],
                              "sha256": sha256_file(out / "commands/streams.json")}
        if check_omissions:
            result["commands"]["omissions"] = programs["omissions"]
            result["commands"]["stride_updates"] = programs["stride_updates"]
    write_pretty_json(out / "suite.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--compiler")
    parser.add_argument("--facts", type=Path, help="bind storage and controller equations to a CIRCT facts directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--commands", action="store_true", help="also check output predictions for ISA case programs")
    parser.add_argument("--engine", help="run observable command programs on this simulator")
    parser.add_argument("--check-omissions", action="store_true", help="execute programs without each tested step")
    args = parser.parse_args()
    if args.check_omissions and not args.engine:
        parser.error("--check-omissions requires --engine")
    args.commands = args.commands or bool(args.engine)
    target = None
    if args.facts:
        from merlin.contracts.isa.command_binding import load_command_binding
        target = load_command_binding(Path(args.spec), args.facts)
    report = generate(load_design(args.spec), args.out, seed=args.seed, compiler=args.compiler,
                      command_programs=args.commands, target=target, engine=args.engine,
                      check_omissions=args.check_omissions, sims=Path(args.spec).parent / "sims")
    if args.commands:
        print(report["commands"]["predictions"], "ISA program predictions")
        if args.engine:
            print(report["commands"]["execution"], "simulator results")
        if args.check_omissions:
            print(report["commands"]["omissions"], "omission controls")
            print(report["commands"]["stride_updates"], "partial stride updates")
    print(report["counts"], report["obligations"])
    print(report["applications"], "application reference cases")
    print(dict(Counter(row["status"] for row in report["guards"])), "ISA predicates")
    if args.compiler:
        print(dict(Counter(row.get("compiler_form", "blocked") for row in report["cases"])), "compiler forms")
    print(report["padding"], "padding bits", {k: v["status"] for k, v in report["controllers"].items()}, "controllers")
    if report["missing_storage_facts"]:
        print("Missing storage facts", ", ".join(report["missing_storage_facts"]))
        print("Re-extract the selected hardware IR with this spec and check the register selectors.")
    print(sum(map(len, report["unresolved"].values())), "unresolved declarations")
    incomplete = args.commands and set(report["commands"]["predictions"]) != {"complete"}
    if args.check_omissions and (set(report["commands"]["omissions"]) != {"matched"}
                                 or set(report["commands"]["stride_updates"]) - {"matched"}):
        return 1
    if report["padding"].get("unclassified") or any(r["status"] != "checked" for r in report["controllers"].values()):
        return 1
    return int(incomplete or bool(report["applications"].get("blocked"))
               or not report["cases"] or not report["encodings"] or bool(report["missing_effects"] or report["unresolved"])
               or any(row["status"] != "matched" for row in report["guards"])
               or any(row["status"] != "evaluated" or row["compiler_form"] == "refused" for row in report["cases"])
               or any(row["status"] != "checked" for row in report["encodings"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
