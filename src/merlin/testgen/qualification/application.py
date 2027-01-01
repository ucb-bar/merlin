"""Exercise application reduction depths using the mapping's ordered numerical contract."""

import numpy as np

from merlin.common.digest import (
    canonical_sha256,
    sha256_bytes,
    sha256_file,
    write_pretty_json,
)
from merlin.contracts.dialects.virtual import (
    evaluate_virtual_tile,
    sample_virtual_tile,
    virtual_tile_signatures,
)
from merlin.contracts.numerics.continuation import Segment, order
from merlin.contracts.numerics.mx_block import mx_fp8_panels
from merlin.testgen.matmul.generate import generate_matmul
from merlin.testgen.qualification.repacking import isolate_updates, verify_updates
from merlin.testgen.support.mixed import add_returned


def _panels(design, case, sig, rng):
    m, n, k = sig.mnk
    if m > case["m"] or n > case["n"] or case["k"] % k or case["k"] * (m + n) > 1_000_000:
        raise ValueError("requires a full output tile with bounded whole reduction panels")
    for _ in range(case["k"] // k):
        if sig.seeded:
            # Raw finite E4M3 operands with mixed signs, in the mapping's physical orientation.
            if sig.element != "f8E4M3FN" or sig.result != "bf16":
                raise ValueError("no sampling policy for seeded format")
            def draw(shape):
                raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
                return ((raw & 128) | (32 + raw % 48)).tobytes()
            yield tuple(draw(shape) for shape in sig.shapes[:2])
        elif sig.lane_precision and not sig.packed_format:
            yield tuple(a.tobytes() for a in sample_virtual_tile(design, case["mapping"], rng))
        else:
            raise ValueError("missing inter-panel accumulator or layout contract")


def _execute(design, case, sig, folder):
    name = case["mapping"]
    mapping = design.software["mappings"][name]
    if design.application.get("acceptance", {}).get("kind") == "exact_integer":
        sample = generate_matmul(design, case["name"])
        (folder / "interface.mlir").write_text(sample["program"])
        reduction = design.numerics["reductions"][mapping["reduction"]]

        def storage(role):
            bits = design.numerics["formats"][reduction[role]]["bits"]
            return next(f"<i{size}" for size in (1, 2, 4, 8) if size * 8 >= bits)

        lhs, rhs = (np.asarray(sample["inputs"][key], dtype=storage("operand")) for key in ("lhs", "rhs"))
        result = np.asarray(sample["expected"], dtype=storage("result"))
        np.testing.assert_array_equal(lhs.astype("int64") @ rhs.astype("int64"), result)
        np.savez(folder / "words.npz", lhs=lhs, rhs=rhs, expected=result)
        return dict(scope="full_integer_case", independent="exact_product", output_shape=list(result.shape),
                    panel_depth=mapping["tile"][2], tail=case["k"] % mapping["tile"][2])
    if sig is None:
        raise ValueError("no executable tile")
    panels = list(_panels(design, case, sig, np.random.default_rng(case["seed"])))
    m, n, depth = sig.mnk

    fold = order(sig, design.reduction_policy(name), design.numerics.get("policy", {}))
    if fold is None:
        raise ValueError("no accumulator update contract")
    parts = [Segment(i, i + depth, "initial" if i == 0 else ("seed" if sig.seeded else "resident"))
             for i in range(0, case["k"], depth)]
    plan = fold.check(case["k"], parts)

    def evaluate(sequence):
        if sig.lane_precision:
            return mx_fp8_panels(sequence, m, n, sig.lane_precision)
        seed = bytes(m * n * 2)
        for lhs, rhs in sequence:
            seed = evaluate_virtual_tile(design, name, lhs, rhs, seed)
        return seed

    # Reversing whole K panels preserves the exact real product. Floating point order can still matter.
    result = evaluate(panels)
    reverse = evaluate(reversed(panels))
    if evaluate(panels[:1]) != evaluate_virtual_tile(design, name, *panels[0]):
        raise ValueError("first panel disagrees with the declared tile evaluator")
    words = np.frombuffer(result, "<u2").reshape(m, n)
    diff = np.count_nonzero(words.ravel() != np.frombuffer(reverse, "<u2"))
    restarted = np.zeros((m, n), dtype="<u2")
    for panel in panels:
        returned = evaluate_virtual_tile(design, name, *panel)
        restarted = add_returned(restarted, np.frombuffer(returned, "<u2").reshape(m, n))
    arrays = {key: np.stack([np.frombuffer(p[i], "u1").reshape(sig.shapes[i]) for p in panels])
              for i, key in enumerate(("lhs", "rhs"))}
    np.savez(folder / "words.npz", **arrays, expected=words)
    emission = {}
    if sig.lane_precision and not sig.packed_format and not sig.seeded:
        calls = list(isolate_updates(fold, panels))
        witness = verify_updates(fold, panels, calls)
        reduced = np.zeros_like(words)
        for panel in calls:
            returned = evaluate_virtual_tile(design, name, *panel)
            reduced = add_returned(reduced, np.frombuffer(returned, "<u2").reshape(m, n))
        emission["isolated_updates"] = {**witness, "differences": int(np.count_nonzero(reduced != words))}
    if sig.seeded and design.isa["xlen"] == 32:
        from merlin.verification.command_stream import Abstained, Refuted
        try:
            emission["image"] = register_program(design, name, panels, result, folder)
        except (ValueError, Abstained, Refuted) as error:
            emission["image_refusal"] = str(error)
    return dict(**emission, scope="one_output_tile_full_k", output_shape=[m, n], panel_depth=depth,
                reduction_order=fold.record(), continuation=plan,
                restarted_panel_differences=int(np.count_nonzero(words != restarted)),
                panel_count=len(panels), reversed_panel_differences=int(diff), expected_sha256=sha256_bytes(result),
                independent="unmeasured", inputs="generated_physical_words")


def generate(design, out):
    signatures = virtual_tile_signatures(design)
    rows = []
    for i, case in enumerate(design.application.get("matmuls", [])):
        mapping = case["mapping"]
        binding = design.software["mappings"][mapping]
        folder = out / f"application-{i}"
        folder.mkdir()
        row = dict(case=case, stages=binding["stages"], directory=folder.name,
                   reduction=binding["reduction"], policy_sha256=canonical_sha256(design.reduction_policy(mapping)),
                   device_execution="unmeasured")
        try:
            row.update(_execute(design, case, signatures.get(mapping), folder))
            row.update(status="evaluated", words_sha256=sha256_file(folder / "words.npz"))
        except (ValueError, NotImplementedError) as error:
            row.update(status="blocked", reason=str(error))
        rows.append(row)
    write_pretty_json(out / "applications.json", dict(design_sha256=design.sha256, cases=rows))
    return rows


def _register_consumer(design, gen, mapping, output, consumer):
    """Check one in-place, full-tile handoff using the readout's register group."""
    from merlin.contracts.dataflow import handoffs
    from merlin.contracts.isa.policy import forbidden
    from merlin.verification.command_cases import Draft

    sw = design.software
    flow = sw.get("dataflow")
    if not flow or not handoffs(flow, {mapping}, {consumer}):
        raise ValueError("no declared handoff")
    binding = sw["elementwise_mappings"][consumer]
    if "instruction" not in binding:
        raise ValueError("handoff requires a single consumer instruction")
    key = binding["instruction"]["id"]
    form = gen.isa.forms.get(key)
    if not form or form.get("availability", "available") != "available" or key in forbidden(design):
        raise ValueError("unavailable consumer form")
    rows, columns, _ = sw["mappings"][mapping]["tile"]
    if binding["columns"] != columns or binding["max_rows"] < rows:
        raise ValueError("consumer does not cover the product tile")
    case, = form["cases"]
    name = binding["semantics"]
    if ((case.get("numerical") or {}).get("rule") != name
            or len(case["reads"]) != 1 or len(case["writes"]) != 1):
        raise ValueError("expected a unary consumer with a bound numerical rule")
    draft = Draft(gen.isa, key, case)
    rule = design.numerics["elementwise"][name]
    formats = design.numerics["formats"]
    if output["format"] not in formats:
        raise ValueError("handoff requires an explicit output format")
    for tile, fmt in zip((*case["reads"], *case["writes"]), (rule["format"], rule["output"]), strict=True):
        if (tile["memory"] != output["memory"] or tile["format"] != output["format"]
                or formats[fmt] != formats[output["format"]] or tile["accumulate"] or tile["transposed"]):
            raise ValueError("consumer needs a different storage view")
        draft.place(tile, 0)
    commands = list(draft.commands())
    if len(commands) != 1 or commands[0][0] != key:
        raise ValueError("consumer requires separate configuration")
    return commands


def register_program(design, mapping, panels, expected, folder, *, initial=None, follow: tuple[str, bytes] | None = None):
    """Emit ordered panels and optionally check a consumer against an independent output."""
    from merlin.common.digest import write_pretty_json
    from merlin.oot import spec_test
    from merlin.verification.command_cases import Case, Draft

    from .native import export

    stages = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}
    if not {"load_weights", "first_product", "next_product", "readout"} <= stages.keys():
        raise ValueError("missing ordered reduction stages")
    if not panels or (initial is not None and "load_seed" not in stages):
        raise ValueError("requires a product and a declared stage for any initial sum")
    gen = spec_test.generator(design, seed=0)
    gen.steps, gen.used, gen.next_output = [], {}, gen.output.start
    gen.input_cursor = 0

    def stage(role, op):
        key = stages[role]
        if key not in gen.isa.forms:
            raise ValueError(f"no operand form for {role}")
        case, = gen.isa.forms[key]["cases"]
        if case["op"] != op or len(case["writes"]) != 1 or len(case["reads"]) != (2 if op == "matmul" else 1):
            raise ValueError(f"unsupported {role} operation")
        return Draft(gen.isa, key, case)

    def copy(draft, tile, *, out):
        memory = tile["memory"]
        store = gen.isa.stores[memory]
        if not store["registers"]:
            raise ValueError("requires register tiles")
        draft.place(tile, 0)
        parts, remainder = divmod(gen.isa.bits[tile["format"] or store["format"]], gen.isa.bits[store["format"]])
        if not parts or remainder:
            raise ValueError("tile words must occupy whole register lanes")
        gen.tested = draft.key
        gen.transfer(memory, 0, store["registers"] * parts, out=out)

    def strips(tile, logical):
        # A wide logical row is split into register-width strips. Each register drains all its rows.
        register = gen.isa.stores[tile["memory"]]
        if not register["registers"]:
            raise ValueError("requires register tiles")
        strip = register["lanes"] * gen.isa.bits[register["format"]] // 8
        layout = (register["registers"], -1, strip)
        physical = np.frombuffer(logical, "u1").reshape(layout).transpose(1, 0, 2).tobytes()
        return physical, strip

    seed = None
    seed_bytes = b""
    if initial is not None:
        seed = stage("load_seed", "move")
        seed_bytes, _ = strips(seed.case["reads"][0], initial)
    gen.inputs = seed_bytes + b"".join(right + left for left, right in panels)
    if len(gen.inputs) > spec_test.INPUT_BYTES:
        raise ValueError("application panel stream exceeds input memory")
    if seed is not None:
        copy(seed, seed.case["reads"][0], out=False)
        seed.place(seed.case["writes"][0], 0)
        gen.steps.append(list(seed.commands()))

    for i in range(len(panels)):
        push = stage("load_weights", "move")
        copy(push, push.case["reads"][0], out=False)
        push.place(push.case["writes"][0], 0)
        gen.steps.append(list(push.commands()))
        accumulate = i > 0 or seed is not None
        step = stage("next_product" if accumulate else "first_product", "matmul")
        lhs, rhs = step.case["reads"]
        dest, = step.case["writes"]
        if seed is not None and dest["memory"] != seed.case["writes"][0]["memory"]:
            raise ValueError("seed and product use different accumulators")
        if rhs["memory"] != push.case["writes"][0]["memory"] or bool(dest["accumulate"]) != accumulate:
            raise ValueError("product and declared accumulator chain disagree")
        copy(step, lhs, out=False)
        step.place(rhs, 0)
        step.place(dest, 0)
        target = len(gen.steps)
        gen.steps.append(list(step.commands()))
    pop = stage("readout", "move")
    pop.place(pop.case["reads"][0], 0)
    pop.place(pop.case["writes"][0], 0)
    gen.steps.append(list(pop.commands()))
    control = initial if len(panels) == 1 else None
    if follow is not None:
        control = expected
        consumer, expected = follow
        target = len(gen.steps)
        gen.steps.append(_register_consumer(design, gen, mapping, pop.case["writes"][0], consumer))
    copy(pop, pop.case["writes"][0], out=True)
    predicted = gen.predict(gen.steps)
    physical, strip = strips(pop.case["writes"][0], expected)
    if gen.input_cursor != len(gen.inputs) or predicted != dict(enumerate(physical)):
        raise ValueError("instruction-by-instruction prediction disagrees with ordered tile contract")
    program = Case(mapping, gen.steps, predicted, gen.waits, target)
    omitted = None
    if control is not None:
        omitted = gen.predict(gen.steps[:target] + gen.steps[target + 1:])
        unchanged, _ = strips(pop.case["writes"][0], control)
        if omitted != dict(enumerate(unchanged)) or omitted == predicted:
            raise ValueError("omitting the selected operation must recover its input and change the output")
    write_pretty_json(folder / "commands.json", {"steps": gen.steps, "target_step": target})
    (folder / "inputs.bin").write_bytes(gen.inputs)
    image = export(design, program, folder / "image", omitted_expected=omitted)
    return dict(image, strip_bytes=strip,
                inputs_sha256=sha256_file(folder / "inputs.bin"), commands_sha256=sha256_file(folder / "commands.json"))
