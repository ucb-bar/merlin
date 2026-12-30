"""Exercise application reduction depths using the mapping's ordered numerical contract."""

import numpy as np

from merlin.common.digest import canonical_sha256, sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts.dialects.virtual import evaluate_virtual_tile, sample_virtual_tile, virtual_tile_signatures
from merlin.contracts.numerics.mx_block import mx_fp8_panels
from merlin.testgen.matmul.generate import generate_matmul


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
    arrays = {key: np.stack([np.frombuffer(p[i], "u1").reshape(sig.shapes[i]) for p in panels])
              for i, key in enumerate(("lhs", "rhs"))}
    np.savez(folder / "words.npz", **arrays, expected=words)
    emission = {}
    if sig.seeded and design.isa["xlen"] == 32:
        from merlin.verification.command_stream import Abstained, Refuted
        try:
            emission["image"] = register_program(design, name, panels, result, folder)
        except (ValueError, Abstained, Refuted) as error:
            emission["image_refusal"] = str(error)
    return dict(**emission, scope="one_output_tile_full_k", output_shape=[m, n], panel_depth=depth,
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


def register_program(design, mapping, panels, expected, folder):
    """Materialize a declared reduction on a register machine. Feed each weight before its K panel."""
    from merlin.common.digest import write_pretty_json
    from merlin.oot import spec_test
    from merlin.verification.command_cases import Case, Draft
    from .native import export

    stages = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}
    if not {"load_weights", "first_product", "next_product", "readout"} <= stages.keys():
        raise ValueError("missing ordered reduction stages")
    gen = spec_test.generator(design, seed=0)
    gen.steps, gen.used, gen.next_output = [], {}, gen.output.start
    gen.inputs = b"".join(right + left for left, right in panels)
    if len(gen.inputs) > spec_test.INPUT_BYTES:
        raise ValueError("application panel stream exceeds input memory")
    gen.input_cursor = 0

    def stage(role, op):
        key = stages[role]
        if key not in gen.isa.forms:
            raise ValueError(f"no operand form for {role}")
        case, = gen.isa.forms[key]["cases"]
        if case["op"] != op or len(case["writes"]) != 1:
            raise ValueError(f"unsupported {role} operation")
        return Draft(gen.isa, key, case)

    def copy(draft, tile, *, out):
        memory = tile["memory"]
        store = gen.isa.stores[memory]
        if not store["registers"]:
            raise ValueError("requires register tiles")
        draft.place(tile, 0)
        parts = gen.isa.bits[tile["format"] or store["format"]] // gen.isa.bits[store["format"]]
        gen.tested = draft.key
        gen.transfer(memory, 0, store["registers"] * parts, out=out)

    for i in range(len(panels)):
        push = stage("load_weights", "move")
        copy(push, push.case["reads"][0], out=False)
        push.place(push.case["writes"][0], 0)
        gen.steps.append(list(push.commands()))
        step = stage("next_product" if i else "first_product", "matmul")
        lhs, rhs = step.case["reads"]
        dest, = step.case["writes"]
        if rhs["memory"] != push.case["writes"][0]["memory"] or bool(dest["accumulate"]) != bool(i):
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
    copy(pop, pop.case["writes"][0], out=True)
    predicted = gen.predict(gen.steps)
    # A wide logical row is split into register-width strips. Each register drains all its rows.
    register = gen.isa.stores[pop.case["writes"][0]["memory"]]
    strip = register["lanes"] * gen.isa.bits[register["format"]] // 8
    layout = (register["registers"], -1, strip)
    physical = np.frombuffer(expected, "u1").reshape(layout).transpose(1, 0, 2).tobytes()
    if gen.input_cursor != len(gen.inputs) or predicted != dict(enumerate(physical)):
        raise ValueError("instruction-by-instruction prediction disagrees with ordered tile contract")
    program = Case(mapping, gen.steps, predicted, gen.waits, target)
    write_pretty_json(folder / "commands.json", {"steps": gen.steps, "target_step": target})
    (folder / "inputs.bin").write_bytes(gen.inputs)
    return dict(export(design.isa, program, folder / "image"), strip_bytes=strip,
                inputs_sha256=sha256_file(folder / "inputs.bin"), commands_sha256=sha256_file(folder / "commands.json"))
