"""CPU evidence covers physical bytes and independent logical arithmetic."""

import json
from copy import deepcopy

import pytest

from merlin.contracts import Design, load_design
from merlin.contracts.architecture import Compute, Execution, Storage, Transfers
from merlin.contracts.numerics.declarations import BinaryFloat, external_reduction
from merlin.contracts.numerics.dot import NarrowDot
from merlin.contracts.programming import Memory, SoftwareTarget
from merlin.testgen.support import mixed


@pytest.mark.parametrize(("target", "count"), [("atlas", 2), ("mx_gemmini", 3)])
def test_logical_reference_checks_every_word(target, count):
    design = load_design(f"examples/designs/{target}/spec")
    report = mixed.qualify_mixed(design)
    assert not report["device_executed"]
    assert len(report["rows"]) == count
    for row in report["rows"]:
        assert row["status"] == "sampled"
        assert row["comparison"] == {"mismatches": 0, "first": None}
        assert row["negative_control"]["mismatches"] > 0
        continuation = row["continuation"]
        assert continuation["comparison"] == {"mismatches": 0, "first": None}
        assert continuation["negative_control"]["mismatches"] > 0
        edge, = continuation["plan"]["carry_edges"]
        assert edge["carry"] == ("seed" if row["seeded"] else "resident")
        assert continuation["plan"]["updates"] == 2 * continuation["order"]["updates_per_panel"]
        different = row["negative_control"]["first"]
        assert different["expected"] != different["observed"]
        assert len(row["packed_sha256"]) == 2 + int(row["seeded"])
        assert row["logical_shapes"][2] == row["tensor_abi"]["shapes"][2]
        if row["packed_format"]:
            assert row["logical_shapes"][:2] != row["tensor_abi"]["shapes"][:2]
    json.dumps(report, allow_nan=False)


def _machine(target, operation, nickname="fp8.e4m3.raw", *, max_code=119):
    dot = NarrowDot(operand=BinaryFloat(nickname, 4, 3, 7),
                    accumulator=BinaryFloat("bf16.raw", 8, 7, 127),
                    readout=BinaryFloat("fp32.raw", 8, 23, 127),
                    max_code=max_code, scale_bits=8, pack_exponents=(-6, 7))
    memory = (Memory("bus", 4096, 4, 4, "operand", banks=1), Memory("sum", 4096, 4, 2, "result", banks=1))
    stages = ["load_weights", "first_product", "next_product", "readout"]
    sw = SoftwareTarget(target, None, Storage(memory), Compute(), Transfers(), Execution()).software({"width": 4})
    sw["mappings"][operation] = {
        "operation": "matmul", "tile": [3, 7, 11], "operand_storage": "bus", "result_storage": "sum",
        "reduction": "ordered", "transpose_weights": False, "weight_slots": 1,
        "result": {"readout": {"dtype": "bf16.raw", "bits": 16}},
        "stages": [{"instruction": "DOT", "role": role, "controls": []} for role in stages],
    }

    def view(key, **fields):
        return dict(schema=f"merlin.design.{key}", target=target, unresolved=[], **fields)

    formats = {name: dot.accumulator.record() for name in ("partial_sum", "accumulator", "result")}
    formats["operand"] = dot.operand.record()
    return Design(
        sw, view("nums", formats=formats, functions={}, reductions={
            "ordered": external_reduction(unsupported="external CPU check"),
        }, policy=dot.rounded_mac(flush_subnormals=True, signed_zero=True)),
        view("isa", xlen=32, instructions=[{
            "id": "DOT", "priority": 0, "encoding": "word", "width": 32, "mask": 0xffffffff,
            "match": 3, "operands": [], "operand_domains": [],
        }]),
        view("app", matmuls=[], workloads=[], acceptance={}), {},
    )


def test_independent_unseeded_machine_renaming_and_wrong_cadence():
    design = _machine("Probe", "small")
    row, = mixed.qualify_mixed(design)["rows"]
    alias, = mixed.qualify_mixed(_machine("Other", "another"))["rows"]
    assert row["status"] == "sampled" and not row["seeded"]
    assert row["logical_shapes"] == [[3, 11], [11, 7], [3, 7]]
    assert alias == {**row, "mapping": "another"}
    design.numerics["policy"]["reduction_cadence"] = "per_block"
    refused, = mixed.qualify_mixed(design)["rows"]
    assert refused["status"] == "refused" and refused["semantics_sha256"] != row["semantics_sha256"]


def test_corrupted_physical_result_is_visible(monkeypatch):
    real = mixed.evaluate_virtual_tile

    def alter(*args):
        data = real(*args)
        return bytes([data[0] ^ 1]) + data[1:]

    monkeypatch.setattr(mixed, "evaluate_virtual_tile", alter)
    row, = mixed.qualify_mixed(_machine("Lab", "array"))["rows"]
    assert row["status"] == "mismatch"
    assert row["comparison"]["mismatches"] == 1
    assert row["comparison"]["first"]["cell"] == [0, 0]


def test_mixed_probe_uses_geometry_even_for_a_format_with_no_digits():
    design = _machine("Lab", "array", "narrow")
    row, = mixed.qualify_mixed(design)["rows"]
    assert row["status"] == "sampled" and row["operand_bias"] == 7
    fmt = design.numerics["formats"]["operand"]
    fmt["binary"]["bias"] = 8
    refused, = mixed.qualify_mixed(design)["rows"]
    assert refused["status"] == "refused" and refused["semantics_sha256"] != row["semantics_sha256"]
    fmt["binary"]["fraction_bits"] = 2
    with pytest.raises(ValueError, match="storage width"):
        design.validate()


@pytest.mark.parametrize("target", ["atlas", "mx_gemmini"])
def test_changing_the_bias_cannot_keep_a_physical_witness(target):
    design = deepcopy(load_design(f"examples/designs/{target}/spec"))
    for mapping in design.software["mappings"].values():
        reduction = design.numerics["reductions"][mapping["reduction"]]
        design.numerics["formats"][reduction["operand"]]["binary"]["bias"] += 1
    report = mixed.qualify_mixed(design)
    assert report["rows"] and all(row["status"] == "refused" for row in report["rows"])


@pytest.mark.parametrize("limit", [120, 125, 127])
def test_partial_last_exponent_is_not_an_entire_fp8_domain(limit):
    full = _machine("Lab", "array", max_code=126)
    narrow = _machine("Lab", "array", max_code=limit)
    checked, = mixed.qualify_mixed(full)["rows"]
    refused, = mixed.qualify_mixed(narrow)["rows"]
    assert checked["status"] == "sampled" and refused["status"] == "refused"
    assert checked["semantics_sha256"] != refused["semantics_sha256"]


def test_source_grid_and_partial_sum_bound_are_checked_independently():
    from dataclasses import replace

    import numpy as np

    design = _machine("Unknown", "small", "unnamed")
    sig = mixed.virtual_tile_signatures(design)["small"]
    sample = mixed.product_sample(design, sig, mixed.product_contract(design, "small", sig), 97)
    source = sample.source()
    assert source.comparison["verdict"] == "counterexample"
    assert source.comparison["mismatches"] > 0
    assert len(source.inputs) == 2
    lhs, rhs = source.inputs
    np.testing.assert_array_equal(lhs @ rhs, source.accumulator, strict=True)
    with pytest.raises(ValueError, match="dyadic grid"):
        replace(sample, lhs=sample.lhs + 1 / 64).source()
    with pytest.raises(ValueError, match="accumulation bound"):
        replace(sample, lhs=sample.lhs * 2**16).source()


def test_cancellation_distinguishes_seed_loss_from_term_alignment():
    design = load_design("examples/designs/atlas/spec")
    outcomes = {}
    for name, sig in mixed.virtual_tile_signatures(design).items():
        contract = mixed.product_contract(design, name, sig)
        sample = mixed.product_sample(design, sig, contract, 97, form="cancellation")
        assert sample.expected.tobytes() == mixed.evaluate_virtual_tile(design, name, *sample.packed)
        source = sample.source()
        # 256*256 - 256*256 with a 2^-12 residual, either last or in the seed.
        assert list(source.accumulator[:2, 0]) == [2**-12, 2**-12]
        outcomes[contract["policy"]["reduction_cadence"]] = list(sample.expected[:2, 0])
    tiny = (127 - 12) << 7
    assert outcomes == {"per_step": [tiny, 0], "per_instruction": [0, 0]}


def test_handoff_requires_a_route_and_exact_arithmetic_on_the_readout(tmp_path):
    from hashlib import sha256

    import numpy as np

    from merlin.testgen.support.lanes import register_handoffs

    design = deepcopy(load_design("examples/designs/atlas/spec"))
    sw = design.software
    flow = sw["dataflow"]
    producer, consumer = flow["edges"][0]
    name = flow["engines"][producer][0]
    sig = mixed.virtual_tile_signatures(design)[name]
    sample = mixed.product_sample(design, sig, mixed.product_contract(design, name, sig), 97)
    # Use a different mapping name from the numerical rule.
    bindings = sw["elementwise_mappings"]
    bindings["rectifier"] = bindings.pop("relu")
    flow["engines"][consumer] = ["rectifier"]
    words = np.arange(65536, dtype="<u2")
    words[words >= 32768] = 0
    digest = sha256(words.tobytes()).hexdigest()
    match = {"guard": "all", "source": "clear negative words", "source_sha256": digest, "mismatches": 0}
    row = {"lane": "relu", "status": "exact", "reference_sha256": digest, "matches": [match]}

    def evaluate(folder):
        evidence = {"design_sha256": design.sha256, "rows": [row]}
        return register_handoffs(design, name, sample, tmp_path / folder, evidence)

    item, = evaluate("accepted")
    assert item["consumer"] == "rectifier" and item["status"] == "predicted"
    assert item["edges"] == [[producer, consumer]]
    match["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="BF16 table"):
        evaluate("stale")
    match["source_sha256"] = digest
    row["status"] = "guarded"
    assert not evaluate("partial")
    row["status"] = "exact"
    bindings["rectifier"]["max_rows"] = 1
    blocked, = evaluate("short")
    assert blocked["status"] == "blocked" and "cover" in blocked["reason"]
    flow["edges"] = []
    assert not evaluate("no-route")


@pytest.mark.parametrize("rows,depth", [(6, 12), (5, 10), (7, 3), (1, 1)])
def test_disjoint_windows_preserve_logical_products(rows, depth):
    import numpy as np

    rng = np.random.default_rng(11)
    lhs = rng.integers(-7, 7, (rows, depth)).astype(np.float32)
    rhs = rng.integers(-7, 7, (depth, 3)).astype(np.float32)
    seed = rng.integers(-7, 7, (rows, 3)).astype(np.float32)
    expected = lhs @ rhs + seed
    tile = mixed.SourceProduct((seed, lhs, rhs), expected, expected, {})
    source, layout = tile.windows()
    image, filters, residual = source.inputs
    kh, kw = layout["stride"]
    height, width = layout["output_grid"]
    assert height * width == rows
    for i in range(rows):
        y, x = divmod(i, width)
        patch = image[0, :, y * kh:(y + 1) * kh, x * kw:(x + 1) * kw]
        np.testing.assert_array_equal(patch.ravel(), lhs[i])
        result = (filters * patch).sum(axis=(1, 2, 3)) + residual[0, :, y, x]
        np.testing.assert_array_equal(result, expected[i])
        np.testing.assert_array_equal(result, source.accumulator[0, :, y, x])


def test_reduction_order_is_a_fold_over_panels_and_updates():
    from merlin.contracts.numerics.continuation import ReductionOrder, Segment

    # A different machine has three updates per panel and two panels per launch.
    fold = ReductionOrder(24, 8, 24, "bf16", "add_scaled_partial", False)
    first = Segment(0, 48, "initial")
    valid = fold.check(72, [first, Segment(48, 72, "resident")])
    assert valid["updates"] == 9 and valid["scope"] == "update_order_only"
    for part, reason in [
        (Segment(24, 72, "resident"), "ordered"),
        (Segment(56, 72, "resident"), "ordered"),
        (Segment(48, 64, "resident"), "cuts a panel"),
        (Segment(48, 72, "add_result"), "reduction tree"),
        (Segment(48, 72, "seed"), "no accumulator input"),
        (Segment(48, 72, "initial"), "lost"),
    ]:
        with pytest.raises(ValueError, match=reason):
            fold.check(72, [first, part])
    with pytest.raises(ValueError, match="incomplete"):
        fold.check(72, [first])
    with pytest.raises(ValueError, match="scale groups"):
        ReductionOrder(24, 8, 12, "bf16", "add_scaled_partial", False)
    single = ReductionOrder(8, 8, 8, "bf16", "add_scaled_partial", False)
    assert single.check(56, [first, Segment(48, 56, "add_result")])["updates"] == 7


def test_mnemonic_candidates_share_the_qualified_update_order():
    from merlin.contracts.isa.semantics import describe

    design = load_design("examples/designs/mx_gemmini/spec")
    rows = {r["mapping"]: r for r in mixed.qualify_mixed(design)["rows"]}
    found = set()
    for instruction in describe(design).values():
        for candidate in instruction["numerical_candidates"]:
            name = candidate["mapping"]
            if name in rows:
                assert candidate["reduction_order"] == rows[name]["continuation"]["order"]
                assert candidate["semantics_sha256"] == rows[name]["semantics_sha256"]
                found.add(name)
    assert found == set(rows)


def test_continuation_mutation_fails_even_when_every_tile_is_correct(monkeypatch):
    design = load_design("examples/designs/mx_gemmini/spec")

    def restart(panels, m, n, lanes):
        left, right = panels[-1]
        return mixed.evaluate_virtual_tile(design, "projection", left, right)

    monkeypatch.setattr(mixed, "mx_fp8_panels", restart)
    row, = (r for r in mixed.qualify_mixed(design)["rows"] if r["mapping"] == "projection")
    assert row["comparison"]["mismatches"] == 0
    assert row["status"] == "mismatch" and row["continuation"]["comparison"]["mismatches"] > 0


def test_repacking_preserves_original_scale_binding_and_order():
    from merlin.contracts.numerics.continuation import ReductionOrder
    from merlin.testgen.qualification.repacking import isolate_updates, verify_updates

    fold = ReductionOrder(6, 2, 6, "bf16", "add_scaled_partial", False)
    sources = [(bytes(range(14)), bytes(range(21)))]
    calls = list(isolate_updates(fold, sources))
    assert verify_updates(fold, sources, calls)["updates"] == 3
    assert calls[-1][0][:7] == bytes([4, 5, 0, 0, 0, 0, 6])
    with pytest.raises(ValueError, match="one returned"):
        verify_updates(fold, sources, calls[:-1])
    with pytest.raises(ValueError, match="ordered"):
        verify_updates(fold, sources, calls[::-1])
    for index, reason in ((-1, "scale"), (9, "padding"), (0, "ordered")):
        lhs, rhs = calls[-1]
        changed = bytearray(rhs)
        changed[index] ^= 1
        with pytest.raises(ValueError, match=reason):
            verify_updates(fold, sources, [*calls[:-1], (lhs, bytes(changed))])
