from pathlib import Path

from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.testgen.eqsat import generate


def test_row_pack_guards_on_input_program(tmp_path):
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    baseline = generate(design, tmp_path / "baseline", mapping="mxu0_matmul")
    assert baseline["alternatives"] == [2, 1]
    source = (tmp_path / "baseline/source.mlir").read_text()
    module = ir.parse(source)
    before = ir.print_generic(module)
    assert discover(design, module)["rewrite_candidates"] == [
        {"rule": "tile-rows", "root": 4, "mapping": "mxu0_matmul",
         "row_ranges": [[16, 16], [0, 16]], "tile_mnk": [32, 32, 32]}
    ]
    assert ir.print_generic(module) == before
    for malformed in (source.replace("xf8E4M3FN>", "xi8>"),
                      source.replace("xbf16>", "xf32>"),
                      source.replace('(%0, %2) :', '(%0, %2) {mode = "other"} :')):
        assert malformed != source
        parsed = ir.parse(malformed)
        parsed.verify()
        assert "rewrite_candidates" not in discover(design, parsed)
    path = tmp_path / "supplied.mlir"
    for i, (value, replacement, status) in enumerate((
        ("%3[16, 0]", "%3[5, 0]", "matched"),
        ("%1, %2)", "%1, %0)", "no_matching_region"),
        ("%3[16, 0]", "%3[17, 0]", "no_matching_region"),
        ("%3[16, 0] [16, 32] [1, 1]", "%3[16, 0] [16, 32] [2, 1]", "no_matching_region"),
    )):
        assert value in source
        path.write_text(source.replace(value, replacement))
        assert bool(discover(design, path.read_text()).get("rewrite_candidates")) == (status == "matched")
        result = generate(design, tmp_path / str(i), mapping="mxu0_matmul", program=path)
        assert result["status"] == status
        if status == "matched":
            assert result["row_ranges"] == [[(5,16), (0,16)]]


def test_target_name_is_irrelevant_to_row_identity(tmp_path):
    from copy import deepcopy

    design = deepcopy(load_design(Path(__file__).resolve().parents[1] / "spec"))
    for view in (design.numerics, design.software, design.isa, design.application):
        view["target"] = "renamed_unit"
    design.configuration["target"] = "renamed_unit"
    design.validate()
    result = generate(design, tmp_path / "renamed", mapping="mxu0_matmul")
    assert result["alternatives"] == [2, 1]
    assert "renamed_unit_tile." in (tmp_path / "renamed" / "row-packed.mlir").read_text()


def test_packed_capture_replays_with_fresh_pins_and_the_same_bf16_words(tmp_path):
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.contract_tile")
    from m2m.api import convert
    from m2m.contract_tile import tile

    from merlin.compiler.discovery.tile_rows import bound_row_matches
    from merlin.compiler.interface.tiles import SOURCE, verified_tile_values
    from merlin.compiler.pipeline import lower, selected_plan
    from merlin.compiler.placement import PlacementError
    from merlin.compiler.quantization.torchao import FloatingTileQuantization
    from merlin.testgen.quantization.floating import write_capture
    from merlin.verification.design_reference import ordered_fp8

    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    adapter = FloatingTileQuantization(design, "mxu0_matmul")
    identity = adapter.identity

    class Rows(torch.nn.Module):
        def forward(self, a, b, w):
            lhs, rhs = tile(a, w, *identity), tile(b, w, *identity)
            return torch.cat((lhs[13:], rhs[2:15]), dim=0)

    random = torch.Generator().manual_seed(33)
    args = tuple(torch.randint(-7, 8, (32, 32), generator=random).to(torch.float8_e4m3fn) for _ in range(3))
    export = torch.export.export(Rows(), args)
    converted = convert(export, args)
    a, b, w = (v.view(torch.uint8).numpy() for v in args)
    words = [torch.from_numpy(ordered_fp8(x, w.T)).to(torch.bfloat16) for x in (a, b)]
    golden = torch.cat((words[0][13:], words[1][2:15]))
    assert torch.equal(export.module()(*args).view(torch.uint16), golden.view(torch.uint16))
    write_capture(tmp_path, "rows", converted, (golden,), recipe=adapter.recipe)

    source_path = tmp_path / "programs/rows/model.mlir"
    candidate, = discover(design, source_path.read_text())["rewrite_candidates"]
    assert candidate["rule"] == "tile-rows" and candidate["row_ranges"] == [[13, 19], [2, 13]]
    for i, value in enumerate(args):
        (tmp_path / f"arg{i}.bin").write_bytes(value.view(torch.uint8).numpy().tobytes())
    proof = tmp_path / "proof"
    report = generate(design, proof, mapping="mxu0_matmul", rule="tile-rows", program=source_path, inputs=tmp_path)
    assert report["alternatives"] == [2, 1] and report["exact_output_elements"] == golden.numel()
    assert (proof / "output.bin").read_bytes() == golden.view(torch.uint16).numpy().tobytes()

    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    pack = {**plan, "transforms": [{"pass": "tile.pack_rows"}]}

    def run(selection):
        result, = lower(tmp_path, [design], selection, tile_recipe=adapter.recipe, check_level="each")
        assert result.record["check"]["final"]["ok"]
        return result

    original, packed = run(plan), run(pack)
    assert [p.placement["dispatches"] for p in (original, packed)] == [2, 1]
    assert packed.record["transforms"][0]["rewrites"] == 1
    assert "equivalence." not in packed.text
    assert original.dispatch_search["program_key"] != packed.dispatch_search["program_key"]
    assert run(selected_plan(pack, [packed.dispatch_search])).text == packed.text
    with pytest.raises(PlacementError, match="matching pinned program"):
        run(selected_plan(pack, [original.dispatch_search]))

    def source():
        module = converted.module.clone()
        products = [op for op in module.walk() if ir.op_name(op) == SOURCE]
        assert len(bound_row_matches(module, [design])) == 1
        return module, products

    module, (first, second) = source()
    second.operands = (second.operands[0], first.operands[0])
    assert not bound_row_matches(module, [design])
    result, = first.parent_block().last_op.operands
    assert result in verified_tile_values(module, [design], adapter.recipe)
    module, (first, second) = source()
    second.attributes["contract_sha256"] = second.attributes["design_sha256"]
    assert not bound_row_matches(module, [design])
    assert "rewrite_candidates" not in discover(design, module)
    module, (first, second) = source()
    block = first.parent_block()
    block.last_op.operands = (*block.last_op.operands, first.results[0])
    assert not bound_row_matches(module, [design])
    assert block.last_op.operands[0] in verified_tile_values(module, [design], adapter.recipe)

    # Only the second pair can be removed. Projecting to virtual tiles must respect that guard.
    values = {}
    copies = [op.clone(values) for op in block.ops if op is not block.last_op]
    block.insert_ops_before(copies, block.last_op)
    block.last_op.operands = (*block.last_op.operands, copies[-1].results[0])
    ir.entry_function(module).update_function_type()
    mixed = tmp_path / "mixed.mlir"
    mixed.write_text(ir.print_generic(module))
    assert len(discover(design, module)["rewrite_candidates"]) == 1
    report = generate(design, tmp_path / "mixed", mapping="mxu0_matmul", rule="tile-rows", program=mixed)
    assert report["row_ranges"] == [[(13, 19), (2, 13)]]
