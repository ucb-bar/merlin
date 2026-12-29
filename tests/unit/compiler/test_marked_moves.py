"""A backend marks static moves, and Merlin places them only while the marks still name what they copy."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import arith
from xdsl.dialects.builtin import StringAttr, TensorType, bf16
from xdsl.rewriter import Rewriter

from merlin.compiler.discovery.moves import mark, regions
from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.frontend.sections import partition
from merlin.compiler.interface import InterfaceError, moves
from merlin.compiler.interface.moves import REGION, is_move, trace
from merlin.compiler.normalize import fusion
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.grading import probe
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import forms
from merlin.verification.reference import evaluate, storage_dtype

ATLAS = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
# The second tile turned over, its columns reversed, then 40 rows of both from row 16 on, and zeros below them.
MOVES = """
    func.func @moves(%a: T32x32, %b: T32x32) -> (T32x32, T32x32) {
      %zero = arith.constant 0.0 : f8E4M3FN
      %order = tensor.empty() : T32x32
      %turned = linalg.transpose ins(%b : T32x32) outs(%order : T32x32) permutation = [1, 0]
      %seed = tensor.empty() : T32x32
      %back = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, 31 - d1)>, affine_map<(d0, d1) -> (d0, d1)>],
          iterator_types = ["parallel", "parallel"]} ins(%turned : T32x32) outs(%seed : T32x32) {
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          linalg.yield %code : f8E4M3FN
      } -> T32x32
      %both = tensor.concat dim(0) %a, %back : (T32x32, T32x32) -> T64x32
      %some = tensor.extract_slice %both[16, 0] [40, 32] [1, 1] : T64x32 to T40x32
      %blank = tensor.splat %zero : T64x32
      %full = tensor.insert_slice %some into %blank[0, 0] [40, 32] [1, 1] : T40x32 into T64x32
      %one = tensor.extract_slice %full[0, 0] [32, 32] [1, 1] : T64x32 to T32x32
      %two = tensor.extract_slice %full[32, 0] [32, 32] [1, 1] : T64x32 to T32x32
      return %one, %two : T32x32, T32x32
    }"""
# Fusion can join the negation, which has no mark, with the copy behind it, which has one.
SAME = "affine_map<(d0, d1) -> (d0, d1)>"
POINTWISE = f"""{{indexing_maps = [{SAME}, {SAME}], iterator_types = ["parallel", "parallel"]}}"""
AGAIN = MOVES.replace("%some = tensor.extract_slice %both", f"""%room = tensor.empty() : T64x32
      %minus = linalg.generic {POINTWISE} ins(%both : T64x32) outs(%room : T64x32) {{
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          %opposite = arith.negf %code : f8E4M3FN
          linalg.yield %opposite : f8E4M3FN
      }} -> T64x32
      %copy = linalg.generic {POINTWISE} ins(%minus : T64x32) outs(%room : T64x32) {{
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          linalg.yield %code : f8E4M3FN
      }} -> T64x32
      %some = tensor.extract_slice %copy""")
# A pair of reshapes that change nothing makes the second output.
PAIR = MOVES.replace("      return %one, %two", """      %line = tensor.collapse_shape %two [[0, 1]] : T32x32 into tensor<1024xf8E4M3FN>
      %same = tensor.expand_shape %line [[0, 1]] output_shape [32, 32] : tensor<1024xf8E4M3FN> into T32x32
      return %one, %same""")
# The operation that reads the first output stands before the last move.
EARLY = MOVES.replace("      %two =", f"""      %room = tensor.empty() : T32x32
      %read = linalg.generic {POINTWISE} ins(%one : T32x32) outs(%room : T32x32) {{
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          %opposite = arith.negf %code : f8E4M3FN
          linalg.yield %opposite : f8E4M3FN
      }} -> T32x32
      %two =""").replace("return %one, %two", "return %read, %two")


def parsed(text=MOVES):
    return ir.parse(text.replace("T32x32", "tensor<32x32xf8E4M3FN>").replace("T40x32", "tensor<40x32xf8E4M3FN>")
                    .replace("T64x32", "tensor<64x32xf8E4M3FN>"))


def capture(text=MOVES, outputs=None, unmarked=()):
    """The program, with its moves marked as one region that makes the results of the program, or the named values."""
    module = parsed(text)
    block = next(op for op in module.walk() if is_move(op)).parent_block()
    named = {value.name_hint: value for op in block.ops for value in op.results}
    mark([op for op in block.ops if is_move(op) and op.results[0].name_hint not in unmarked],
         block.last_op.operands if outputs is None else [named[name] for name in outputs], 0, "gather")
    return module


def lower(module, design, plan=None, accepts=("dispatch_move", "dispatch_elementwise"), kinds=()):
    source = FrontendProgram.from_prepared_ir("moves", ir.print_generic(module))
    if kinds:
        source = replace(source, program=SimpleNamespace(record={}, arguments=[
            SimpleNamespace(index=n, name=f"a{n}", kind=kind) for n, kind in enumerate(kinds)]))
    capability = SimpleNamespace(accepts=accepts, dispatch_schedules=())
    return lower_prepared(source, [design], {"schema": "merlin.plan", "placement": {"automatic": {}} | (plan or {})},
                          outlined=True, supports_region=lambda region: forms.supports_region(capability, region))


def draws(shapes=((32, 32), (32, 32))):
    rng = np.random.default_rng(3)
    return [rng.integers(0, 256, shape, np.uint8).view(storage_dtype("f8E4M3FN")) for shape in shapes]


def same(module, placed, arguments, bound=None):
    """Whether both programs write the same bytes."""
    rows = zip(evaluate(placed, bound or arguments), evaluate(module, arguments), strict=True)
    return all(np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8)) for got, want in rows)


def on_host(lowered, reason):
    """Whether no unit runs the moves, for a reason that the record gives."""
    refusals = [row["reason"] for row in lowered.dispatch_search["refusals"] if row["code"] == "marked_moves"]
    return not moved(lowered) and bool(refusals) and all(reason in row for row in refusals)


def moved(lowered):
    return any(row.is_move for row in outlined.dispatches(ir.parse(lowered.text)))


@pytest.fixture(scope="module")
def design():
    return load_design(ATLAS)


def test_a_marked_region_is_one_proved_call(design):
    module = capture()
    lowered = lower(module, design)
    placed = ir.parse(lowered.text)
    row, = outlined.dispatches(placed)  # The transpose is no lane of its own, since the region holds it.
    assert row.is_move and row.mapping == "gather" and row.requires_command_proof
    assert outlined.verify(placed, [design])["host_ops"] == 0 and REGION not in lowered.text
    assert [found["form"] for found in forms.forms_of(lowered.text)] == ["dispatch_move"]
    site, = lowered.placement["sites"]
    assert site["kind"] == "move" and site["placed"] == design.name
    contract, = PlacedProgram(lowered.text, design).contracts()
    assert contract["moves"]["results"] == ((32, 32),) * 2 and contract["command_proof"]
    assert contract["moves"]["sha256"] == row.attributes["sha256"].data

    second, first = np.arange(1, 2049).reshape(2, 32, 32)  # The moves read the second tile first.
    rows = np.concatenate([first, second.T[:, ::-1]])[16:56]
    assert np.array_equal(np.concatenate(trace(row.block)), np.pad(rows, ((0, 24), (0, 0))))
    assert same(module, placed, draws())


@pytest.mark.parametrize("change", ["units", "site", "accepts", "mapping", "tile", "element"])
def test_a_plan_a_backend_or_a_design_can_keep_a_region_on_the_host(design, change):
    module = capture()
    name = lower(module, design).placement["sites"][0]["site"]
    row = design.software["move_mappings"]["gather"]
    rows = {"mapping": {}, "tile": {"gather": row | {"tile": [32, 16]}},
            "element": {"gather": row | {"formats": ["result"]}}}.get(change, {"gather": row})
    changed = replace(design, software=design.software | {"move_mappings": rows})
    lowered = lower(module, changed, {"units": {"units": []}, "site": {"sites": {name: "host"}}}.get(change),
                    ("dispatch_elementwise",) if change == "accepts" else ("dispatch_move",))
    placed = ir.parse(lowered.text)
    assert not outlined.dispatches(placed) and same(module, placed, draws())


def test_fusion_keeps_the_edge_of_a_region(design, monkeypatch):
    module = capture(AGAIN, unmarked=("turned", "back", "both"))
    lowered = lower(module, design)
    assert moved(lowered) and same(module, ir.parse(lowered.text), draws())
    # Without the guard the fused operation takes the mark of its consumer, and negates.
    monkeypatch.setattr(fusion, "REGION", "merlin.other")
    lowered = lower(module, design)
    assert on_host(lowered, "linalg.generic is not a static move") and same(module, ir.parse(lowered.text), draws())


@pytest.mark.parametrize(("text", "outputs", "reason"), [
    (PAIR, None, "is no output"), (EARLY, ("one", "two"), "before the last"), (MOVES, ("one",), "is no output"),
])
def test_a_region_that_lost_an_output_stays_on_the_host(design, text, outputs, reason):
    module = capture(text, outputs)
    lowered = lower(module, design)
    assert on_host(lowered, reason) and same(module, ir.parse(lowered.text), draws())


def test_a_transpose_that_moves_into_a_stored_weight_leaves_its_region_on_the_host(design):
    module, (image, weight) = capture(), draws()
    lowered = lower(module, design, kinds=("input", "parameter"))
    assert on_host(lowered, "copy other elements")
    assert same(module, ir.parse(lowered.text), [image, weight], [image, np.ascontiguousarray(weight.T)])


def test_a_section_with_a_part_of_a_region_stays_on_the_host(design):
    found = partition(None, "op", text=ir.print_generic(capture()), name="moves")
    ops = sorted(index for section in found.sections for index in section.ops)
    for members in (ops, ops[:-1], ops[1:]):
        module, inputs, _, _ = found._extract(members)
        lowered = lower(module, design)
        assert moved(lowered) if members is ops else on_host(lowered, "")
        assert same(module, ir.parse(lowered.text), draws([found.value_type(ref).get_shape() for ref in inputs]))


def test_marks_under_a_condition_stay_on_the_host(design):
    body = MOVES[MOVES.index("{") + 1:MOVES.rindex("}")].replace("return", "scf.yield")
    module = capture(f"""func.func @moves(%a: T32x32, %b: T32x32, %c: i1) -> (T32x32, T32x32) {{
      %x, %y = scf.if %c -> (T32x32, T32x32) {{ {body} }} else {{ scf.yield %b, %a : T32x32, T32x32 }}
      return %x, %y : T32x32, T32x32 }}""")
    lowered = lower(module, design)
    assert on_host(lowered, "entry block")
    assert all(same(module, ir.parse(lowered.text), [*draws(), np.array(taken)]) for taken in (True, False))


@pytest.mark.parametrize(("change", "reason"), [
    ("doubled", "missing or doubled"), ("missing", "missing or doubled"), ("digest", "copy other elements"),
    ("swapped", "copy other elements"), ("no digest", "one digest"), ("no fields", "one digest"),
    ("no group", "one group"), ("two digests", "one digest"), ("return", "one result each"),
])
def test_a_wrong_mark_stays_on_the_host(design, change, reason):
    module, broken = capture(), capture()
    marks = [op.attributes for op in broken.walk() if REGION in op.attributes]
    makers = [row for row in marks if "outputs" in row[REGION].data]
    first, second = (row[REGION].data["outputs"] for row in makers)
    fields = {"doubled": [{"outputs": first}] * 2, "missing": [{"outputs": second}, {"outputs": second}],
              "swapped": [{"outputs": second}, {"outputs": first}]}
    for row, made in zip(makers, fields.get(change, ({}, {})), strict=True):
        row[REGION] = type(row[REGION])(row[REGION].data | made)
    if change == "two digests":  # Each half of the region has a digest of its own under the one group number.
        marks[0][REGION] = type(marks[0][REGION])(marks[0][REGION].data | {"sha256": StringAttr("0" * 64)})
    elif change == "return":
        broken.body.block.first_op.body.block.last_op.attributes[REGION] = makers[0][REGION]
    for row in marks:
        data = {name: value for name, value in row[REGION].data.items() if name != "sha256"}
        if change == "no group":
            row[REGION] = type(row[REGION])({name: value for name, value in row[REGION].data.items() if name != "group"})
        elif change == "digest":
            row[REGION] = type(row[REGION])(data | {"sha256": StringAttr("0" * 64)})
        elif change == "no digest":
            row[REGION] = type(row[REGION])(data)
        elif change == "no fields":
            row[REGION] = StringAttr("gather")
    lowered = lower(broken, design)
    assert on_host(lowered, reason) and same(module, ir.parse(lowered.text), draws())


# Two tiles that the program makes itself, which the moves then read.
MADE = MOVES.replace("%order =", "%room = tensor.empty() : T32x32\n" + "\n".join(f"""
      %{name} = linalg.generic {POINTWISE} ins(%{tile} : T32x32) outs(%room : T32x32) {{
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          %opposite = arith.negf %code : f8E4M3FN
          linalg.yield %opposite : f8E4M3FN
      }} -> T32x32""" for name, tile in (("first", "a"), ("second", "b"))) + """
      %order =""", 1).replace("ins(%b : T32x32) outs(%order", "ins(%second : T32x32) outs(%order").replace(
          "dim(0) %a,", "dim(0) %first,")


@pytest.mark.parametrize("text", [MOVES, MADE], ids=["arguments", "results"])
def test_a_placed_region_reads_the_tensors_that_its_operations_read_then(design, text):
    """The digest numbers the elements by first use, so two sources that trade places leave it as it is."""
    module = capture(text)
    turned, both = (next(op for op in module.walk() if op.name == name)
                    for name in ("linalg.transpose", "tensor.concat"))
    both.operands[0], turned.operands[0] = turned.operands[0], both.operands[0]
    lowered = lower(module, design)
    assert moved(lowered) and same(module, ir.parse(lowered.text), draws())


def test_a_source_that_is_made_after_the_moves_is_refused(design):
    module = capture(MADE)
    block = module.body.block.first_op.body.block
    late = next(op for op in block.ops if op.results and op.results[0].name_hint == "second")
    late.detach()
    block.insert_op_before(late, block.last_op)
    _, (refusal,) = regions(design, list(block.ops))
    assert "made after the last" in refusal["reason"]


@pytest.mark.parametrize(("change", "error"), [
    ("results", "differs from the moves"), ("digest", "differs from the moves"), ("no digest", "differs from the moves"),
    ("resident", "materialized host boundary"),
])
def test_a_reloaded_call_is_checked_again(design, change, error):
    module = ir.parse(lower(capture(), design).text)
    row, = outlined.dispatches(module)
    placement = row.function.attributes[outlined.PLACEMENT]
    fields = dict(placement.data)
    if change == "results":
        row.block.last_op.operands = row.block.last_op.operands[::-1]
    elif change == "digest":
        fields["sha256"] = StringAttr("0" * 64)
    elif change == "no digest":
        del fields["sha256"]
    else:
        fields["resident"] = type(fields["resident"]).from_list(fields["resident"].elt_type, [0])
    row.function.attributes[outlined.PLACEMENT] = type(placement)(fields)
    with pytest.raises(ValueError, match=error):
        outlined.verify(module, [design])


@pytest.mark.parametrize(("old", "new", "error"), [
    ("constant 0.0", "constant 1.0", "positive zero"), ("constant 0.0", "constant -0.0", "positive zero"),
    ("31 - d1", "32 - d1", "outside its source"), ("%full[32, 0]", "%full[40, 0]", "is not a static move"),
    ("%full[32, 0]", "%full[-1, 0]", "negative or dynamic"),
    ("tensor.splat %zero : T64x32", "tensor.empty() : T64x32", "nothing wrote"),
])
def test_moves_copy_elements_or_write_zeros(old, new, error):
    assert old in MOVES
    with pytest.raises(InterfaceError, match=error):
        trace(parsed(MOVES.replace(old, new)).body.block.first_op.body.block)


def test_a_named_transpose_cannot_hide_arithmetic():
    block = parsed().body.block.first_op.body.block
    turned = next(op for op in block.ops if op.name == "linalg.transpose").regions[0].block
    double = arith.AddfOp(turned.args[0], turned.args[0])
    Rewriter.replace_op(turned.last_op, type(turned.last_op)(double.result))
    turned.insert_op_before(double, turned.last_op)
    with pytest.raises(InterfaceError, match="linalg.transpose is not a static move"):
        trace(block)


def test_every_port_has_the_element_type_of_the_moves():
    block = parsed().body.block.first_op.body.block
    zero = arith.ConstantOp(ir.parse("%z = arith.constant dense<0.0> : tensor<32x32xbf16>").body.block.first_op.value)
    block.insert_op_before(zero, block.last_op)
    block.last_op.operands = [block.last_op.operands[0], zero.result]
    assert zero.result.type == TensorType(bf16, (32, 32))
    with pytest.raises(InterfaceError, match="one element type"):
        trace(block)


def test_the_numbers_of_the_elements_fit_their_digest(monkeypatch):
    monkeypatch.setattr(moves, "np", None)  # Nothing is numbered before the bound is checked.
    text = """func.func @f(%a: tensor<{0}x32xf8E4M3FN>) -> tensor<32x32xf8E4M3FN> {{
        %t = tensor.extract_slice %a[0, 0] [32, 32] [1, 1] : tensor<{0}x32xf8E4M3FN> to tensor<32x32xf8E4M3FN>
        return %t : tensor<32x32xf8E4M3FN> }}"""
    with pytest.raises(InterfaceError, match="four bytes"):
        trace(ir.parse(text.format(1 << 26)).body.block.first_op.body.block)


@pytest.mark.parametrize("port", ["memref<32x32xf8E4M3FN>", "tensor<?x32xf8E4M3FN>", "tensor<32x32xf8E4M3FN, 1 : i32>"])
def test_moves_take_dense_tensors_of_static_shape(monkeypatch, port):
    monkeypatch.setattr(moves, "np", None)
    with pytest.raises(InterfaceError, match="dense tensors of static shape"):
        trace(ir.parse(f"func.func @f(%a: {port}) -> {port} {{ return %a : {port} }}").body.block.first_op.body.block)


def test_one_element_fills_a_tile():
    text = f"""func.func @f(%a: tensor<f8E4M3FN>) -> tensor<32x32xf8E4M3FN> {{
        %room = tensor.empty() : tensor<32x32xf8E4M3FN>
        %tile = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> ()>, {SAME}], iterator_types = ["parallel", "parallel"]}}
            ins(%a : tensor<f8E4M3FN>) outs(%room : tensor<32x32xf8E4M3FN>) {{
          ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
            linalg.yield %code : f8E4M3FN
        }} -> tensor<32x32xf8E4M3FN>
        return %tile : tensor<32x32xf8E4M3FN> }}"""
    tile, = trace(ir.parse(text).body.block.first_op.body.block)
    assert tile.shape == (32, 32) and (tile == 1).all()


def test_a_probe_leaves_the_moves_to_the_backend(design, monkeypatch, tmp_path):
    """No program is drawn for them. A request for them is refused, and a report names each accepted form not drawn."""
    both = "dispatch_elementwise", "dispatch_move"
    manifest = SimpleNamespace(kind="compiler", target=design.name, accepts=("matmul", *both), outlined_dispatches=True, build=None)
    monkeypatch.setattr(probe, "load", lambda repo: manifest)
    monkeypatch.setattr(probe, "resolve", lambda repo: SimpleNamespace(problems=()))
    monkeypatch.setattr(probe, "_compile", lambda repo, manifest, plan, program, *_: probe.Result(program.name, {}, True))
    for count, families, drawn in ((2, None, ["matmul", both[0]]), (1, None, ["matmul"]), (0, None, []), (-1, None, []),
                                   (2, both[:1], [both[0]] * 2)):
        report = probe.probe(tmp_path, count=count, seed=3, design=ATLAS, families=families).to_dict()
        assert [arm["family"] for arm in report["programs"]] == drawn
        assert report["not_drawn"] == [form for form in manifest.accepts if form not in drawn]
    for families in (both, both[1:]):
        with pytest.raises(ValueError, match="no program can be drawn for dispatch_move"):
            probe.probe(tmp_path, count=2, seed=3, design=ATLAS, families=families)
    manifest.accepts = both[1:]
    with pytest.raises(ValueError, match="no program class to draw from"):
        probe.probe(tmp_path, count=2, seed=3, design=ATLAS)


@pytest.mark.parametrize("change", [{"formats": []}, {"formats": ["fp8"]}, {"tile": [4]}, {"tile": [4, 0]},
                                    {"instructions": ["LBU", "LBU"]}, {"instructions": ["COPY"]}, {"engine": "cpu"}])
def test_a_design_declares_complete_move_mappings(design, change):
    row = design.software["move_mappings"]["gather"]
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"gather": row | change}}).validate()
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"relu": row}}).validate()
