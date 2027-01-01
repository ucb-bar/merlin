"""Calls of one looped tile definition share a run of its body, and each keeps its own operands and result."""

from collections import Counter
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from merlin.common.digest import sha256_text
from merlin.common.placed_ir import PLACEMENT
from merlin.verification import reference
from merlin.verification.tile import evaluator

CHAINS, DEPTH = 70, 3  # more chains than one run takes, each a sum over three tiles


def body(rhs="%b[%col, %k]", amount="%one32", b="tensor<3x4xi32>"):
    """A looped tile: seed + sum over k of a[row, k] * b[col, k], shifted left by ``amount``."""
    column = "affine_map<(d0, d1) -> (d0, d1)>"
    return f"""
      func.func private @tile(%a: tensor<2x4xi32>, %b: {b}, %seed: tensor<2x3xi32>) -> tensor<2x3xi32>
          attributes {{"{PLACEMENT}" = "unit"}} {{
        %out = tensor.empty() : tensor<2x3xi32>
        %r = linalg.generic {{indexing_maps = [{column}, {column}], iterator_types = ["parallel", "parallel"]}}
            ins(%seed : tensor<2x3xi32>) outs(%out : tensor<2x3xi32>) {{
        ^bb0(%s: i32, %unused: i32):
          %row = linalg.index 0 : index
          %col = linalg.index 1 : index
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %end = arith.constant 4 : index
          %one32 = arith.constant 1 : i32
          %sum = scf.for %k = %zero to %end step %one iter_args(%t = %s) -> (i32) {{
            %x = tensor.extract %a[%row, %k] : tensor<2x4xi32>
            %y = tensor.extract {rhs} : {b}
            %p = arith.muli %x, %y : i32
            %n = arith.addi %t, %p : i32
            scf.yield %n : i32
          }}
          %shifted = arith.shli %sum, {amount} : i32
          linalg.yield %shifted : i32
        }} -> tensor<2x3xi32>
        func.return %r : tensor<2x3xi32>
      }}"""


def program(tile=None, chains=CHAINS, b="tensor<3x4xi32>"):
    """Chains one after another, so each call but the first of a chain reads the call right before it."""
    kind, seed = f"(tensor<2x4xi32>, {b}, tensor<2x3xi32>) -> tensor<2x3xi32>", "tensor<2x3xi32>"
    lines = [f"%r{c}k{k} = func.call @tile(%a{c}, %b{k}, {f'%r{c}k{k - 1}' if k else '%seed'}) : {kind}"
             for c in range(chains) for k in range(DEPTH)]
    arguments = [f"%a{c}: tensor<2x4xi32>" for c in range(chains)] + [f"%b{k}: {b}" for k in range(DEPTH)]
    results = ", ".join(f"%r{c}k{DEPTH - 1}" for c in range(chains))
    types = ", ".join([seed] * chains)
    return "builtin.module {" + (tile or body()) + f"""
      func.func @forward({", ".join(arguments)}, %seed: {seed}) -> ({types}) {{
        {chr(10).join(lines)}
        func.return {results} : {types}
      }}
    }}"""


def inputs(chains=CHAINS, b=(3, 4)):
    rng = np.random.default_rng(0)
    shapes = [(2, 4)] * chains + [b] * DEPTH + [(2, 3)]
    return [rng.integers(-1 << 31, 1 << 31, shape, np.int64).astype(np.int32) for shape in shapes]


def run(text, arguments, **options):
    """Every observed result in order, and how many calls shared a run."""
    seen, runs = [], Counter()

    def observe(op, index, values):
        seen.append((op.name, index, [np.asarray(value).tobytes() for value in values]))

    outputs = reference.evaluate(reference.parse(text), arguments, observe=observe, tile_runs=runs, **options)
    return [value.tobytes() for value in outputs], seen, dict(runs)


def shared(text, arguments, **options):
    return run(text, arguments, share_runs=True, **options)


def test_every_call_keeps_its_result_and_its_turn(monkeypatch):
    sizes, real = [], reference._evaluate_tiles
    monkeypatch.setattr(reference, "_evaluate_tiles", lambda f, calls: sizes.append(len(calls)) or real(f, calls))
    outputs, seen, runs = shared(program(), inputs())
    expected = run(program(), inputs())
    assert (outputs, seen) == expected[:2] and len(set(outputs)) == CHAINS
    assert runs == {"shared": CHAINS * DEPTH} and expected[2] == {"alone": CHAINS * DEPTH}
    assert max(sizes) == 64 and sum(sizes) == CHAINS * DEPTH


def test_a_call_waits_for_the_results_it_reads():
    outputs, _seen, runs = shared(program(chains=1), inputs(1))
    assert outputs == run(program(chains=1), inputs(1))[0] and runs == {"alone": DEPTH}


@pytest.mark.parametrize("tile", [0, 31, 63])
def test_a_wrong_word_in_one_tile_of_a_run_fails_the_check(monkeypatch, tile):
    from merlin.compiler import pipeline
    from merlin.compiler.normalize import check as normalize_check

    text, real = program(), reference._evaluate_tiles
    prepared = SimpleNamespace(name="forward", dialects=(), prepared_text=text)
    normalized = SimpleNamespace(bind=lambda arguments: arguments)
    monkeypatch.setattr(normalize_check, "_arguments", lambda *_: inputs())
    before = pipeline._run(text, inputs())
    good = pipeline.check(None, prepared, normalized, text, before=before)
    assert good["ok"] and good["tile_runs"] == {"shared": CHAINS * DEPTH}

    ran = []

    def wrong(function, calls):
        results = real(function, calls)
        if not ran:
            results[tile][0][1, 2] ^= 1
        ran.append(len(calls))
        return results

    monkeypatch.setattr(reference, "_evaluate_tiles", wrong)
    report = pipeline.check(None, prepared, normalized, text, before=before)
    assert ran[0] == 64 and not report["ok"] and report["outputs_bit_exact"].count(False) == 1
    ran.clear()
    _outputs, seen, _runs = shared(text, inputs())
    differ = [index for (name, index, a), (_n, _i, b) in zip(seen, run(text, inputs())[1]) if name == "func.call" and a != b]
    chain = differ[0] // DEPTH
    assert differ == list(range(chain * DEPTH, (chain + 1) * DEPTH))  # the broken call and the calls that read it


@pytest.mark.parametrize("change", ["indexing map", "whole tensor", "scalar argument"])
def test_a_body_that_cannot_share_a_run_runs_alone_and_is_counted(change):
    text, arguments = program(), inputs()
    if change == "indexing map":
        text = text.replace("(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)", "(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)")
        text = text.replace("tensor<2x3xi32>", "tensor<2x2xi32>").replace("tensor<3x4xi32>", "tensor<2x4xi32>")
        arguments = inputs(b=(2, 4))
        arguments[-1] = arguments[-1][:, :2]
    elif change == "whole tensor":
        text = text.replace("%r = linalg.generic", "%copy = arith.addi %seed, %seed : tensor<2x3xi32>\n%r = linalg.generic")
    else:
        text = program(body(rhs="%b[]", b="tensor<i32>"), b="tensor<i32>")
        arguments = inputs(b=())
    outputs, seen, runs = shared(text, arguments)
    assert (outputs, seen) == run(text, arguments)[:2] and runs == {"alone": CHAINS * DEPTH}


def of_words(expression):
    """The tile with ``expression`` over the f32 words of its first operands as its result, and edge words to read."""
    tile = body().replace("%shifted = arith.shli %sum, %one32 : i32", f"""
          %u = tensor.extract %a[%row, %zero] : tensor<2x4xi32>
          %v = tensor.extract %b[%col, %zero] : tensor<3x4xi32>
          %p = arith.bitcast %u : i32 to f32
          %q = arith.bitcast %v : i32 to f32
          %bit = arith.cmpf ogt, %p, %q : f32
          %w = {expression} : f32
          %shifted = arith.bitcast %w : f32 to i32""")
    words = np.array([0x80000000, 0, 0x7F800001, 0x3F800000, 0xFFC00042, 0x7FC00021, 0x7F800000], np.uint32).view(np.int32)
    rng = np.random.default_rng(1)
    return tile, [rng.choice(words, value.shape) for value in inputs()]


@pytest.mark.parametrize(("expression", "way"), [
    ("arith.addf %p, %q", "alone"), ("arith.mulf %p, %q", "alone"), ("arith.maxnumf %p, %q", "alone"),
    ("arith.minnumf %p, %q", "alone"), ("math.round %p", "alone"), ("math.fma %p, %q, %p", "alone"),
    ("arith.select %bit, %p, %q", "shared"),
])
def test_only_operations_with_one_word_in_every_layout_share_a_run(expression, way):
    """NumPy's loop, and with it the sign of a zero and the word of a NaN, depends on the shape of a float operand."""
    tile, arguments = of_words(expression)
    outputs, seen, runs = shared(program(tile), arguments)
    assert (outputs, seen) == run(program(tile), arguments)[:2] and runs == {way: CHAINS * DEPTH}


@pytest.mark.parametrize(("predicate", "compare"), [
    ("ult", np.less), ("ule", np.less_equal), ("ugt", np.greater), ("uge", np.greater_equal)])
def test_an_unsigned_comparison_gives_the_right_word_in_shared_and_plain_runs(predicate, compare):
    tile = body().replace("%shifted = arith.shli %sum, %one32 : i32", f"""
          %u = tensor.extract %a[%row, %zero] : tensor<2x4xi32>
          %v = tensor.extract %b[%col, %zero] : tensor<3x4xi32>
          %bit = arith.cmpi {predicate}, %u, %v : i32
          %shifted = arith.extsi %bit : i1 to i32""")
    arguments = inputs()
    arguments[0][0, 0] = arguments[CHAINS + DEPTH - 1][0, 0]  # one equal pair
    outputs, seen, runs = shared(program(tile), arguments)
    assert (outputs, seen) == run(program(tile), arguments)[:2] and runs == {"shared": CHAINS * DEPTH}
    column = arguments[CHAINS + DEPTH - 1][:, 0].view(np.uint32)
    for a, output in zip(arguments[:CHAINS], outputs, strict=True):
        expected = -compare(a[:, :1].view(np.uint32), column).astype(np.int32)
        assert np.array_equal(np.frombuffer(output, np.int32).reshape(2, 3), expected)


def test_calls_with_operands_of_different_dynamic_shapes_run_alone():
    text = program(chains=2).replace("tensor<2x4xi32>", "tensor<2x?xi32>")
    arguments = inputs(2)
    arguments[1] = np.pad(arguments[1], ((0, 0), (0, 1)))
    outputs, seen, runs = shared(text, arguments)
    assert (outputs, seen) == run(text, arguments)[:2] and runs == {"alone": 2 * DEPTH}


def supplied(op, _env):
    """Another result than its body gives, for the first call of chain 5, which would join a run before its turn."""
    return [np.full((2, 3), 7, np.int32)] if op.name == "func.call" and op.results[0].name_hint == "r5k0" else None


def inside(op, _env):
    """Another result than the operation in the body of each call gives."""
    return [np.full((2, 3), 7, np.int32)] if op.name == "linalg.generic" else None


class Override(partial):
    """A pipeline evaluator in every field, which answers one call by itself."""

    def __call__(self, op, env):
        return supplied(op, env) or super().__call__(op, env)


@pytest.mark.parametrize(("evaluate_bound", "calls"), [
    (supplied, CHAINS * DEPTH - 1), (inside, CHAINS * DEPTH),
    (Override(evaluator([]).func, *evaluator([]).args), CHAINS * DEPTH - 1),
])
def test_an_evaluator_that_can_answer_a_call_or_its_body_shares_no_run(monkeypatch, evaluate_bound, calls):
    from merlin.compiler import pipeline
    from merlin.verification import numerical

    text, arguments = program(), inputs()
    expected = run(text, arguments, evaluate_bound=evaluate_bound)
    assert expected[2] == {"alone": calls} and expected[0][5] != run(text, arguments)[0][5]
    golden = SimpleNamespace(arguments=arguments, goldens=[np.frombuffer(value, np.int32).reshape(2, 3) for value in expected[0]])
    monkeypatch.setattr(numerical, "load_program", lambda *_, **__: golden)
    prepared = SimpleNamespace(name="forward", dialects=(), prepared_text=text, prepared_sha256=sha256_text(text))
    normalized = SimpleNamespace(bind=lambda arguments: arguments)
    report = pipeline.check(None, prepared, normalized, text, evaluate_bound=evaluate_bound)
    assert report["ok"] and "tile_runs" not in report
    golden.goldens = [np.frombuffer(value, np.int32).reshape(2, 3) for value in run(text, arguments)[0]]
    report = pipeline.check(None, prepared, normalized, text, evaluate_bound=evaluator([]))
    assert report["ok"] and report["tile_runs"] == {"shared": CHAINS * DEPTH}


@pytest.mark.parametrize("change", [
    ("%y = tensor.extract %b[%col, %k]", "%at = arith.andi %x, %one32 : i32\n%i = arith.index_cast %at : i32 to index\n"
                                         "%y = tensor.extract %b[%i, %k]"),
    ("%row = linalg.index 0 : index", "%bit = arith.constant 1 : i32\n%at = arith.andi %s, %bit : i32\n"
                                      "%row = arith.index_cast %at : i32 to index"),
], ids=["another operand", "the seed"])
def test_a_body_that_looks_up_an_index_from_data_runs_alone(change):
    text = program().replace(*change)
    outputs, seen, runs = shared(text, inputs())
    assert (outputs, seen) == run(text, inputs())[:2] and runs == {"alone": CHAINS * DEPTH}


def test_an_error_in_one_tile_of_a_run_names_its_call():
    text = program(body(amount="%x")).replace("%shifted =", "%x = tensor.extract %a[%row, %zero] : tensor<2x4xi32>\n%shifted =")
    text = text.replace("%x = tensor.extract %a[%row, %k]", "%w = tensor.extract %a[%row, %k]").replace("muli %x", "muli %w")
    arguments = [np.abs(value) % 7 for value in inputs()]
    assert shared(text, arguments)[2] == {"shared": CHAINS * DEPTH}
    arguments[40][1, 0] = 32  # a shift by the width of the type is poison
    for form in (run, shared):
        with pytest.raises(reference.ReferenceError, match=rf"op {40 * DEPTH} \(func.call.*shli by an amount"):
            form(text, arguments)


def test_a_replaced_result_reaches_its_readers():
    def substitute(op, index, results, _env):
        return [results[0] + 1] if op.name == "func.call" and index == 1 else None

    outputs, _seen, runs = shared(program(), inputs(), substitute=substitute)
    expected = run(program(), inputs())[0]
    assert runs == {"alone": CHAINS * DEPTH} and [a != b for a, b in zip(outputs, expected)] == [True] + [False] * (CHAINS - 1)
