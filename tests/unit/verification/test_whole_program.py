"""The parts of the whole-program check that need no compiler: the source's meaning, the judge's reading of each
operation, and the functions of one number."""

import random

import numpy as np
import pytest

from merlin.oot.grading import families, probe
from merlin.verification import one_variable, proofs, reference
from merlin.verification.one_variable import Functions, bounds
from merlin.verification.source_program import Source
from merlin.verification.terms import MEANING, Graph, Term, binary32, draw
from merlin.verification.whole_program import Pair, judge, program

lean = pytest.mark.skipif(not proofs.installed(), reason="Lean is not installed")

COMPARISONS = """module {{ func.func @forward(%a: tensor<9x{t}>, %b: tensor<9x{t}>) -> tensor<9xi32> {{
  %e = tensor.empty() : tensor<9xi32>
  %r = linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]}} ins(%a, %b : tensor<9x{t}>, tensor<9x{t}>) outs(%e : tensor<9xi32>) {{
  ^bb0(%x: {t}, %y: {t}, %o: i32):
    %c = {op} {name}, %x, %y : {t}
    %w = arith.extui %c : i1 to i32
    linalg.yield %w : i32
  }} -> tensor<9xi32>
  func.return %r : tensor<9xi32>
}} }}"""
ORDER = {"arith.cmpi": ("i8", "eq ne slt sle sgt sge ult ule ugt uge"),
         "arith.cmpf": ("f32", "oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno")}


def arguments(source, inputs):
    """The numbers that ``draw`` gives the arguments of a program, as arrays."""
    found = []
    for n, (kind, shape) in enumerate(source):
        size, sort = int(kind[1:]), "float" if kind[0] == "f" else "integer"
        values = np.array([inputs(size, (n, i, sort)) for i in range(int(np.prod(shape)))], np.int64)
        found.append(values.astype(np.int32).view(np.float32).reshape(shape) if sort == "float" else values.astype(kind.replace("i", "int")).reshape(shape))
    return found


TEXTS = {
    "matmul": probe.matmul_program(3, 4, 2),
    "chain": probe.matmul_chain_program(3, 4, 2),
    "conv": families.FAMILIES["conv"].program(dict(c=2, f=3, kernel=3, stride=2, h=5, w=6)),
    "residual": families.FAMILIES["residual"].program(dict(cm=3, f=2, ho=2, wo=3, shortcut="identity")),
    **{f"{op} {name}": COMPARISONS.format(op=op, name=name, t=t) for op, (t, names) in ORDER.items() for name in names.split()},
}


@pytest.mark.parametrize("name", TEXTS)
def test_the_source_means_what_the_reference_interpreter_computes(name):
    module, graph = reference.parse(TEXTS[name]), Graph()
    given, results = Source(module, graph).run()
    for seed in range(6):
        inputs = draw(seed)
        expected = reference.evaluate(module, arguments(given, inputs))
        for terms, want in zip(results, expected, strict=True):
            found = graph.numbers(inputs, list(terms.ravel()))
            assert found == [int(v) for v in (want.view(np.int32) if want.dtype == np.float32 else want).ravel()]


@lean
def test_the_judge_reads_every_operation_as_python_does(monkeypatch):
    """On known numbers, the judge proves what Python computes and nothing else."""
    rng, pairs, graph = random.Random(5), [], Graph()
    number = lambda: rng.choice((0, 1, -1, 127, -128, 255, rng.randint(-300, 300), rng.randint(-2**40, 2**40)))  # noqa: E731
    monkeypatch.setattr(Graph, "make", lambda self, op, *args: self.nodes.append((op, args)) or Term(len(self.nodes) - 1))
    for op in ("add", "mul", "wrap", "low", "shr", "max", "min", "lt", "eq", "ite"):
        for _ in range(6):
            args = {"wrap": lambda: (rng.choice((8, 32)), number()), "low": lambda: (rng.choice((8, 32)), number()),
                    "shr": lambda: (rng.choice((1, 8)), number()), "ite": lambda: (rng.randint(0, 1), number(), number())}.get(op, lambda: (number(), number()))()
            pairs.append(Pair(graph.make(op, *args), int(MEANING[op](*args)), 64, f"{op}{args}"))
    functions = Functions()
    assert judge(graph, pairs, functions) == (len(pairs), "")
    for p in pairs:
        assert judge(graph, [Pair(p.found, p.wanted + 1, 64, p.name)], functions)[0] == 0, p.name


class Quick(Functions):
    """Leaves out the functions of more than 2**24 numbers, which take seconds."""

    def tried(self, text, low, high, steps):
        return super().tried(text, low, high, steps) if high - low < one_variable.SMALL else None


@lean
def test_what_the_judge_proves_and_what_it_leaves():
    g = Graph()
    x, y, f = g.input(8, "x"), g.input(8, "y"), g.input(32, "f")
    clip = g.max(g.min(g.add(x, y), 100), -100)
    by_hand = g.ite(g.lt(100, g.add(y, x)), 100, g.ite(g.lt(g.add(x, y), -100), -100, g.add(y, x)))
    one = binary32(1.0)
    same = [(g.mul(g.add(x, y), g.add(x, y)), g.add(g.add(g.mul(x, x), g.mul(2, g.mul(x, y))), g.mul(y, y))),  # algebra
            (g.wrap(8, g.add(g.low(8, x), y)), g.wrap(8, g.add(x, y))),  # bits that a later step drops
            (clip, by_hand),  # two ways to clip, tried on every sum
            (g.call("add", f, one), g.call("add", one, f))]  # a float operation in either order
    other = [(g.add(x, y), g.add(x, x)), (g.wrap(8, g.add(x, y)), g.add(x, y)), (clip, g.max(g.min(g.add(x, y), 101), -100)),
             (g.call("add", g.call("add", f, x), y), g.call("add", f, g.call("add", x, y))),  # floats do not reassociate
             (g.unknown("a"), g.unknown("a"))]
    pairs = [Pair(a, b, 32, "") for a, b in same]
    assert judge(g, pairs, Quick())[0] == len(pairs)
    for a, b in other:
        assert judge(g, [Pair(a, b, 32, "")], Quick())[0] == 0


@lean
def test_the_judge_checks_every_claim_about_a_function(monkeypatch):
    """Which part of the graph is a function, and of what, comes from Python: the judge must not take its word."""
    g = Graph()
    x = g.add(g.input(8, "x"), 3)
    pair = Pair(g.and_(x, 5), g.or_(g.and_(x, 1), g.and_(x, 4)), 32, "")
    honest = list(program(g, [pair], Functions()))

    def judged(change):
        lines, inside = [], False
        for line in honest:
            words = line.split()
            inside = words[0] == "fn" or inside and words[0] != "end"
            lines.append(change(words, inside))
        monkeypatch.setattr("merlin.verification.whole_program.program", lambda *_: [" ".join(words) for words in lines if words])
        return judge(g, [pair], Functions())[0]

    assert judged(lambda words, inside: words) == 1
    assert judged(lambda words, inside: [] if words[0] == "use" else words) == 0  # so the proof needs the functions
    assert judged(lambda words, inside: [w.replace("5", "4") for w in words] if inside and words[0] == "and" else words) == 0  # not what the graph has
    assert judged(lambda words, inside: ["fn", "0", "5", *words[3:]] if words[0] == "fn" else words) == 0  # tried on too few numbers
    assert judged(lambda words, inside: [*words[:2], "1", *words[3:]] if words[0] == "use" else words) == 0  # of another number


def test_functions_are_evaluated_exactly_even_when_steps_need_more_than_64_bits():
    rng, compared = random.Random(1), 0
    big = [1, -1, 7, 255, 1 << 31, 1 << 33, (1 << 63) - 1, -(1 << 63), 1 << 62]
    for _ in range(1500):
        g = Graph()
        x = g.input(8, "x")
        pool = [x]
        for _ in range(rng.randint(3, 12)):
            a, b, c = (rng.choice(pool[-4:]) if rng.random() < 0.75 else rng.choice(big) for _ in range(3))
            op = rng.choice(("add", "mul", "wrap", "low", "low", "shr", "max", "min", "lt", "eq", "ite", "and", "or", "xor"))
            args = (rng.choice((8, 31, 32, 33, 64)), a) if op in ("wrap", "low") else (rng.choice((1, 31, 33)), a) if op == "shr" else (a, b)
            pool.append(g.make("ite", g.make("lt", b, c), a, b) if op == "ite" else g.make(op, *args))
        out = pool[-1]
        if not isinstance(out, Term) or out is x:
            continue
        tried = {}
        Functions()._cut(g, [out], True, lambda text, low, high, steps: tried.setdefault(text, steps) and None)
        limits, body = bounds(g), Functions.body(g.nodes, x.at, out.at)
        for text, steps in tried.items():
            if len(steps) != len(body):
                continue
            found = one_variable.evaluate(steps, -128, 128)
            want = [g.numbers(lambda bits, name, v=v: v, [out])[0] for v in range(-128, 128)]
            assert (found.least, found.most) == (min(want), max(want)) and limits[out.at][0] <= found.least
            compared += 1
    assert compared > 300


def test_a_stored_result_holds_for_the_whole_range_it_is_stored_for():
    """Both sums below are stored for [-256, 255]. Only the difference can be 255, where the wrap to 16 bits matters."""
    g, functions = Graph(), Functions()
    a, b = g.input(8, "a"), g.input(8, "b")
    for leaf, most in ((g.add(a, b), 254), (g.sub(a, b), 255)):
        out = g.shr(7, g.wrap(16, g.add(g.mul(128, leaf), 128)))
        found = functions.cut(g, [out], far=True)[1]
        assert bounds(g)[leaf.at][1] == most and [(f[1], f[2], f[3].least) for f in found] == [(-256, 255, -256)]


def test_two_placed_calls_bind_arguments_and_multiple_results_locally():
    from merlin.verification.command_stream import Abstained

    text = """module {
      func.func @forward(%a: tensor<2xi8>, %b: tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>) {
        %x, %y = func.call @swap(%a, %b) : (tensor<2xi8>, tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>)
        %u, %v = func.call @swap(%x, %y) : (tensor<2xi8>, tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>)
        func.return %u, %v : tensor<2xi8>, tensor<2xi8>
      }
      func.func private @swap(%a: tensor<2xi8>, %b: tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>)
          attributes {merlin.placement = {}} {
        func.return %b, %a : tensor<2xi8>, tensor<2xi8>
      }
    }"""
    module = reference.parse(text)
    module.verify()
    graph = Graph()
    given, results = Source(module, graph).run()
    inputs = draw(3)
    expected = reference.evaluate(module, arguments(given, inputs))
    for terms, want in zip(results, expected, strict=True):
        assert graph.numbers(inputs, list(terms)) == want.tolist()
    with pytest.raises(Abstained, match="unsupported source call"):
        Source(reference.parse(text.replace("merlin.placement", "other")), Graph()).run()
    bad_return = text.replace("func.return %b, %a : tensor<2xi8>, tensor<2xi8>", "func.return %b : tensor<2xi8>")
    with pytest.raises(Abstained, match="invalid dispatch signature"):
        Source(reference.parse(bad_return), Graph()).run()
    recursive = text.replace("func.return %b, %a", """
        %p, %q = func.call @swap(%a, %b) : (tensor<2xi8>, tensor<2xi8>) -> (tensor<2xi8>, tensor<2xi8>)
        func.return %p, %q""")
    with pytest.raises(Abstained, match="unsupported source call"):
        Source(reference.parse(recursive), Graph()).run()


@lean
@pytest.mark.parametrize("width", [8, 16, 32])
def test_packed_word_preserves_all_signed_lanes(width):
    g = Graph()
    lanes = [g.input(width, f"lane{i}") for i in range(64 // width)]
    low, high = 0, 0
    for i, lane in enumerate(lanes):
        term = g.mul(1 << (width * i), g.low(width, lane))
        if i * width < 32:
            low = g.add(low, term)
        else:
            high = g.add(high, term)
    for a, b in [(low, high), (high, low)]:
        word = g.or_(a, b)
        pairs = [Pair(g.wrap(width, g.shr(width * i, word)), lane, width, str(i))
                 for i, lane in enumerate(lanes)]
        assert judge(g, pairs)[0] == len(pairs)
        swapped = Pair(pairs[-1].found, lanes[0], width, "wrong lane")
        assert judge(g, [swapped])[0] == 0
    collision = g.or_(low, g.low(width, lanes[-1]))
    assert judge(g, [Pair(collision, g.add(low, g.low(width, lanes[-1])), 64, "overlap")])[0] == 0


@lean
def test_equivalent_sums_with_different_bounds_before_float_conversion():
    g = Graph()
    a, b = g.input(8, "a"), g.input(8, "b")
    total = g.add(a, b)
    wider = g.add(total, g.sub(a, a))

    def scaled(value):
        return g.call("mul", g.call("from", value), binary32(0.125))

    left, right = scaled(total), scaled(wider)
    _, summaries = Functions().cut(g, [left, right])
    assert len({(lo, hi) for _, lo, hi, _, _ in summaries}) == 2
    assert judge(g, [Pair(left, right, 32, "same sum")], Functions())[0] == 1
    wrong = scaled(g.add(total, g.sub(a, b)))
    assert judge(g, [Pair(left, wrong, 32, "changed sum")], Functions())[0] == 0


def test_binary_rounding_mode_must_preserve_the_entry_contract():
    from types import SimpleNamespace

    from merlin.contracts.isa.host import HostMachine
    from merlin.tools.cca.riscv import decode
    from merlin.verification.binary import Host
    from merlin.verification.command_stream import Abstained

    host = Host(None, SimpleNamespace(software={}), Graph(), None, device=lambda *_: None)
    for rd in (0, 10):
        host.do_csr(decode(0x00205073 | (rd << 7), host.machine), 0)
        assert host.x[rd] == 0

    for word in (0x0020D073, 0x00305073, 0x00201073):  # RTZ, whole fcsr, register source
        with pytest.raises(Abstained, match="control register"):
            host.do_csr(decode(word, host.machine), 0)

    host.machine = HostMachine(extensions="imac")
    with pytest.raises(Abstained, match="control register"):
        host.do_csr(decode(0x00205073, host.machine), 0)
