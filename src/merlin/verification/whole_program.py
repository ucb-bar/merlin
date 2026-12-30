"""Does a compiled program compute what its source says, for every input?

The source program and the binary, with the accelerator commands that it issues, run on names instead of numbers
(:mod:`.source_program`, :mod:`.binary`). Both are recorded in one graph (:mod:`.terms`), and the Lean program in
``whole_program.lean`` decides whether each output is the same in both. ``whole_program_proof.lean`` proves that its yes
is right. It does not matter who wrote the compiler or how it works, and a new target only needs its spec.

Large programs compute most of their outputs in the same way, so :mod:`.rows` follows whole rows and gives the judge one
output of each kind. Where that does not fit, :func:`each` follows every number.

``proved``     every output is equal for every input
``wrong``      an input gives another output, or the program breaks a rule of the hardware
``undecided``  neither could be shown
"""

import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from merlin.common.paths import build_dir
from merlin.runtime.abi import signature
from merlin.verification import binary, proofs, reference, rows
from merlin.verification.command_stream import Abstained, Refuted
from merlin.verification.one_variable import Functions
from merlin.verification.source_program import Source, bits
from merlin.verification.terms import Graph, Term, draw

TRIES = 400  # random inputs to try when there is no proof
MANY = 1 << 21  # numbers to follow one by one, at most: some minutes and 6 GB
OPEN = "all differences found are for floats that do not fit the integer they are converted to, where MLIR leaves the result open"


@dataclass(frozen=True)
class Pair:
    """An output element in the binary and in the source."""

    found: object
    wanted: object
    bits: int
    name: str


@dataclass(frozen=True)
class Verdict:
    status: str  # "proved", "wrong" or "undecided"
    detail: str


def verify(source, elf, design, own=(), functions=None):
    """Compare ``forward`` in the MLIR text ``source`` and in the executable ``elf``, on hardware that ``design`` describes.

    ``own`` are the places of the function's own static data (:func:`.binary.own_data`)."""
    if not proofs.installed():
        return Verdict("undecided", "Lean is not installed; see https://lean-lang.org/install")
    parameters = signature(source)
    if other := {p.element for p in parameters} - {"i8", "i16", "i32", "i64", "f32"}:
        return Verdict("undecided", f"no rule for arguments or results of {', '.join(sorted(other))}")
    try:
        module, elf = reference.parse(source), binary.Elf(elf, own)
        by_rows = rows.Tensors(module, elements(parameters))
        try:
            graph, found, defined = rows.pairs(by_rows, elf, design, parameters, arguments(by_rows.graph, parameters))
        except Abstained as error:
            if by_rows.work > MANY:
                raise Abstained(f"{error}. There are too many numbers to follow each one") from None
            graph, found, defined = each(module, elf, design, parameters)
    except Refuted as error:
        return Verdict("wrong", str(error))
    except Abstained as error:
        return Verdict("undecided", str(error))
    size = lambda n: bits(parameters[n].element)  # noqa: E731
    pairs = [Pair(graph.wrap(size(n), mine), want, size(n), f"{parameters[n].name}[{i}]") for n, i, mine, want in found]
    if not pairs:
        return Verdict("undecided", "the program has no output")
    functions = functions or Functions(Path(build_dir()) / "functions.jsonl")
    count, shown = judge(graph, pairs, functions)
    if count < len(pairs):
        found, left_open = counterexample(graph, pairs, pairs[count], defined)
        if found:
            return Verdict("wrong", found)
        count, shown = judge(graph, pairs, functions, far=True)
    if count == len(pairs):
        total = sum(p.size for p in parameters if p.output)
        return Verdict("proved", f"all {total} output elements are the same for every input" + (f", of {count} kinds" if count < total else ""))
    why = doubt(graph, pairs[count])
    why = f"it depends on {why}" if why else OPEN if left_open else f"the difference is {shown}"
    return Verdict("undecided", f"{pairs[count].name} is not shown to be the same: {why}")


def kind(p):
    return "float" if p.element[0] == "f" else "integer"


def elements(parameters):
    """The input elements by name, for :mod:`.rows`."""
    return rows.Elements([(bits(p.element), p.size, kind(p)) for p in parameters if not p.output])


def arguments(graph, parameters):
    """What :func:`.binary.runs` needs to know about them. An element of an input is named by which input of the source it is, and its position."""
    given = [n for n, p in enumerate(parameters) if not p.output]
    value = lambda n, p: lambda i: graph.input(bits(p.element), (given.index(n), i, kind(p)))  # noqa: E731
    return [(p.name, bits(p.element) // 8, p.size, None if p.output else value(n, p)) for n, p in enumerate(parameters)]


def each(module, elf, design, parameters):
    """Every output element, as :func:`.rows.pairs` gives one of each kind."""
    graph = Graph()
    meaning = Source(module, graph)
    _, results = meaning.run()
    outputs = [(n, bits(p.element) // 8) for n, p in enumerate(parameters) if p.output]
    return graph, list(dict.fromkeys(
        (n, i, host.result(n, i, size), want) for host in binary.runs(elf, design, arguments(graph, parameters), graph)
        for (n, size), values in zip(outputs, results, strict=True) for i, want in enumerate(values.ravel()))), meaning.defined


def doubt(graph, pair):
    """Why an output depends on something that is not described, or None."""
    return next(filter(None, (graph.doubt(side) for side in (pair.found, pair.wanted) if isinstance(side, Term))), None)


def counterexample(graph, pairs, suspect, defined):
    """Look for inputs on which an output differs, most of the time for the ``suspect``: a sentence, or None. An input
    does not count if a conversion of the source is not ``defined`` for it: any answer is right then. The second result
    says whether there was one."""
    left_open = False
    known = sorted({s * n for _, args in graph.nodes for n in args if type(n) is int and abs(n) < 1 << 31 for s in (1, -1)})
    for seed in range(TRIES):
        some, finite = pairs if seed < 4 else [suspect], seed < TRIES // 2
        given = draw(seed, finite, known)
        numbers = iter(graph.numbers(given, [side for p in some for side in (p.found, p.wanted)]))
        for p, found, wanted in zip(some, numbers, numbers):
            if (found - wanted) % (1 << p.bits) and not doubt(graph, p):
                if all(graph.numbers(given, [defined[at] for at in graph.under([p.wanted]) if at in defined])):
                    return (f"{p.name} is {found % (1 << p.bits):#x} instead of {wanted % (1 << p.bits):#x} on some inputs"
                            + ("" if finite else ", of which one is infinite or not a number")), False
                left_open = True
    return None, left_open


def judge(graph, pairs, functions=None, far=False):
    """How many of the pairs, from the first on, Lean proves equal, and the difference of the next."""
    with tempfile.NamedTemporaryFile("w", suffix=".program") as file:
        file.writelines(line + "\n" for line in program(graph, pairs, functions, far))
        file.flush()
        done = subprocess.run([proofs.program("judge"), file.name], capture_output=True, text=True)
    answer, _, shown = done.stdout.partition("\n")
    if done.returncode not in (0, 1) or done.stderr:
        raise RuntimeError(f"the judge failed: {done.stderr[:500]}")
    return int(answer.split()[1]), shown.strip()[:300]


def program(graph, pairs, functions=None, far=False):
    """The lines that ``proofs/judge.lean`` reads."""
    outputs = [side for p in pairs for side in (p.found, p.wanted)]
    needed = graph.under(outputs)
    place = {node: i for i, node in enumerate(needed)}
    show = lambda a: f"#{place[a.at]}" if isinstance(a, Term) else str(a)  # noqa: E731
    uses, found = functions.cut(graph, outputs, far) if functions else ({}, [])
    # A nonlinear summary is opaque to Lean. The same formula tried on
    # different domains gets different IDs. Keep unmatched formulas visible
    # so the judge can instead compare their arithmetic after normalization.
    matches = Counter(name for _, _, _, _, name in found)
    shared = {i for i, (_, _, _, seen, name) in enumerate(found)
              if seen.line is not None or matches[name] > 1}
    for text, low, high, seen, name in found:
        same = f"{seen.line[0]} {seen.line[1]}" if seen.line else f"fn {name}"
        yield f"fn {low} {high} {seen.least} {seen.most} {same}"
        yield from text.split("\n")
        yield "end"
    for node in needed:
        op, args = graph.nodes[node]
        if node in uses and uses[node][0] in shared:
            function, leaf, body = uses[node]
            yield " ".join(map(str, ("use", function, place[leaf], *(place[n] for n in body))))
        yield f"input {args[0]} {node}" if op == "input" else " ".join([op, *map(show, args)])
    for p in pairs:
        yield f"same {p.bits} {show(p.found)} {show(p.wanted)}"
