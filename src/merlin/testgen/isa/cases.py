"""The test cases of a design, from its operations alone.

    shape         each index at its smallest size and around one tile, the others at one tile
    limit         an index at its largest size, if that is more than a few tiles: only turned into commands
    values        the value profiles that the formats of a row call for
    option        each instruction field that a use may set, set to 1 or the next power of two that it can have: only turned into
                  commands
    switch        two uses that need different values in the same CSR. A small set covers every change of a register that a
                  use can meet
    no such row   operand formats that the hardware does not have: asking for them has to be refused
    skipped       a format row the generator cannot use, with the reason
    failed        a format row on which the generator stops with an error

``generate`` lists them, ``check_case`` lowers one and checks the commands, and ``device_programs`` turns those with a known
result into programs for a simulator.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import product

import numpy as np

from merlin.contracts.isa.operations import Use, dependencies, format_rows, lower, options, required_registers, select
from merlin.contracts.numerics.data_format import BYTES

from .expected import draw, profiles, results, unknown
from .image import Image, observer
from .program import Program
from .sizes import SHORT, Unsupported, completed, extents, lowers, shapes, short, use, words

# region 1. The cases


@dataclass
class Case:
    group: str
    operation: str
    row: dict
    detail: str
    sizes: dict = field(default_factory=dict)
    turns: int = 1
    options: dict = field(default_factory=dict)
    before: Case | None = None         # the use that a switch comes from

    def formats(self, target):
        return {name: self.row[name] for name in target.operations[self.operation]["operands"]}

    def uses(self, target):
        first = self.before.uses(target) if self.before else []
        return [*first, use(target, self.operation, self.row, self.sizes, options=self.options)]

    def title(self, target):
        return f"{self.operation} {' x '.join(self.formats(target).values())}"

    def label(self, target):
        return f"{self.title(target)}, {self.detail}"


def generate(target, only=None):
    """All cases of a design, or of the operations in ``only``."""
    tiles = []
    for operation in only or target.operations:
        rows = format_rows(target.operations[operation])
        for _, row in rows:
            try:
                yield from _row_cases(target, operation, row, tiles)
            except Exception as error:
                yield Case("failed", operation, row, cause(error))
        yield from _missing_rows(target, operation, [formats for formats, _ in rows])
    yield from _switches(target, tiles)


def cause(error):
    """What to report for an error. Only a ValueError was raised to be read."""
    return str(error) if isinstance(error, ValueError) else f"the generator stops with {type(error).__name__}: {error}"


def _row_cases(target, operation, row, tiles):
    if target.forbidden(operation):
        yield Case("skipped", operation, row, "the design forbids compilers to use it")
        return
    try:
        extent = extents(target, operation, row)
        tile = Case("tile", operation, row, "one tile", {name: e.tile for name, e in extent.items()})
        target.file.configure({}, required_registers(target.isa, *tile.uses(target)))
    except ValueError as reason:
        yield Case("skipped", operation, row, str(reason))
        return
    tiles.append(tile)
    for sizes, label in shapes(target, operation, row, extent):
        yield Case("shape" if short(extent, sizes) else "limit", operation, row, label, sizes)
    if unknown(target, operation, row) is None:
        wide = completed(target.operations[operation], {name: e.tile if e.values else min(SHORT * e.tile, e.maximum)
                                                        for name, e in extent.items()})
        wide = wide if lowers(target, operation, row, wide) else tile.sizes
        shown = _shown(target, tile)
        for profile, turns in (profiles(target, shown[0].operation, shown[0].row, shown[0].sizes) if shown else
                               profiles(target, operation, row, wide)).items():
            yield Case("values", operation, row, profile, wide if profile == "every code" else tile.sizes, turns)
    for option, record in options(target.isa, operation, row).items():
        if record.get("maximum", 1):       # a reserved field only takes 0
            value = next((value for value in (1, 2, 4, 8, 16) if lowers(
                target, operation, row, tile.sizes, {option: value})), 1)
            yield Case("option", operation, row, option, tile.sizes, options={option: value})


@lru_cache(maxsize=None)
def _shown_by(target, operation, number):
    if not target.fetched:
        return None
    try:
        found = observer(target, operation, target.operations[operation]["formats"][number])
    except Unsupported:
        return None
    if found is None:
        return None
    name, row, operand = found
    return Case("tile", name, row, "one tile", {index: e.tile for index, e in extents(target, name, row).items()}), operand


def _shown(target, case):
    """(one tile of the operation that shows the result of a case, the operand that reads it), or None"""
    return _shown_by(target, case.operation, target.operations[case.operation]["formats"].index(case.row))


def _missing_rows(target, operation, rows):
    """A row with another format for one operand. All combinations would be far more, and would show nothing else."""
    if len(rows) == 1 and set(rows[0].values()) == {BYTES}:
        return
    neighbours = {tuple((row | {operand: other}).items()) for row in rows for operand in row for other in target.formats}
    for key in sorted(neighbours):
        if (formats := dict(key)) not in rows:
            yield Case("no such row", operation, formats, "")


def _switches(target, tiles):
    uses = [one for tile in tiles for one in tile.uses(target)]
    needed = [required_registers(target.isa, one) for one in uses]
    left = [lower(target.design, [one], {})[1] for one in uses]
    for second, wanted in enumerate(needed):
        changes = {first: {(name, before[name], value) for name, value in wanted.items()
                           if name in before and before[name] != value} for first, before in enumerate(left)}
        missing = set().union(*changes.values())
        while missing:
            first = max(changes, key=lambda number: len(changes[number] & missing))
            names = sorted(name for name, _, _ in changes[first])
            yield Case("switch", tiles[second].operation, tiles[second].row, f"after {tiles[first].title(target)}: "
                       f"{', '.join(names)}", tiles[second].sizes, before=tiles[first])
            missing -= changes[first]


def check_case(target, case):
    """Lower a case and check its commands. Returns counts, and raises ValueError when something is wrong."""
    if case.group == "no such row":
        try:
            select(target.isa, Use(case.operation, case.row))
        except ValueError:
            return Counter({"unsupported formats refused": 1})
        raise ValueError("the hardware does not have these formats, but they are accepted")
    uses, counts = case.uses(target), Counter({f"{case.group} cases": 1})
    for command in lower(target.design, uses, {})[0]:
        words(target, command)
        counts["commands"] += 1
    if case.group == "switch":
        mixed, live = [], {}       # each use in place of its instructions
        for one in uses:
            setup, live = target.file.configure(live, required_registers(target.isa, one))
            mixed += [*setup, one]
            live = lower(target.design, [one], live)[1]
        between = range(len(mixed) - len(setup) - 1, len(mixed) - 1)
        if not set(between) <= set(dependencies(target.isa, mixed)[-1]):
            raise ValueError("the second use does not depend on every command that prepares it")
    return counts


# endregion

# region 2. Cases with operands and results


@dataclass
class Example:
    """One use with the codes of its operands and results. If no copy brings its result to the host, these are the operands
    and results of ``seen``, another operation that reads this result as its operand ``through``."""
    case: Case
    turn: int
    drawn: dict                # {operand: planes}
    results: dict              # {operand: Result}
    seen: Case | None = None
    through: str = ""

    def label(self, target):
        return self.case.label(target) + (f" ({self.turn})" if self.case.turns > 1 else "")


def example(target, case, rng, turn=0, *, show=False):
    """``show`` takes the operation that shows the result where that is needed."""
    seen, through = show and _shown(target, case) or (case, "")
    drawn = draw(target, seen.operation, seen.row, seen.sizes, rng, case.detail if case.group == "values" else "random", turn)
    return Example(case, turn, drawn, results(target, seen.operation, seen.row, seen.sizes, drawn), seen, through)


def examples(target, case, number, *, show=False):
    """The uses of a case with operands and results, one list for each turn. ``number`` seeds the operands."""
    chain = [case.before, case] if case.before else [case]
    for turn in range(case.turns):
        yield [example(target, one, np.random.default_rng([number, turn]), turn, show=show) for one in chain]


def writer(target):
    """An empty program for the device."""
    return Image(target) if target.fetched else Program(target)


def cannot_run(target, operation, row):
    """Why a format row cannot be checked on a device, or None."""
    if reason := unknown(target, operation, row):
        return reason
    try:
        sizes = {name: e.tile for name, e in extents(target, operation, row).items()}
        writer(target).add(example(target, Case("tile", operation, row, "", sizes), np.random.default_rng(0), show=True))
    except Unsupported as reason:
        return str(reason)
    return None


def device_programs(target, cases, *, megabytes=8):
    """({name: Program}, {operation and formats: why it cannot run}, {case: the error on which the generator stops}). A program
    holds up to ``Program.most`` uses of a group."""
    programs, refused, failed, known = {}, {}, {}, {}

    def runs(case):
        key = case.operation, tuple(case.formats(target).items())
        if key not in known:
            try:
                if reason := cannot_run(target, case.operation, case.row):
                    refused[case.title(target)] = reason
                known[key] = not reason
            except Exception as error:
                failed[case.title(target)], known[key] = cause(error), False
        return known[key]

    current = {}
    for number, case in enumerate(cases):
        if case.group not in ("shape", "values", "switch") or not all(map(runs, filter(None, (case.before, case)))):
            continue
        try:
            for chain in examples(target, case, number, show=True):
                program = current.get(case.group)
                if program is None or len(program.examples) + len(chain) > program.most or (
                        len(program.data) + program.size > megabytes << 20):
                    program = current[case.group] = writer(target)
                    programs[f"{case.group}{sum(name.startswith(case.group) for name in programs)}"] = program
                length = program.length()
                try:
                    for one in chain:
                        program.add(one, spacing=number % 3)
                except Exception:
                    program.cut(length)
                    raise
        except Exception as error:
            failed[case.label(target)] = cause(error)
    return programs, refused, failed


def known_examples(target, cases):
    """The value cases as the description says they end, for a check that needs no device."""
    return [one for number, case in enumerate(cases) if case.group == "values" for chain in examples(target, case, number)
            for one in chain]


def written_examples(program, found):
    """The examples of a program with the elements that the device wrote. ``found`` is what ``Program.compare`` gave."""
    written = [replace(one, results=dict(one.results)) for one in program.examples]
    for region, result in zip(program.regions, found):
        if region.plane == "elements":
            results = written[region.example].results
            results[region.name] = replace(results[region.name], planes={"elements": result["codes"]})
    return [one for one in written if not one.through]

# endregion
