"""Right and wrong passes planted in a generated compiler: which ones does ``pass_results`` catch?

The table is a score. It fails when a wrong pass is no longer caught, when a right one raises an alarm, and also when a
check gets better, so that the improvement is recorded here.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from merlin.oot.grading import command_checks, pass_checks, probe
from merlin.oot.grading import run as execution
from merlin.oot.repository import hooks, scaffold
from tests.integration.oot.test_pass_checks_live import DESIGN, _ready

pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")

EDIT = "import re\n\n\ndef run(text):\n    lines = text.splitlines()\n    at = lambda name: next(i for i, l in enumerate(lines) if name in l)\n    {}\n    return '\\n'.join(lines) + '\\n'\n"
COMMANDS = """from dataclasses import replace

from merlin.compiler.schedule.commands.ir import Const, Loop
from merlin.compiler.target.common.loops.scf_commands import map_schedules


def change(s):
    if isinstance(s, Loop):
        return replace(s, body=tuple(c for c in map(change, s.body) if c is not None))
    {}
    return s


def run(text):
    return map_schedules(text, lambda schedule: replace(schedule, body=tuple(map(change, schedule.body))))
"""


def number(value, new, after="module"):
    """Change the first constant ``value`` after the first line with ``after``."""
    return (f"i = next(i for i in range(at({after!r}), len(lines)) if 'value = {value} : i64' in lines[i]); "
            f"lines[i] = lines[i].replace('value = {value} :', 'value = {new} :')")


#: name -> (level, source, verdict, words in the reason)
PASSES = {
    "nothing": ("isa", EDIT.format("pass"), "unused", ""),
    "more fences": ("isa", EDIT.format("i = at('_isa.mvin'); lines.insert(i, lines[at('\"fence\"')])"), "same", ""),
    "a load twice": ("isa", EDIT.format("i = at('_isa.mvin'); lines.insert(i, lines[i])"), "same", ""),
    "proved steps": ("commands", """from merlin.compiler.schedule.commands.primitives import Cursor, unroll
from merlin.compiler.schedule.commands.steps import drop, hoist


def steps(schedule):
    m, n = schedule.body[0], schedule.body[0].body[0]
    inside = m.var, n.var
    return [(unroll, Cursor((*inside, n.body[0].var))), (hoist, Cursor(inside, 0)), (drop, Cursor(inside, 0))]
""", "same", ""),
    "no load": ("isa", EDIT.format("del lines[at('_isa.mvin')]"), "wrong", "storage nothing wrote"),
    "no store": ("isa", EDIT.format("del lines[at('_isa.mvout')]"), "wrong", "no longer written, as MVOUT"),
    "no setting": ("isa", EDIT.format("del lines[at('_isa.config_store')]"), "wrong", "which no CONFIG.store has set"),
    "another address": ("isa", EDIT.format(number(16, 17, "_isa.config_store")), "wrong", "adds lhs["),
    "an empty loop": ("isa", EDIT.format(number(0, 16, "scf.for")), "wrong", "no longer written, as MVOUT"),
    "a shorter loop": ("isa", EDIT.format(number(2, 1, "_isa.config_store")), "wrong", "storage nothing wrote"),
    "another stride": ("isa", EDIT.format(number(17, 18)), "wrong", "adds lhs["),
    "no last fence": ("isa", EDIT.format("del lines[max(i for i, l in enumerate(lines) if '\"fence\"' in l)]"), "wrong", "no fence follows MVOUT"),
    "always added": ("isa", EDIT.format(
        "i = at('_isa.preload'); into = re.search(r', (%\\w+)\\)', lines[i])[1]; lines[i] = lines[i].replace(into + ')', '%added)'); "
        "lines[i:i] = ['%bit = \"arith.constant\"() <{value = 1073741824 : i64}> : () -> i64', "
        "f'%added = \"arith.ori\"({into}, %bit) : (i64, i64) -> i64']"), "wrong", "the first to add to it"),
    "a pair split": ("isa", EDIT.format("i = at('_isa.preload'); lines.insert(i + 1, lines[at('_isa.config_execute')])"), "wrong",
                     "not issued one after the other"),
    "loads dropped": ("commands", COMMANDS.format("if s.instr == 'weight_load':\n        return None"), "unused",
                      "does not hold that much of a matrix"),
    "sums never added": ("commands", COMMANDS.format(
        "if s.instr == 'preload':\n        return replace(s, args=tuple((k, Const(0) if k == 'accumulate' else v) for k, v in s.args))"),
        "unused", "without each step of K exactly once"),
}


def test_every_planted_pass_gets_its_verdict(tmp_path):
    design, tools = command_checks.load("gemmini", DESIGN), execution.Tools.find()
    program = probe.Program("planted", probe.matmul_program(64, 17, 264), {"m": 64, "k": 17, "n": 264})

    def judged(item):
        name, (level, source, *_) = item
        repo = tmp_path / re.sub(r"\W", "-", name)
        scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=DESIGN, input="merlin.placed")
        (repo / "dialect/transforms/passes").mkdir(exist_ok=True)
        (repo / "dialect/transforms/passes/planted.py").write_text(source)
        (repo / "dialect/transforms/pipeline.json").write_text(json.dumps({"schema": hooks.PIPELINE_SCHEMA, "passes": [
            {"name": "planted", "after": level, "module": "planted"}]}))
        pass_checks.check_passes(repo, [program], design, 5, repo / "out", tools=tools)
        outcome, = json.loads((repo / "out/passes.json").read_text())["programs"]["planted"]
        return outcome["status"], outcome["detail"]

    first, *others = PASSES.items()
    with ThreadPoolExecutor(6) as pool:  # the first one alone: it imports what the others need
        found = dict(zip(PASSES, [judged(first), *pool.map(judged, others)]))
    print(json.dumps(found, indent=1))
    assert {name: status for name, (status, _) in found.items()} == {name: row[2] for name, row in PASSES.items()}
    assert not [(name, found[name]) for name, (*_, words) in PASSES.items() if words not in found[name][1]]
