"""No checker knows a target: with every name in a design's spec changed, each one says the same as before."""

import ast
import copy
import json
import re
from pathlib import Path

import pytest

from merlin.compiler.lower.checks import check_same_commands, check_schedules
from merlin.compiler.lower.device_commands import select
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.dense import passes
from merlin.compiler.target.systolic.dense.products import plan
from merlin.contracts import load_design
from merlin.oot.grading import command_checks, dispatch_commands
from merlin.oot.grading.pass_checks import stream
from merlin.oot.grading.rtlchecks import Trace
from merlin.verification.command_stream import Abstained, Refuted, check_matmul
from merlin.verification.same_results import check_same_results
from tests.assertions import product_tensors

ROOT = Path(__file__).resolve().parents[3]
DESIGN = load_design(ROOT / "examples/designs/gemmini/spec")
TRACES = sorted((ROOT / "tests/unit/oot/data/rtlchecks").glob("*.json"))


def renamed(design):
    """The design under other names, and how to read the new names as the old ones."""
    old = {}
    def new(name):  # noqa: E306
        old.setdefault(name, f"x{len(old)}x")
        return old[name]

    isa, software, numerics = map(copy.deepcopy, (design.isa, design.software, design.numerics))
    for row in isa["instructions"]:
        new(row["id"])
        for form in row.get("payloads", ()):
            new(form["name"])
            for register in form["registers"]:
                for field in register["fields"]:
                    new(field["name"])
    for name in (*software["memories"], *isa["state"], *software["mappings"], *software["transfers"], *numerics["formats"]):
        new(name)

    def walk(node, inside=None):
        """Every value that is a name. Merlin's own words (`move`, `matmul`, `load` as a direction) stay."""
        if isinstance(node, dict):
            names = inside in ("memories", "state", "mappings", "transfers", "formats", "readout_bindings", "controllers", "resets")
            return {rename(k) if names else k: value if k in ("op", "operation", "role", "access", "register", "effect", "unordered")
                    else walk(value, k) for k, value in node.items()}
        if isinstance(node, list):
            return [walk(value, inside) for value in node]
        return rename(node) if isinstance(node, str) else node

    def rename(text):
        """A name, or every name in an expression such as `not (a and b)`. Prose is not an expression and stays."""
        if text in old:
            return old[text]
        try:
            ast.parse(text, mode="eval")
        except SyntaxError:
            return text
        return re.sub(r"[A-Za-z_]\w*", lambda found: old.get(found[0], found[0]), text)

    other = copy.copy(design)
    object.__setattr__(other, "isa", walk(isa))
    object.__setattr__(other, "software", walk(software))
    object.__setattr__(other, "numerics", walk(numerics))
    names = {value: key for key, value in old.items()}
    return other, old, lambda text: re.sub(r"x\d+x", lambda found: names[found[0]], str(text))


OTHER, NEW, back = renamed(DESIGN)


def verdict(judge, *arguments):
    try:
        return back(judge(*arguments))
    except (Refuted, Abstained, ValueError) as error:
        return f"{type(error).__name__}: {back(error)}"


def test_no_old_name_is_left():
    assert len(NEW) > 150 and OTHER.isa != DESIGN.isa
    used = {row["id"] for row in OTHER.isa["instructions"]} | set(OTHER.software["memories"]) | set(OTHER.software["mappings"])
    assert not used & set(NEW)


@pytest.mark.parametrize("path", TRACES, ids=lambda path: path.stem)
def test_a_program_gets_the_same_verdicts(path):
    trace = Trace.from_json(json.loads(path.read_text()))
    issued = [i for i, event in enumerate(trace.events) if event["op"] == "rocc"]
    arguments = [p["address"] for p in (*(p for p in trace.params if not p["output"]), *(p for p in trace.params if p["output"]))]
    port = lambda p: {"element": p["element"], "shape": p["shape"]}  # noqa: E731
    row = {"inputs": [port(p) for p in trace.params if not p["output"]], "outputs": [port(p) for p in trace.params if p["output"]]}
    contract = {"mapping": "matmul", "window": None, "retained_port": None, "readouts": [{"scale": None, "relu": False}]}

    def judge(design, events):
        changed = copy.copy(trace)
        changed.events = events
        called = [(e["pc"], None, 0, 0) if e["op"] == "fence" else (e["pc"], e["insn"], e["rs1"], e["rs2"])
                  for e in events if e["op"] in ("rocc", "fence")]
        mapping = NEW["matmul"] if design is OTHER else "matmul"
        return [
            *map(back, (*command_checks.screen(design, changed), command_checks.transfer_limits(design, changed))),
            verdict(lambda: check_matmul(design, stream(design, events), **product_tensors(trace.params))),
            verdict(dispatch_commands.verify, design, row, {**contract, "mapping": mapping}, arguments, called),
            verdict(check_same_results, design, *((list(stream(design, [e for e in some if e["op"] in ("rocc", "fence")])), trace.params)
                                                  for some in (trace.events, events))),
        ]

    for lost in (None, *issued[4:12]):
        events = [event for i, event in enumerate(trace.events) if i != lost]
        assert judge(OTHER, events) == judge(DESIGN, events)


def test_a_schedule_gets_the_same_verdicts_and_commands():
    text = print_schedules({"p": plan((64, 64, 512), DESIGN)})
    assert text == print_schedules({"p": plan((64, 64, 512), OTHER)})
    for after in (text, passes.reuse_operands(text, DESIGN), passes.widen_loads(text, DESIGN), text.replace('instruction = "store"', 'instruction = "erase"')):
        assert verdict(check_schedules, text, after, OTHER) == verdict(check_schedules, text, after, DESIGN)
        old, new = (read_schedules(t)["p"] for t in (text, after))
        assert verdict(check_same_commands, old, new, OTHER) == verdict(check_same_commands, old, new, DESIGN)
    assert back(select(read_schedules(text)["p"], OTHER)) == str(select(read_schedules(text)["p"], DESIGN))
