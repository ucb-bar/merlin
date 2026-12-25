"""The author is told every scored rule, and following the text as written satisfies the score."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from itertools import combinations

import pytest
from merlin_experiments.phase1 import conformance as C
from merlin_experiments.phase1 import conformance_rules as R

FULL = ("merlin_infra", "xdsl_kit", "cca_spine", "isa_tools", "cca_tools", "rtl_generators", "rtl_facts")
WORKSPACE = "/work/space"
TOOL_SETS = [None, *(cell for n in range(len(FULL) + 1) for cell in combinations(FULL, n))]


ANSWERS = """{'orphan_fields': [], 'orphan_routes': [], 'unclassified': [], 'ladder_errors': [], 'clean': True}
{'axis': 'a', 'target': 'fixture', 'ladder': [{'target_seam': 'x', 'forkable_now': False}], 'n': 1}
['facts', 'inputs']"""


def score(tmp_path, commands, *, outputs=None, tools=FULL, endpoint="inline_asm_insn", source=""):
    """Score a made-up run whose transcript has the shape an author client records."""
    submission = tmp_path / "submission"
    submission.mkdir(exist_ok=True)
    (submission / "compiler.py").write_text(source)
    started = datetime.fromtimestamp(time.time() + 60, UTC).isoformat()  # After every record of the test.
    events = [{"type": "system", "subtype": "init", "cwd": WORKSPACE}]
    for i, command in enumerate(commands):
        name, value = ("Bash", {"command": command}) if isinstance(command, str) else command
        use = {"type": "tool_use", "id": str(i), "name": name, "input": value}
        result = {"type": "tool_result", "tool_use_id": str(i), "content": (outputs or {}).get(i, "ok")}
        events += [
            {"type": "assistant", "message": {"content": [use]}, "timestamp": started},
            {"type": "user", "message": {"content": [result]}},
        ]
    transcript = tmp_path / "rounds" / "transcript.jsonl"
    transcript.parent.mkdir(exist_ok=True)
    transcript.write_text("".join(json.dumps(event) + "\n" for event in events))
    return C.compute(transcript, submission, "merlin_assisted", endpoint, resolved_tools=tools)["checks"]


def startup_command(tools=FULL):
    return R.author_block("fixture", "merlin_assisted", "", tools).split("```sh\n")[1].split("```")[0]


def startup_source():
    return startup_command().split("<<'PY'\n")[1].rpartition("PY\n")[0]


# --- the statement and the score come from one table --------------------------------------------------


@pytest.mark.parametrize("endpoint", ["external_backend", "inline_asm_insn", ""])
def test_every_scored_rule_is_stated_and_every_stated_rule_is_scored(tmp_path, endpoint):
    for tools in TOOL_SETS:
        checks = score(tmp_path, [], tools=tools, endpoint=endpoint)
        assert tuple(checks) == R.CHECKS
        scored = {name for name, value in checks.items() if value is not None}
        assert scored == R.applicable("merlin_assisted", endpoint, tools)
        text = R.author_block("fixture", "merlin_assisted", endpoint, tools)
        for rule in R.RULES:
            assert (rule.text in text) == bool(scored.intersection(rule.checks)), (tools, rule.checks)
        assert ("Before your first change to `submission/`" in text) == (R.ORDER_CHECK in scored)


def test_no_check_is_without_a_statement():
    stated = {name for rule in R.RULES for name in rule.checks}
    assert set(R.CHECKS) == stated | {R.ORDER_CHECK} | R.LAUNCH_CHECKS
    assert not stated & (R.LAUNCH_CHECKS | {R.ORDER_CHECK})


def test_statement_stays_short():
    assert len(R.author_block("fixture", "merlin_assisted", "external_backend", FULL)) < 2600


# --- the stated startup command, in the forms authors use ---------------------------------------------

STARTUP = {name for rule in R.RULES if rule.calls for name in rule.checks} | {R.ORDER_CHECK}
EDIT = "mkdir -p submission/pkg && cat > submission/pkg/a.py <<'EOF'\nx = 1\nEOF"


def one_call_each():
    """The startup source as one script for each rule."""
    for rule in R.RULES:
        if rule.calls:
            yield rule.imports + rule.calls.format(target="fixture")


def saved(path):
    return f"cat > {path} <<'PY'\n{startup_source()}PY"


@pytest.mark.parametrize(
    "commands",
    [
        [startup_command()],
        [startup_command().replace("python3 -", "python3 - > discovery/out.txt")],
        [saved(f"{WORKSPACE}/discovery/s.py"), f"python3 {WORKSPACE}/discovery/s.py > discovery/out.txt"],
        [f"W={WORKSPACE}; mkdir -p $W/discovery\n" + saved("$W/discovery/s.py"), f"python3 {WORKSPACE}/discovery/s.py"],
        [startup_command().replace("<<'PY'", "<<'PY' 2>&1")],
        [startup_command().replace("python3 -", "python3 - > out.txt 2>&1")],
        [startup_command().replace("python3 -", "python3")],
        [startup_command().replace("<<'PY'", "<<'PY' 2>&1 | head -50")],
        [startup_command() + "ls submission"],
        ["PYTHONPATH=. timeout -k 5 60 " + startup_command()],
        [f"cd {WORKSPACE}; " + startup_command()],
        ["ls qa; cat TASK.md\n" + startup_command()],
        [saved("/tmp/s.py") + "\npython3 /tmp/s.py"],
        [saved("startup.py"), "python3 startup.py"],
        [("Write", {"file_path": f"{WORKSPACE}/startup.py", "content": startup_source()}), "python3 startup.py"],
        [startup_command().replace("PY'\n", "PY'\nimport sys\nsys.path.insert(0, '.')\n", 1)],
        [f"python3 - <<'PY'\n{part}PY" for part in one_call_each()],
        # A first look around that only silences errors is not an edit.
        ["ls qa discovery submission 2>/dev/null | head -80; cat submission/README 2>/dev/null", startup_command()],
    ],
)
def test_stated_startup_command_satisfies_its_rules(tmp_path, commands):
    outputs = {i: ANSWERS for i, command in enumerate(commands) if "python3" in str(command)}
    if any("out.txt" in str(command) or "head" in str(command) for command in commands):  # The output is elsewhere.
        outputs = {}
        broker_record(tmp_path / ".cca_channel", "1", {"cmd": "check_bijection"}, {"clean": True})
        broker_record(tmp_path / ".cca_channel", "2", {"cmd": "escalation_ladder"}, {"n": 1})
    checks = score(tmp_path, [*commands, EDIT], outputs=outputs)
    assert {name for name in STARTUP if checks[name] is not True} == set()


TRACEBACK = "Traceback (most recent call last):\nModuleNotFoundError: No module named 'x'"


@pytest.mark.parametrize(
    "commands, output",
    [
        ([startup_command().replace("<<'PY'", "<<'PY' 2>&1 | tail -5")], TRACEBACK),  # The pipe hides the status.
        ([startup_command() + "ls"], TRACEBACK),
        ([("Write", {"file_path": f"{WORKSPACE}/s.py", "content": startup_source()}), "cat s.py"], "ok"),
        ([saved("s.py")], "ok"),
        (["cat > plan.md <<'EOF'\n" + startup_source() + "EOF"], "ok"),
    ],
)
def test_startup_that_failed_or_was_only_written_earns_nothing(tmp_path, commands, output):
    checks = score(tmp_path, commands, outputs={len(commands) - 1: output})
    assert not any(checks[name] for name in STARTUP)


def test_startup_after_the_first_edit_breaks_only_the_order(tmp_path):
    checks = score(tmp_path, [EDIT, startup_command()], outputs={1: ANSWERS})
    assert {name for name in STARTUP if checks[name] is not True} == {R.ORDER_CHECK}


def test_the_brokers_record_dates_the_startup(tmp_path):
    """The author saved the answers, so only the records show them; they count if they precede the edit."""
    for index, cmd in enumerate(("check_bijection", "escalation_ladder")):
        broker_record(tmp_path / ".cca_channel", str(index), {"cmd": cmd}, {"n": 1})
    edits = C.ToolCall("Bash", {"command": EDIT}, "0", True, True, "", 0, 1)
    ran, times = dict.fromkeys(C.STARTUP, True), {kind: [100.0] for kind in C.STARTUP}
    assert C._startup_preceded_editing([C.replace(edits, started=101.0)], ran, times)
    assert not C._startup_preceded_editing([C.replace(edits, started=99.0)], ran, times)
    assert not C._startup_preceded_editing([edits], ran, times)
    checks = score(tmp_path, [])
    assert checks["arm4_cca_bijection_used"] and checks["arm4_cca_escalation_ladder_used"] and checks["cca_used"]


# --- a mention is not a use ---------------------------------------------------------------------------

MENTIONS = [
    "echo 'python3 isa_tools.py lint x; python3 cca_contract.py check-bijection t'",
    "cat isa_tools.py | head -150",
    "grep -n 'check_bijection\\|escalation_ladder\\|isa_tools.py asm' TASK.md",
    "true # python3 isa_tools.py asm x",
    "cat > discovery/plan.md <<'EOF'\npython3 isa_tools.py asm x\ncheck_bijection()\nescalation_ladder()\nEOF",
    "python3 agent_selfcheck.py --capsules A | grep 'agent_selfcheck.py --capsules all'",
]


def test_quoted_echoed_and_written_mentions_earn_nothing(tmp_path):
    checks = score(tmp_path, MENTIONS, endpoint="external_backend")
    assert {name for name, value in checks.items() if value} == R.LAUNCH_CHECKS | {"no_regex_ok"}


def test_listing_facts_file_is_not_the_required_call(tmp_path):
    commands = ["python3 -c \"import json; print(list(json.load(open('rtl_facts/facts.json'))))\""]
    assert score(tmp_path, commands)["rtl_facts_used"] is False


@pytest.mark.parametrize(
    "line, expected",
    [("rtl_checks : [{'capsule': 'a'}]", True), ("rtl_checks : None", False), ("rtl_checks_error : no", False)],
)
def test_printing_every_verdict_key_reads_the_block_only_if_it_is_there(tmp_path, line, expected):
    loop = "import json\nfor k, v in json.load(open('qa/verdict.json')).items(): print(k, ':', json.dumps(v)[:200])"
    checks = score(tmp_path, [f'python3 -c "{loop}"'], outputs={0: f"n_passed : 3\n{line}\n"})
    assert checks["rtl_checks_read"] is expected


@pytest.mark.parametrize(
    "command, output, expected",
    [
        ("jq .rtl_checks qa/verdict.json", '[{"capsule": "a"}]', True),
        ("python3 -c \"show('qa/verdict.json', 'rtl_checks')\" | head -c 9", "[{'capsule\\nshow('rtl_checks')", True),
        ("jq .rtl_checks qa/verdict.json", "null", False),
        ("cat qa/verdict.json", '{"rtl_checks": null, "note": "words"}', False),
        ("jq 'has(\"rtl_checks\")' qa/verdict.json", "false", False),
        ("jq keys qa/verdict.json", '["all_pass", "rtl_checks"]', False),
        ("cat target_contract.yaml qa/progress.json", "rtl_checks:\n- decode_clean", False),
        ("jq '{rtl_checks_note, n}' qa/verdict.json", '{"rtl_checks_note": "a reject is advisory"}', False),
    ],
)
def test_reading_the_rtl_block_needs_a_block_with_content(tmp_path, command, output, expected):
    assert score(tmp_path, [command], outputs={0: output})["rtl_checks_read"] is expected


# --- full self-checks submitted and collected through author scripts ----------------------------------

CHECKED = {
    "scope": "all",
    "n_capsules": 2,
    "n_result_rows": 2,
    "n_passed": 1,
    "all_pass": False,
    "per_capsule": [{"capsule": "a"}, {"capsule": "b"}],
}


def broker_record(channel, name, request, answer):
    channel.mkdir(parents=True, exist_ok=True)
    (channel / f"req_{name}.json").write_text(json.dumps(request))
    (channel / f"resp_{name}.json").write_text(json.dumps(answer))


@pytest.mark.parametrize("where", [".qa_channel", "agent_evidence_snapshot/.qa_channel"])
def test_background_full_check_counts_through_the_brokers_answer(tmp_path, where):
    broker_record(tmp_path / where, "1", {"capsules": "all"}, CHECKED)
    assert score(tmp_path, ["nohup devtools/collect.sh &"])["full_selfcheck"] is True


@pytest.mark.parametrize(
    "command",
    [
        "python3 agent_selfcheck.py --capsules=all",
        "cd /work && python3 agent_selfcheck.py --capsules all 2>&1 | tee log",
        "python3 agent_selfcheck.py --attach 1",
    ],
)
def test_a_returned_full_report_counts_however_it_was_asked_for(tmp_path, command):
    output = "Exit code 1\n[self-check] 2/2 finished\n" + json.dumps(CHECKED, indent=1) + '\n{"note": "changed"}'
    assert score(tmp_path, [command], outputs={0: output})["full_selfcheck"] is True


@pytest.mark.parametrize(
    "damage",
    [
        {"suite": "operations"},
        {"scope": "subset"},
        {"n_result_rows": 1},
        {"per_capsule": [{"capsule": "a"}]},
        {"error": "stopped"},
        {"partial": True},
    ],
)
def test_other_or_incomplete_answers_are_not_a_full_check(tmp_path, damage):
    answer = CHECKED | damage
    broker_record(tmp_path / ".qa_channel", "1", {"capsules": "all"}, answer)
    command = "python3 agent_selfcheck.py --capsules all"
    assert score(tmp_path, [command], outputs={0: json.dumps(answer)})["full_selfcheck"] is False
