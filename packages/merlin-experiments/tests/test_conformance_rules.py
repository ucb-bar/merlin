"""The author is told every scored rule, and following the text as written satisfies the score."""

from __future__ import annotations

import json
from itertools import combinations

import pytest
from merlin_experiments.phase1 import conformance as C
from merlin_experiments.phase1 import conformance_rules as R

FULL = ("merlin_infra", "xdsl_kit", "cca_spine", "isa_tools", "cca_tools", "rtl_generators", "rtl_facts")
WORKSPACE = "/work/space"
REQUEST = "4242_1700000000000000000_0123456789abcdef0123456789abcdef"
TOOL_SETS = [None, *(cell for n in range(len(FULL) + 1) for cell in combinations(FULL, n))]


def score(tmp_path, commands, *, outputs=None, tools=FULL, endpoint="inline_asm_insn", source=""):
    """Score a made-up run whose transcript has the shape an author client records."""
    submission = tmp_path / "submission"
    submission.mkdir(exist_ok=True)
    (submission / "compiler.py").write_text(source)
    events = [{"type": "system", "subtype": "init", "cwd": WORKSPACE}]
    for i, command in enumerate(commands):
        use = {"type": "tool_use", "id": str(i), "name": "Bash", "input": {"command": command}}
        result = {"type": "tool_result", "tool_use_id": str(i), "content": (outputs or {}).get(i, "ok")}
        events += [
            {"type": "assistant", "message": {"content": [use]}},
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
        assert ("before your first change to `submission/`" in text) == (R.ORDER_CHECK in scored)


def test_no_check_is_without_a_statement():
    stated = {name for rule in R.RULES for name in rule.checks}
    assert set(R.CHECKS) == stated | {R.ORDER_CHECK} | R.LAUNCH_CHECKS
    assert not stated & (R.LAUNCH_CHECKS | {R.ORDER_CHECK})


def test_statement_stays_short():
    assert len(R.author_block("fixture", "merlin_assisted", "external_backend", FULL)) < 2600


# --- the stated startup command, in the forms authors use ---------------------------------------------

STARTUP = {name for rule in R.RULES if rule.calls for name in rule.checks} | {R.ORDER_CHECK}
EDIT = "mkdir -p submission/pkg && cat > submission/pkg/a.py <<'EOF'\nx = 1\nEOF"


def saved(path):
    return f"cat > {path} <<'PY'\n{startup_source()}PY"


@pytest.mark.parametrize(
    "commands",
    [
        [startup_command()],
        [startup_command().replace("python3 -", "python3 - > discovery/out.txt")],
        [saved(f"{WORKSPACE}/discovery/s.py"), f"python3 {WORKSPACE}/discovery/s.py > discovery/out.txt"],
        [f"W={WORKSPACE}; mkdir -p $W/discovery\n" + saved("$W/discovery/s.py"), f"python3 {WORKSPACE}/discovery/s.py"],
        # A first look around that only silences errors is not an edit.
        ["ls qa discovery submission 2>/dev/null | head -80; cat submission/README 2>/dev/null", startup_command()],
    ],
)
def test_stated_startup_command_satisfies_its_rules(tmp_path, commands):
    checks = score(tmp_path, [*commands, EDIT])
    assert {name for name in STARTUP if checks[name] is not True} == set()


def test_startup_after_the_first_edit_breaks_only_the_order(tmp_path):
    checks = score(tmp_path, [EDIT, startup_command()])
    assert {name for name in STARTUP if checks[name] is not True} == {R.ORDER_CHECK}


@pytest.mark.parametrize(
    "command, edits",
    [
        ("ls submission > /dev/null 2>&1; wc -l TASK.md > discovery/size.txt", False),
        ("cd submission && cat > manifest.yaml <<'EOF'\nx: 1\nEOF", True),
        ("S=/work/space/submission; cp draft.py $S/a.py", True),
        ("ls submission; sed -i s/a/b/ submission/a.py", True),
        ("ls submission/; python3 - <<'PY'\nopen('submission/a.py', 'w').write('x')\nPY", True),
        ("echo 'unterminated submission", True),
    ],
)
def test_only_a_change_below_submission_is_the_first_edit(command, edits):
    assert C._submission_mutation(C.ToolCall("Bash", {"command": command}, "0", True, True, "")) is edits


SAVING_SCRIPT = f"""import json, sys
W = "{WORKSPACE}"
sys.path.insert(0, W)
from cca_contract import check_bijection
from action_catalog import escalation_ladder
found = check_bijection("fixture")
open(W + "/discovery/a.json", "w").write(json.dumps(found, indent=2))
ladder = escalation_ladder("spatial.dataflow", "fixture")
open(W + "/discovery/b.json", "w").write(json.dumps(ladder, indent=2))
print("clean:", found.get("clean"))
"""


def ran_saving(tmp_path, source):
    path = f"{WORKSPACE}/discovery/startup.py"
    checks = score(tmp_path, [f"cat > {path} <<'PY'\n{source}PY", f"python3 {path}"])
    return checks["arm4_cca_bijection_used"], checks["arm4_cca_escalation_ladder_used"]


def test_startup_script_may_set_its_path_and_save_what_it_read(tmp_path):
    assert ran_saving(tmp_path, SAVING_SCRIPT) == (True, True)


@pytest.mark.parametrize(
    "old, new",
    [
        ("sys.path.insert(0, W)", 'sys.path.insert(0, "/work/space/fake")'),  # Another module of that name.
        ("from cca_contract", 'open(W + "/cca_contract.py", "w").write("x")\nfrom cca_contract'),
        ('found = check_bijection("fixture")', "found = {}"),
    ],
)
def test_startup_script_cannot_substitute_the_tool(tmp_path, old, new):
    assert old in SAVING_SCRIPT
    assert ran_saving(tmp_path, SAVING_SCRIPT.replace(old, new))[0] is False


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


def test_tools_are_seen_inside_composed_commands(tmp_path):
    commands = ["cd /work/space && for f in a b; do python3 isa_tools.py asm $f.txt 2>&1 | tail -2; done"]
    checks = score(tmp_path, commands, endpoint="external_backend")
    assert checks["isa_tools_used"] is True and checks["asm_used"] is True


def test_listing_facts_file_is_not_the_required_call(tmp_path):
    commands = ["python3 -c \"import json; print(list(json.load(open('rtl_facts/facts.json'))))\""]
    assert score(tmp_path, commands)["rtl_facts_used"] is False


@pytest.mark.parametrize("line, expected", [("rtl_checks : []", True), ("rtl_checks_error : no", False)])
def test_printing_every_verdict_key_reads_the_block_only_if_it_is_there(tmp_path, line, expected):
    loop = "import json\nfor k, v in json.load(open('qa/verdict.json')).items(): print(k, ':', json.dumps(v)[:200])"
    checks = score(tmp_path, [f'python3 -c "{loop}"'], outputs={0: f"n_passed : 3\n{line}\n"})
    assert checks["rtl_checks_read"] is expected


# --- full self-checks submitted and collected through author scripts ----------------------------------

SUBMIT = (
    "for args in '--capsules all' '--capsules A,B'; do\n"
    "  python3 agent_selfcheck.py $args --wait-budget 2 --out discovery/c.json | grep -o 'attach [^ ]*'\ndone"
)
COLLECT = f"nohup devtools/collect.sh core {REQUEST} > /dev/null 2>&1 &"


def broker_record(channel, *, request=(), answer=()):
    channel.mkdir(parents=True, exist_ok=True)
    asked = {"request_id": REQUEST, "capsules": "all", "submission": "submission", **dict(request)}
    answered = {
        "selfcheck_request_id": REQUEST,
        "scope": "all",
        "n_capsules": 2,
        "n_result_rows": 2,
        "n_passed": 1,
        "all_pass": False,
        "per_capsule": [{"capsule": "a"}, {"capsule": "b"}],
        "submission_sha256": "a" * 64,
        "requested_submission_sha256": "a" * 64,
        "requested_at_unix_ns": 10,
        "grade_started_at_unix_ns": 11,
        "graded_at_unix_ns": 12,
        **dict(answer),
    }
    (channel / f"req_{REQUEST}.json").write_text(json.dumps(asked))
    (channel / f"resp_{REQUEST}.json").write_text(json.dumps(answered))


@pytest.mark.parametrize("where", ["live workspace", "retained copy"])
def test_background_full_check_counts_through_the_brokers_answer(tmp_path, where):
    run = tmp_path / "run"
    run.mkdir()
    live = where == "live workspace"
    broker_record(run / (".qa_channel" if live else "agent_evidence_snapshot/.qa_channel"))
    commands, outputs = [SUBMIT, COLLECT], {0: f"attach {REQUEST}"}
    assert score(run, commands, outputs=outputs)["full_selfcheck"] is True


@pytest.mark.parametrize(
    "damage",
    [
        {"request": {"suite": "scalability"}},
        {"request": {"capsules": "A,B"}},
        {"answer": {"scope": "subset"}},
        {"answer": {"n_result_rows": 1}},
        {"answer": {"error": "stopped"}},
        {"answer": {"selfcheck_request_id": "other"}},
    ],
)
def test_other_or_incomplete_answers_are_not_a_full_check(tmp_path, damage):
    broker_record(tmp_path / ".qa_channel", **damage)
    assert score(tmp_path, [SUBMIT, COLLECT])["full_selfcheck"] is False


def test_an_echoed_id_or_an_unclaimed_answer_is_not_a_full_check(tmp_path):
    assert score(tmp_path, [f"echo attach {REQUEST}"])["full_selfcheck"] is False
    broker_record(tmp_path / ".qa_channel")
    assert score(tmp_path, ["python3 agent_selfcheck.py --list"])["full_selfcheck"] is False
