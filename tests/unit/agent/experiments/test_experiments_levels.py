"""Levels form a nested ladder of tool grants; ablations name exactly what changed."""

import pytest

from tests.assertions import raises

from merlin.agent.experiments import LEVELS, level_tools, resolve
from merlin.agent.nodes.tools import TOOLS, Transport, skill_tool


def _skill(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Does {name}.\n---\n")
    return skill_tool(path)


def test_levels_are_discovered_and_nested():
    assert list(LEVELS) == [1, 2, 3, 4]
    for number, level in LEVELS.items():
        assert level.id == f"EL{number}"
        if level.parent is not None:
            assert set(level_tools(level.parent)) < set(level_tools(number))
    assert level_tools(1) == ()
    assert "remapped" in LEVELS[2].note.lower()


def test_every_level_names_only_known_tools():
    for number in LEVELS:
        assert all(name in TOOLS for name in level_tools(number))


def test_grant_ids_describe_the_ablation():
    grant = resolve(3, add=["web_search"], drop=["schedule"])
    assert grant.id == "EL3+web_search-schedule"
    assert set(grant.names) == (set(level_tools(3)) - {"schedule"}) | {"web_search"}
    last = grant.to_dict()["tools"][-1]
    assert last["name"] == "web_search" and last["transport"] == "codex" and "switch" in last["enforced_by"]


def test_a_feedback_treatment_is_part_of_the_grant_id_but_grants_no_tool():
    treated = resolve(4, drop=["cca"], feedback=["unused-tools"])
    assert treated.id == "EL4-cca~unused-tools" and treated.to_dict()["feedback"] == ["unused-tools"]
    assert treated.names == resolve(4, drop=["cca"]).names


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"add": ["schedule"]}, "already grants"),
        ({"drop": ["cca"]}, "does not grant"),
        ({"add": ["nope"]}, "unknown tool"),
    ],
)
def test_contradictions_are_errors(kwargs, message):
    with raises(ValueError, contains=message):
        resolve(3, **kwargs)


def test_unknown_level_is_an_error():
    with raises(ValueError, contains="unknown level 9"):
        resolve(9)


def test_task_skills_are_granted_at_every_level_and_can_be_dropped(tmp_path):
    skill = _skill(tmp_path, "public-check")
    assert resolve(1, extra=[skill]).names == ("public-check",)
    grant = resolve(2, drop=["public-check"], extra=[skill])
    assert grant.id == "EL2-public-check" and "public-check" not in grant.names
    assert grant.level.number == 2 and all(t.transport is Transport.BROKER for t in grant.tools)


def test_a_task_skill_may_not_shadow_a_merlin_tool(tmp_path):
    with raises(ValueError, contains="same name"):
        resolve(1, extra=[_skill(tmp_path, "cca")])
