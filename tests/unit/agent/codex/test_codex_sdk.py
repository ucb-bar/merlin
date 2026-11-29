import pytest

from merlin.agent.codex.events import AgentEvent, EventKind, Usage
from merlin.agent.codex.runners.sdk import translate, turn_usage


def test_translate_items_and_turn_end():
    item = translate("item/completed", {"item": {"id": "1", "type": "agentMessage", "text": "{}"}})
    assert item.kind is EventKind.ITEM_COMPLETED and item.item.text == "{}"
    assert translate("turn/completed", {"turn": {"status": "completed"}}).kind is EventKind.TURN_COMPLETED
    failed = translate(
        "turn/completed",
        {"turn": {"status": "failed", "error": {"message": "m", "codex_error_info": "usageLimitExceeded"}}},
    )
    assert failed.kind is EventKind.TURN_FAILED and failed.error_code == "usageLimitExceeded"
    retry = translate("error", {"error": {"message": "blip"}, "will_retry": True})
    assert retry.extra["will_retry"] is True
    assert translate("item/agentMessage/delta", {}) is None


def _usage(total, last):
    return AgentEvent(EventKind.USAGE, usage=Usage(*total), extra={"last": Usage(*last).to_dict()})


def test_turn_usage_subtracts_earlier_turns_of_a_resumed_thread():
    # The thread had already spent 1000/0/100 before this turn; this turn made two requests.
    events = [_usage((1300, 200, 150, 0), (300, 200, 50, 0)), _usage((1700, 500, 220, 0), (400, 300, 70, 0))]
    assert turn_usage(events) == Usage(700, 500, 120, 0)
    assert turn_usage([]) is None


def test_translate_real_sdk_notification_shapes():
    """The mapping reads payloads exactly as the SDK's pydantic models dump them."""
    v2 = pytest.importorskip("openai_codex.generated.v2_all")
    note = v2.ThreadTokenUsageUpdatedNotification.model_validate(
        {
            "threadId": "t",
            "turnId": "u",
            "tokenUsage": {
                "total": {
                    "inputTokens": 10,
                    "cachedInputTokens": 4,
                    "outputTokens": 3,
                    "reasoningOutputTokens": 1,
                    "totalTokens": 13,
                },
                "last": {
                    "inputTokens": 10,
                    "cachedInputTokens": 4,
                    "outputTokens": 3,
                    "reasoningOutputTokens": 1,
                    "totalTokens": 13,
                },
                "modelContextWindow": 1000,
            },
        }
    )
    event = translate("thread/tokenUsage/updated", note.model_dump(mode="json", exclude_none=True, warnings=False))
    assert event.usage == Usage(10, 4, 3, 1) and event.extra["context_window"] == 1000

    done = v2.ItemCompletedNotification.model_validate(
        {
            "threadId": "t",
            "turnId": "u",
            "completedAtMs": 1,
            "item": {
                "type": "commandExecution",
                "id": "c1",
                "command": "ls",
                "cwd": "/w",
                "status": "completed",
                "commandActions": [],
                "aggregatedOutput": "a",
                "exitCode": 0,
            },
        }
    )
    event = translate("item/completed", done.model_dump(mode="json", exclude_none=True, warnings=False))
    assert event.item.command == "ls" and event.item.exit_code == 0 and event.item.output == "a"
