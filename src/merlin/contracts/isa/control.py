"""Architectural observations. Event values and occupancy come from the execution environment."""

from dataclasses import dataclass
from typing import Literal

from ..views import Record


@dataclass(frozen=True, kw_only=True)
class CounterAccess:
    bank: str
    index: str = "index"
    reset: str
    release: str
    capture: str
    configure: str = "configure"
    event: str = "event"
    external: str = "external"
    read: Literal["before", "after"]
    after_update_drivers: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueVacancy:
    queue: str


@dataclass(frozen=True)
class TranslationFlush:
    skip: str = "skip"


def validate_control(rule: Record, fields: set[str]) -> None:
    kind = rule["kind"]
    if kind == "counter_access":
        refs = [rule[k] for k in ("index", "reset", "release", "capture", "configure", "event", "external")]
        if (rule["read"] not in ("before", "after") or not rule["bank"].isidentifier()
                or not all(isinstance(d, str) and d for d in rule["after_update_drivers"])):
            raise ValueError("invalid counter bank or read phase")
    elif kind == "queue_vacancy":
        if not rule["queue"].isidentifier():
            raise ValueError("expected a named command queue")
        refs = []
    elif kind == "translation_flush":
        refs = [rule["skip"]]
    else:
        raise ValueError("unsupported control effect")
    if len(set(refs)) != len(refs) or not set(refs) <= fields:
        raise ValueError("unknown or repeated control field")


def vacancy(capacity: int, occupied: int) -> int:
    """The query bypasses the queue and does not consume a slot."""
    if type(capacity) is not int or type(occupied) is not int or not 0 <= occupied <= capacity or not capacity:
        raise ValueError("invalid queue occupancy")
    return capacity - occupied


def counter_access(rule: Record, args: dict[str, int], *, driver: str = "") -> Record:
    """Resolve the selected register, read phase and state updates without inventing live counts."""
    index = args[rule["index"]]
    after = rule["read"] == "after" or driver in rule["after_update_drivers"]
    reset, release, capture = (args[rule[k]] for k in ("reset", "release", "capture"))
    # A pre-update read samples registers on the same edge as the control writes.
    snapshot = "hold"
    if release or (reset and not after):
        snapshot = "release"
    if capture and (after or snapshot == "hold"):
        snapshot = "capture"
    return {
        "bank": rule["bank"], "index": index, "read": "after" if after else "before",
        "source": "snapshot_if_enabled_else_live", "reset_all": bool(reset), "snapshot": snapshot,
        "select_and_clear": ({"event": args[rule["event"]], "external": bool(args[rule["external"]])}
                             if args[rule["configure"]] else None),
    }
