"""Non-blocking coordination inside one team. Only the controller assigns roles."""

import json
import time
from pathlib import Path

from merlin.common.cache import write_artifact

# Reports describe intent. No worker can publish a verdict, timing, path or free text.
TOPICS = ("placement", "layout", "lowering", "movement", "reuse", "scheduling",
          "numerics", "runtime", "verification", "shared-interface")
PHASES = ("investigating", "editing", "testing", "needs-review", "available")


def _write(path, value):
    write_artifact(path, json.dumps(value, sort_keys=True).encode())


def assign(root: Path, roles):
    """Allocate one atomic file per worker. Slot numbers are local to this generation."""
    directory = root / "coordination"
    roles = tuple(roles)
    _write(directory / "roles.json", roles)
    return tuple(directory / f"worker-{index}.json" for index in range(len(roles)))


def integrated(root, commit, outcomes):
    """Controller-only status. Never export evaluator data or a peer's unreviewed source."""
    _write(root / "coordination" / "integration.json", {
        "incumbent": commit[:12],
        "changes": [{"worker": p["arm"], "status": p["status"], "proposal": p["commit"][:12]}
                    for p in outcomes if p["status"] in {"accepted", "overlap"}],
    })


def exchange(slot: Path, *, topic=None, phase=None):
    """Publish a typed intent, or inspect current peers without waiting for another writer."""
    directory = slot.parent
    roles = json.loads((directory / "roles.json").read_text())
    slots = [directory / f"worker-{i}.json" for i in range(len(roles))]
    owner = slots.index(slot)
    if topic is not None or phase is not None:
        if topic not in TOPICS or phase not in PHASES:
            raise ValueError(f"choose a topic from {TOPICS} and a phase from {PHASES}")
        _write(slot, {"topic": topic, "phase": phase, "at": time.time()})
    peers = []
    for i, path in enumerate(slots):
        if i == owner or not path.is_file():
            continue
        row = json.loads(path.read_text())
        peers.append({"worker": i, "role": roles[i], "topic": row["topic"],
                      "phase": row["phase"], "at": row["at"]})
    result = {"worker": owner, "role": roles[owner], "peers": peers}
    status = directory / "integration.json"
    if status.is_file():
        result["integration"] = json.loads(status.read_text())
    return result
