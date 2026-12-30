"""Three-way merge of named compiler parameters. Declarations and values travel together."""

import json

from merlin.oot.repository import hooks


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in parameter registry")
    return result


def _entries(text):
    doc = json.loads(text, object_pairs_hook=_unique)
    errors = []
    hooks.parse_knobs(doc, errors)
    if errors:
        raise ValueError("invalid parameter registry")
    values = doc.get("values", {})
    entries = {}
    for declaration in doc["knobs"]:
        name = declaration["name"]
        record = {"declaration": declaration}
        if name in values:
            record["selected"] = values[name]
        # JSON distinguishes booleans from integers, unlike Python equality.
        entries[name] = json.dumps(record, sort_keys=True, allow_nan=False)
    return entries


def merge(base, incumbent, candidate):
    """Preserve incumbent order. Refuse divergent edits to one name, including delete/edit."""
    try:
        original, current, proposed = map(_entries, (base, incumbent, candidate))
    except (TypeError, ValueError, RecursionError):
        return None
    result = {"schema": hooks.KNOBS_SCHEMA, "knobs": [], "values": {}}
    for name in dict.fromkeys((*current, *proposed)):
        before, left, right = original.get(name), current.get(name), proposed.get(name)
        if left == right or right == before:
            entry = left
        elif left == before:
            entry = right
        else:
            return None
        if entry is not None:
            row = json.loads(entry)
            result["knobs"].append(row["declaration"])
            if "selected" in row:
                result["values"][name] = row["selected"]
    return json.dumps(result, indent=2) + "\n"
