"""Synthetic hardware facts documents for family tests that have no design behind them.

Each integer is attributed to ``spec:synthetic.<path>``, so a test that changes a value keeps
its source entry and a test that adds a value gets one.
"""

from merlin.contracts import hardware_facts


def synthetic(facts: dict) -> dict:
    """A ``merlin.hardware_facts`` document for ``facts`` (a mapping with a ``target``)."""
    values = {key: value for key, value in facts.items() if key != "target"}
    sources = {}

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, (*path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, (*path, index))
        elif type(value) is int:
            sources["/".join(map(str, ("facts", *path)))] = "spec:synthetic." + ".".join(map(str, path))

    walk(values, ())
    return hardware_facts.document(facts["target"], values, sources)
