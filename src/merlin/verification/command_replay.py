"""First divergence between a selected command and a lifted or executed command."""

import re


def _label(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.]{0,79}", value))


class CommandMismatch(ValueError):
    """Keep addresses and payload values out of the diagnostic sent to an author."""

    def __init__(self, context, index, expected, observed):
        want, args = expected
        got, actual = observed
        fields = sorted(k for k in args.keys() | actual.keys()
                        if k not in args or k not in actual or args[k] != actual[k]) if want == got else []
        self.evidence = {"index": index, "scheduled": want, "observed": got, "fields": fields}
        reason = describe(self.evidence) or "Command or operand mismatch."
        super().__init__(f"{context} at command {index} (zero-based). {reason}")


def describe(evidence):
    """Render only a bounded ordinal, operation names and differing operand names."""
    if not isinstance(evidence, dict):
        return None
    index, want, got, fields = (evidence.get(k) for k in ("index", "scheduled", "observed", "fields"))
    if not (type(index) is int and 0 <= index < 2**63 and _label(want) and _label(got)
            and isinstance(fields, list) and len(fields) <= 16 and all(_label(k) for k in fields)):
        return None
    if want != got:
        return f"The schedule requires {want}, but the binary issues {got}."
    if fields:
        return f"{want} differs in {', '.join(fields)}."
    return None
