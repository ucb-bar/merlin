class Decline(Exception):
    """The program has no lowering in this package; the message is the complete typed reason."""


class Refusal(Decline):
    """A recognised device chain that must not be computed: no other route, host tasks included, may take it."""
