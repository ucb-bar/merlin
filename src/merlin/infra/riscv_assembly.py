"""Selectors and operands of RISC-V assembler directives."""


def statements(text: str):
    """Yield assembler statements with line labels and comments removed."""
    for line in text.splitlines():
        for part in line.partition("#")[0].partition("//")[0].split(";"):
            part = part.strip()
            before, colon, after = part.partition(":")
            if colon and before and all(ch.isalnum() or ch in "._$" for ch in before):
                part = after.strip()
            if part:
                yield part


def r_operands(statement: str) -> list[str]:
    fields = statement.split(maxsplit=2)
    if len(fields) == 3 and fields[:2] == [".insn", "r"]:
        return [field.strip() for field in fields[2].split(",")]
    return []
