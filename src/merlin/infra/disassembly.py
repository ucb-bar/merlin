"""Read function headers and instructions emitted by GNU or LLVM objdump."""

from merlin.common.text import hexadecimal


def function_header(line: str) -> str | None:
    address, space, label = line.strip().partition(" ")
    if space and hexadecimal(address) and label.startswith("<") and label.endswith(">:"):
        return label[1:-2]
    return None


def instruction_line(line: str) -> tuple[int, str] | None:
    address, colon, instruction = line.strip().partition(":")
    if colon and hexadecimal(address) and instruction.strip():
        return int(address, 16), instruction.strip()
    return None


def assembly(line: str) -> tuple[str, str]:
    """Split the mnemonic and operands after removing optional RISC-V encoding words."""
    fields = line.split()
    if fields and len(fields[0]) in (4, 8) and hexadecimal(fields[0]):
        fields.pop(0)
        if fields and len(fields[0]) == 4 and hexadecimal(fields[0]):
            fields.pop(0)
    return (fields[0], " ".join(fields[1:])) if fields else ("", "")
