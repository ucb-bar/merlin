"""Small validators and normalizers for Merlin's ASCII text formats."""

from string import ascii_letters, digits, hexdigits


def identifier(value: str, *, first: str = ascii_letters, extra: str = "_") -> bool:
    return bool(value) and value[0] in first and all(ch in first + digits + extra for ch in value[1:])


def portable_name(value: str, *, extra: str = "._-", replacement: str = "-", collapse: bool = True) -> str:
    """Replace characters outside the portable name alphabet."""
    result = []
    previous_invalid = False
    for char in value:
        invalid = char not in ascii_letters + digits + extra
        if not invalid:
            result.append(char)
        elif not collapse or not previous_invalid:
            result.append(replacement)
        previous_invalid = invalid
    return "".join(result)


def hexadecimal(value: str, *, lowercase: bool = False) -> bool:
    alphabet = digits + "abcdef" if lowercase else hexdigits
    return bool(value) and all(ch in alphabet for ch in value)


def trailing_indices(value: str) -> tuple[str, list[int]]:
    """Separate trailing underscore-delimited decimal indices from a generated name."""
    indices = []
    while "_" in value:
        base, _, index = value.rpartition("_")
        if not index.isdecimal():
            break
        indices.append(int(index))
        value = base
    return value, indices[::-1]
