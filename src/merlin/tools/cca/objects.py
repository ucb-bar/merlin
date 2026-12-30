"""Place a relocatable RISC-V object (``ET_REL``, such as a compiler's ``forward.o``) in memory.

Each allocated section goes to a chosen address (``place``), or after the previous one at its
alignment starting at the platform's object base. Symbols take their section's address. Relocations
are applied as a linker would without relaxing: ``R_RISCV_RELAX`` and ``R_RISCV_ALIGN``
mark sequences a linker may shorten or padding it may delete, and the unshortened code they leave
runs the same. A symbol the object does not define gets an address in an external region
(``Program.externals``), so a call to it is seen as one rather than as a jump into the void.
Relocations that need a linker-built table (GOT, PLT entries, TLS) or a dynamic loader are
refused, naming the relocation and where it is.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

EXTERNAL_GAP = 0x1000  # between the last section and the external region, and between externals

_REL = {  # psABI numbers of the relocations applied
    1: "R_RISCV_32", 2: "R_RISCV_64", 16: "R_RISCV_BRANCH", 17: "R_RISCV_JAL", 18: "R_RISCV_CALL",
    19: "R_RISCV_CALL_PLT", 23: "R_RISCV_PCREL_HI20", 24: "R_RISCV_PCREL_LO12_I", 25: "R_RISCV_PCREL_LO12_S",
    26: "R_RISCV_HI20", 27: "R_RISCV_LO12_I", 28: "R_RISCV_LO12_S", 33: "R_RISCV_ADD8", 34: "R_RISCV_ADD16",
    35: "R_RISCV_ADD32", 36: "R_RISCV_ADD64", 37: "R_RISCV_SUB8", 38: "R_RISCV_SUB16", 39: "R_RISCV_SUB32",
    40: "R_RISCV_SUB64", 44: "R_RISCV_RVC_BRANCH", 45: "R_RISCV_RVC_JUMP", 52: "R_RISCV_SUB6", 53: "R_RISCV_SET6",
    54: "R_RISCV_SET8", 55: "R_RISCV_SET16", 56: "R_RISCV_SET32", 57: "R_RISCV_32_PCREL", 59: "R_RISCV_PLT32",
}
_SKIPPED = {0: "R_RISCV_NONE", 43: "R_RISCV_ALIGN", 51: "R_RISCV_RELAX"}
_REFUSED = {
    3: ("R_RISCV_RELATIVE", "a dynamic relocation"), 4: ("R_RISCV_COPY", "a dynamic relocation"),
    5: ("R_RISCV_JUMP_SLOT", "a dynamic relocation"), 20: ("R_RISCV_GOT_HI20", "a global offset table"),
    21: ("R_RISCV_TLS_GOT_HI20", "thread-local storage"), 22: ("R_RISCV_TLS_GD_HI20", "thread-local storage"),
    29: ("R_RISCV_TPREL_HI20", "thread-local storage"), 30: ("R_RISCV_TPREL_LO12_I", "thread-local storage"),
    31: ("R_RISCV_TPREL_LO12_S", "thread-local storage"), 32: ("R_RISCV_TPREL_ADD", "thread-local storage"),
    41: ("R_RISCV_GOT32_PCREL", "a global offset table"), 58: ("R_RISCV_IRELATIVE", "a dynamic relocation"),
    60: ("R_RISCV_SET_ULEB128", "variable-length data"), 61: ("R_RISCV_SUB_ULEB128", "variable-length data"),
}
_SHN_UNDEF, _SHN_ABS, _SHN_COMMON = 0, 0xFFF1, 0xFFF2


class ObjectError(ValueError):
    pass


def _bits(value: int, low: int, width: int) -> int:
    return (value >> low) & ((1 << width) - 1)


def _fits(value: int, bits: int) -> bool:
    return -(1 << (bits - 1)) <= value < (1 << (bits - 1))


def _u_type(word: int, value: int) -> int:
    return (word & 0xFFF) | ((((value + 0x800) >> 12) & 0xFFFFF) << 12)


def _i_type(word: int, value: int) -> int:
    return (word & 0xFFFFF) | ((value & 0xFFF) << 20)


def _s_type(word: int, value: int) -> int:
    return (word & 0x1FFF07F) | (_bits(value, 0, 5) << 7) | (_bits(value, 5, 7) << 25)


def _b_type(word: int, v: int) -> int:
    return (word & 0x1FFF07F) | (_bits(v, 12, 1) << 31) | (_bits(v, 5, 6) << 25) | (_bits(v, 1, 4) << 8) \
        | (_bits(v, 11, 1) << 7)


def _j_type(word: int, v: int) -> int:
    return (word & 0xFFF) | (_bits(v, 20, 1) << 31) | (_bits(v, 1, 10) << 21) | (_bits(v, 11, 1) << 20) \
        | (_bits(v, 12, 8) << 12)


def _cb_type(half: int, v: int) -> int:
    return (half & 0xE383) | (_bits(v, 8, 1) << 12) | (_bits(v, 3, 2) << 10) | (_bits(v, 6, 2) << 5) \
        | (_bits(v, 1, 2) << 3) | (_bits(v, 5, 1) << 2)


def _cj_type(half: int, v: int) -> int:
    return (half & 0xE003) | (_bits(v, 11, 1) << 12) | (_bits(v, 4, 1) << 11) | (_bits(v, 8, 2) << 9) \
        | (_bits(v, 10, 1) << 8) | (_bits(v, 6, 1) << 7) | (_bits(v, 7, 1) << 6) | (_bits(v, 1, 3) << 3) \
        | (_bits(v, 5, 1) << 2)


class _Image:
    """The placed bytes of each section, read and written at section offsets."""

    def __init__(self, sections: dict):
        self.sections = sections  # index -> {"name", "address", "data"}

    def get(self, index: int, offset: int, size: int) -> int:
        return int.from_bytes(self.sections[index]["data"][offset:offset + size], "little")

    def put(self, index: int, offset: int, size: int, value: int) -> None:
        self.sections[index]["data"][offset:offset + size] = (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")


def load_object(path: Path, data: bytes, place: dict[str, int] | None = None, *, object_base: int = 0,
                allow_executable_relocations: bool = True):
    """A :class:`merlin.tools.cca.lifting.Program` from a relocatable ELF file's bytes."""
    from merlin.tools.cca.lifting import Program

    is64 = data[4] == 2
    hdr = struct.unpack_from("<16sHHIQQQIHHHHHH" if is64 else "<16sHHIIIIIHHHHHH", data)
    if hdr[2] != 243:
        raise ObjectError(f"{path}: machine {hdr[2]} is not RISC-V (243)")
    address_limit = 1 << (64 if is64 else 32)
    if type(object_base) is not int or not 0 <= object_base < address_limit:
        raise ObjectError(f"{path}: object base {object_base!r} is outside the ELF address space")
    shoff, shentsize, shnum, shstrndx = hdr[6], hdr[11], hdr[12], hdr[13]
    headers = []
    for i in range(shnum):
        off = shoff + i * shentsize
        fmt = "<IIQQQQIIQQ" if is64 else "<IIIIIIIIII"
        name, sh_type, flags, _, sh_offset, sh_size, link, info, align, entsize = struct.unpack_from(fmt, data, off)
        headers.append({"name": name, "type": sh_type, "flags": flags, "offset": sh_offset, "size": sh_size,
                        "link": link, "info": info, "align": max(align, 1), "entsize": entsize})
    strings = headers[shstrndx]["offset"]
    for h in headers:
        h["name"] = data[strings + h["name"]:data.index(b"\0", strings + h["name"])].decode()

    place = dict(place or {})
    unknown = set(place) - {h["name"] for h in headers if h["flags"] & 2}
    if unknown:
        raise ObjectError(f"{path}: no allocated section named {', '.join(sorted(unknown))}")
    placed, cursor = {}, object_base
    for i, h in enumerate(headers):
        if not h["flags"] & 2 or not h["size"]:  # SHF_ALLOC
            continue
        if h["name"] in place:
            address = place[h["name"]]
            if address % h["align"]:
                raise ObjectError(f"{path}: {h['name']} at 0x{address:x} breaks its {h['align']}-byte alignment")
        else:
            address = -(-cursor // h["align"]) * h["align"]
        if address < 0 or address + h["size"] > address_limit:
            raise ObjectError(f"{path}: {h['name']} at {address:#x} exceeds the ELF address space")
        body = bytearray(h["size"]) if h["type"] == 8 else bytearray(data[h["offset"]:h["offset"] + h["size"]])
        placed[i] = {"name": h["name"], "address": address, "data": body, "exec": bool(h["flags"] & 4)}
        cursor = max(cursor, address + h["size"])
    spans = sorted((s["address"], s["address"] + len(s["data"]), s["name"]) for s in placed.values())
    for (lo, hi, a), (lo2, _, b) in zip(spans, spans[1:]):
        if lo2 < hi:
            raise ObjectError(f"{path}: sections {a} and {b} overlap at 0x{lo2:x}")

    symtab = next((h for h in headers if h["type"] == 2), None)  # SHT_SYMTAB
    symbols, values, externals, commons = {}, [], {}, []
    end = max((hi for _, hi, _ in spans), default=object_base)
    external = -(-(end + EXTERNAL_GAP) // EXTERNAL_GAP) * EXTERNAL_GAP
    if symtab is not None:
        names = headers[symtab["link"]]["offset"]
        for k in range(symtab["size"] // symtab["entsize"]):
            off = symtab["offset"] + k * symtab["entsize"]
            if is64:
                name, info, _, shndx, value, size = struct.unpack_from("<IBBHQQ", data, off)
            else:
                name, value, size, info, _, shndx = struct.unpack_from("<IIIBBH", data, off)
            text = data[names + name:data.index(b"\0", names + name)].decode() if name else ""
            if shndx == _SHN_UNDEF:
                address = None
                if text:
                    address = externals.get(text)
                    if address is None:
                        if external >= address_limit:
                            raise ObjectError(f"{path}: no address for external symbol {text} in the ELF address space")
                        address = externals[text] = external
                        external += EXTERNAL_GAP
            elif shndx == _SHN_ABS:
                address = value
            elif shndx == _SHN_COMMON:
                commons.append((text, size, max(value, 1)))
                address = None  # placed below, after every section
            elif shndx in placed:
                address = placed[shndx]["address"] + value
            else:
                address = None  # a section that is not loaded
            values.append([text, address, shndx])
            kind = info & 0xF
            named = text and not text.startswith(("$", ".L"))  # not a mapping symbol or local label
            if named and address is not None and kind in (0, 1, 2) and shndx != _SHN_UNDEF:
                symbols.setdefault(text, address)
    if commons:  # common symbols: zeroed storage after the externals
        cursor = external
        for text, size, align in commons:
            cursor = -(-cursor // align) * align
            if cursor >= address_limit or cursor + size > address_limit:
                raise ObjectError(f"{path}: COMMON {text} exceeds the ELF address space")
            placed[f"COMMON {text}"] = {"name": f"COMMON {text}", "address": cursor, "data": bytearray(size),
                                        "exec": False}
            for row in values:
                if row[0] == text and row[2] == _SHN_COMMON:
                    row[1] = cursor
            symbols.setdefault(text, cursor)
            cursor += size

    image = _Image(placed)
    applied, skipped = {}, {}
    for h in headers:
        if h["type"] == 9 and h["info"] in placed:  # SHT_REL
            raise ObjectError(f"{path}: {h['name']} holds REL relocations; RISC-V objects use RELA")
        if h["type"] != 4 or h["info"] not in placed:  # SHT_RELA of a placed section
            continue
        if h["size"] and placed[h["info"]]["exec"] and not allow_executable_relocations:
            raise ObjectError(f"{path}: relocation against an executable section")
        _relocate(path, h, data, is64, placed, image, values, applied, skipped)

    segments = [(s["address"], s["data"], s["name"]) for s in placed.values()]
    code = sorted((s["address"], s["address"] + len(s["data"])) for s in placed.values() if s["exec"])
    return Program(str(path), hashlib.sha256(data).hexdigest(), "object", segments, symbols, code=code,
                   externals={a: n for n, a in externals.items()},
                   placement={s["name"]: s["address"] for s in placed.values()},
                   relocations={"applied": dict(sorted(applied.items())), "skipped": dict(sorted(skipped.items()))})


def _relocate(path, rela, data, is64, placed, image, values, applied, skipped) -> None:
    """Apply one RELA section to the section it relocates."""
    index = rela["info"]
    section = placed[index]
    entries = []
    for k in range(rela["size"] // rela["entsize"]):
        off = rela["offset"] + k * rela["entsize"]
        if is64:
            offset, info, addend = struct.unpack_from("<QQq", data, off)
            sym, kind = info >> 32, info & 0xFFFFFFFF
        else:
            offset, info, addend = struct.unpack_from("<IIi", data, off)
            sym, kind = info >> 8, info & 0xFF
        entries.append((offset, kind, sym, addend))

    def where(offset, kind):
        name = _REL.get(kind) or _SKIPPED.get(kind) or _REFUSED.get(kind, (f"relocation type {kind}",))[0]
        return f"{path}: {name} at {section['name']}+0x{offset:x}"

    def symbol_value(offset, kind, sym):
        name, address, _ = values[sym]
        if address is None:
            raise ObjectError(f"{where(offset, kind)} refers to {name or 'a section'}, which is not placed")
        return address

    hi20 = {}  # address of an auipc -> the pc-relative value its R_RISCV_PCREL_HI20 carries
    for offset, kind, sym, addend in entries:
        if kind == 23:
            p = section["address"] + offset
            hi20[p] = symbol_value(offset, kind, sym) + addend - p
    for offset, kind, sym, addend in entries:
        if kind in _SKIPPED:
            skipped[_SKIPPED[kind]] = skipped.get(_SKIPPED[kind], 0) + 1
            continue
        if kind in _REFUSED:
            name, needs = _REFUSED[kind]
            raise ObjectError(f"{where(offset, kind)}: needs {needs}, which a lift of an object does not build")
        if kind not in _REL:
            raise ObjectError(f"{where(offset, kind)}: not a relocation the object lift knows")
        p = section["address"] + offset
        s = symbol_value(offset, kind, sym)
        v = s + addend
        get, put = (lambda size: image.get(index, offset, size)), (lambda size, x: image.put(index, offset, size, x))
        if kind == 1 or kind == 56:
            put(4, v)
        elif kind == 2:
            put(8, v)
        elif kind in (16, 17, 44, 45):
            rel = v - p
            bits = {16: 13, 17: 21, 44: 9, 45: 12}[kind]
            if rel & 1 or not _fits(rel, bits):
                raise ObjectError(f"{where(offset, kind)}: offset {rel:#x} to {values[sym][0] or 'its target'} does "
                                  f"not fit; place the sections closer")
            if kind == 16:
                put(4, _b_type(get(4), rel))
            elif kind == 17:
                put(4, _j_type(get(4), rel))
            elif kind == 44:
                put(2, _cb_type(get(2), rel))
            else:
                put(2, _cj_type(get(2), rel))
        elif kind in (18, 19):
            rel = v - p
            if not _fits(rel + 0x800, 32):
                raise ObjectError(f"{where(offset, kind)}: offset {rel:#x} does not fit an auipc and jalr pair")
            put(4, _u_type(get(4), rel))
            jalr = image.get(index, offset + 4, 4)
            image.put(index, offset + 4, 4, _i_type(jalr, rel - (((rel + 0x800) >> 12) << 12)))
        elif kind == 23:
            put(4, _u_type(get(4), v - p))
        elif kind in (24, 25):
            target = hi20.get(v)  # the symbol labels the auipc whose R_RISCV_PCREL_HI20 this completes
            if target is None:
                raise ObjectError(f"{where(offset, kind)}: no R_RISCV_PCREL_HI20 at 0x{v:x} to pair with")
            lo = target - (((target + 0x800) >> 12) << 12)
            put(4, (_i_type if kind == 24 else _s_type)(get(4), lo))
        elif kind == 26:
            if not _fits(v + 0x800, 32 if is64 else 33):
                raise ObjectError(f"{where(offset, kind)}: 0x{v:x} is out of reach of lui (medlow code); "
                                  f"place the sections below 2 GiB or compile with -mcmodel=medany")
            put(4, _u_type(get(4), v))
        elif kind == 27:
            put(4, _i_type(get(4), v - (((v + 0x800) >> 12) << 12)))
        elif kind == 28:
            put(4, _s_type(get(4), v - (((v + 0x800) >> 12) << 12)))
        elif kind in (33, 34, 35, 36):
            size = {33: 1, 34: 2, 35: 4, 36: 8}[kind]
            put(size, get(size) + v)
        elif kind in (37, 38, 39, 40):
            size = {37: 1, 38: 2, 39: 4, 40: 8}[kind]
            put(size, get(size) - v)
        elif kind == 52:
            put(1, (get(1) & 0xC0) | ((get(1) - v) & 0x3F))
        elif kind == 53:
            put(1, (get(1) & 0xC0) | (v & 0x3F))
        elif kind == 54:
            put(1, v)
        elif kind == 55:
            put(2, v)
        elif kind in (57, 59):
            put(4, v - p)
        applied[_REL[kind]] = applied.get(_REL[kind], 0) + 1
