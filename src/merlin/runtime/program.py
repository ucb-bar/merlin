"""Publish a program and its loader contract without interpreting accelerator instructions."""

import json
import struct
from pathlib import Path

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.infra.processes import run
from merlin.runtime.artifact import llvm_tool

SCHEMA = "merlin.program.v1"


def flat_image(data: bytes, *, limit=512 << 20):
    """Flatten a static, identity-mapped ELF. Gaps are padding, never implicit writes."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] not in (1, 2) or data[5:7] != b"\x01\x01":
        raise ValueError("expected a little-endian ELF32 or ELF64 program")
    wide = data[4] == 2
    header = struct.unpack_from("<16sHHIQQQIHHHHHH" if wide else "<16sHHIIIIIHHHHHH", data)
    kind, arch, version, entry, table = header[1:6]
    size, count = header[9:11]
    layout = struct.Struct("<IIQQQQQQ" if wide else "<IIIIIIII")
    if kind != 2 or version != 1 or size != layout.size or table + count * size > len(data):
        raise ValueError("expected an executable with a valid program table")
    segments = []
    for index in range(count):
        row = layout.unpack_from(data, table + index * size)
        if row[0] in (2, 3):
            raise ValueError("dynamic loading is unsupported for flat programs")
        if row[0] != 1:
            continue
        if wide:
            _, flags, offset, address, physical, stored, memory, _ = row
        else:
            _, offset, address, physical, stored, memory, flags, _ = row
        if (address != physical or stored > memory or offset + stored > len(data)
                or address + memory > 1 << (64 if wide else 32)):
            raise ValueError("invalid or relocated load segment")
        if memory:
            segments.append((address, offset, stored, memory, flags))
    segments.sort()
    if not any(a <= entry < a + n and flags & 1 for a, _, n, _, flags in segments):
        raise ValueError("entry is outside initialized executable bytes")
    base = end = segments[0][0]
    image, rows = bytearray(), []
    for address, offset, stored, memory, flags in segments:
        if address < end or address + memory - base > limit:
            raise ValueError("overlapping or oversized program address span")
        end = address + memory
        start = address - base
        if stored:
            image.extend(bytes(start - len(image)))
            image.extend(data[offset:offset + stored])
        rows.append(dict(address=address, offset=start, bytes=stored, zero_fill=memory - stored, flags=flags))
    return bytes(image), dict(base=base, entry=entry, machine=arch, bits=64 if wide else 32, segments=rows)


def publish(directory: Path, receipt: Path, *, design=None, elf=None):
    """One envelope for device images and linked hosts. Preserve each original ABI."""
    directory.mkdir(parents=True, exist_ok=True)
    record = json.loads(receipt.read_bytes())
    binary, abi = directory / "program.bin", directory / "abi.json"
    if "device_image" in record:
        from merlin.runtime.device_image import load_image

        if elf or design is None:
            raise ValueError("a device program needs its design and cannot take a host ELF")
        image = load_image(receipt, design)
        description = image.record["device_image"]
        binary.write_bytes(image.code)
        abi.write_bytes((receipt.parent / description["abi"]).read_bytes())
        if sha256_file(abi) != description["abi_sha256"]:
            raise ValueError("device ABI changed during publication")
        info = dict(execution="device", format=description["format"], design_sha256=design.sha256,
                    isa_sha256=description["isa_sha256"], input_sha256=record["input_sha256"])
    else:
        if elf is None or not record.get("abi"):
            raise ValueError("a host program needs a linked executable and declared ABI")
        data = elf.read_bytes()
        code, mapping = flat_image(data)
        binary.write_bytes(code)
        write_pretty_json(abi, {"call_abi": record["abi"], "bindings": record.get("program_bindings", {})})
        linked = directory / "program.elf"
        linked.write_bytes(data)
        listing = run([llvm_tool("llvm-objdump"), "-d", linked], timeout=120)
        (directory / "program.asm").write_text(listing.output.replace(str(linked), linked.name, 1))
        if mapping["machine"] == 243 and mapping["bits"] == 64:
            table = run([llvm_tool("llvm-nm"), "--defined-only", linked], timeout=120)
            symbols = {fields[2]: int(fields[0], 16) for line in table.output.splitlines()
                       if len(fields := line.split()) == 3 and fields[2] in ("tohost", "fromhost")}
            if symbols:
                mapping["htif"] = symbols
        write_pretty_json(directory / "load-map.json", mapping)
        info = dict(execution="host", format="flat", elf_sha256=sha256_bytes(data),
                    load_map_sha256=sha256_file(directory / "load-map.json"), assembly="disassembly")
    info.update(schema=SCHEMA, binary_sha256=sha256_file(binary), abi_sha256=sha256_file(abi),
                compile_sha256=sha256_file(receipt))
    write_pretty_json(directory / "program.json", info)
    return info
