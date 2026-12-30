"""Run independent, self-checking RV64 riscv-tests harnesses in one boot.

Only the evaluator uses this loader. Every input ELF is embedded byte for byte.
Install its load image at the original addresses, then call the checked main
using the guest's own stack, TLS, trap handler and HTIF. The loader never enters
the guest's warm-up or measurement window. Device state is shared across calls.
"""

from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from merlin.common.digest import is_sha256, sha256_bytes, sha256_file
from merlin.infra.disassembly import assembly, instruction_line
from merlin.oot.engines import MARKER
from merlin.runtime.program import flat_image
from merlin.runtime.toolchain import Tools

_BASE = 0x80000000
_STACK = 128 * 1024  # riscv-tests benchmarks/common/crt.S, STKSHIFT
_MAX_SIZE = 512 << 20
_TAG = "merlin-sequence"
_MAILBOXES = {"tohost": _BASE + 4096, "fromhost": _BASE + 4160}


def _symbols(tools, path):
    nm = tools.bin / "riscv64-unknown-elf-nm"
    text = subprocess.check_output([nm, "--defined-only", path], text=True)
    return {name: int(address, 16) for line in text.splitlines()
            if len(fields := line.split()) == 3 for address, _, name in [fields]}


def _frame(tools, path):
    """Recover the stack adjustment at the direct call to main in riscv-tests."""
    dump = tools.bin / "riscv64-unknown-elf-objdump"
    text = subprocess.check_output([dump, "--disassemble=_init", path], text=True)
    depth = 0
    for line in text.splitlines():
        if instruction := instruction_line(line):
            op, args = assembly(instruction[1])
            if args.startswith("sp,"):
                if op != "addi" or not args.startswith("sp,sp,"):
                    raise ValueError("unsupported startup stack adjustment")
                depth -= int(args.split(",")[2])
            if op == "jal" and args.endswith(" <main>") and 0 < depth < _STACK and depth % 16 == 0:
                return depth
    raise ValueError("expected riscv-tests startup with a direct call to main")


def _guest(tools, path, digest):
    raw = path.read_bytes()
    if sha256_bytes(raw) != digest:
        raise ValueError("changed sequence input")
    _, layout = flat_image(raw, limit=_MAX_SIZE)
    symbols = _symbols(tools, path)
    required = {"_end", "main", "printstr", "tohost_exit", "__global_pointer$", "trap_entry",
                "_tdata_begin", "_tdata_end", "_tbss_end"}
    if (layout["bits"] != 64 or layout["machine"] != 243 or layout["entry"] != _BASE
            or layout["base"] != _BASE or not required <= symbols.keys()
            or any(symbols.get(k) != v for k, v in _MAILBOXES.items())
            or symbols["_tdata_begin"] != symbols["_tdata_end"]):
        raise ValueError("expected a static RV64 riscv-tests guest with zero-initialized TLS")
    tp = (symbols["_end"] + 63) & -64
    frame = _frame(tools, path)
    if (tp < max(s["address"] + s["bytes"] + s["zero_fill"] for s in layout["segments"])
            or not 0 <= symbols["_tbss_end"] - symbols["_tdata_begin"] < _STACK - frame):
        raise ValueError("invalid guest stack or TLS")
    for name in ("main", "printstr", "tohost_exit", "trap_entry"):
        if not any(s["address"] <= symbols[name] < s["address"] + s["bytes"] and s["flags"] & 1
                   for s in layout["segments"]):
            raise ValueError(f"guest {name} is outside executable storage")
    # flat_image checks the program header table, load bounds and identity mapping.
    table, = struct.unpack_from("<Q", raw, 32)
    count, = struct.unpack_from("<H", raw, 56)
    segments = []
    for i in range(count):
        kind, _, offset, address, _, size, _, _ = struct.unpack_from("<II6Q", raw, table + 56 * i)
        if kind == 1 and size:
            if (address | offset) % 8:
                raise ValueError("unaligned sequence input")
            segments.append((offset, address, size))
    return symbols, tp, frame, segments


def _call(i, digest, guest):
    symbols, tp, frame, segments = guest
    code = [f"  li a0, {_BASE}", f"  li a1, {tp + _STACK}", "  call zero_guest"]
    for offset, address, size in segments:
        code.extend([f"  la a0, blob{i}+{offset}", f"  li a1, {address}", f"  li a2, {size}", "  call restore"])
    code.append(f"""
  fence rw,rw
  fence.i
  li gp, {symbols['__global_pointer$']}
  li tp, {tp}
  li sp, {tp + _STACK - frame}
  li t0, {symbols['trap_entry']}
  csrw mtvec, t0
  csrw fcsr, zero
  la a0, begin{i}
  li t0, {symbols['printstr']}
  jalr t0
  li a0, 0
  li a1, 0
  li t0, {symbols['main']}
  jalr t0
  fence rw,rw
  beqz a0, 1f
  li t0, {symbols['tohost_exit']}
  jr t0
1:
  la a0, end{i}
  li t0, {symbols['printstr']}
  jalr t0
  .pushsection .rodata
begin{i}: .asciz "{_TAG} begin {i} {digest}\\n"
end{i}: .asciz "{_TAG} end {i} {digest}\\n"
  .balign 8
  .globl blob{i}
blob{i}: .incbin "{i}.elf"
  .popsection
""")
    return "\n".join(code)


def link(inputs, out, *, tools=None):
    """Link ordered (ELF, SHA-256) pairs. Refuse unsupported memory maps."""
    tools = tools or Tools.find()
    inputs = list(inputs)
    if not inputs or sum(p.stat().st_size for p, _ in inputs) > _MAX_SIZE:
        raise ValueError("empty or oversized sequence")
    with TemporaryDirectory(prefix="merlin-sequence-") as tmp:
        root = Path(tmp)
        guests = []
        for i, (path, digest) in enumerate(inputs):
            dest = root / f"{i}.elf"
            dest.write_bytes(path.read_bytes())
            guests.append(_guest(tools, dest, digest))
        start = (max(tp for _, tp, _, _ in guests) + _STACK + 4095) & -4096
        if start + sum(p.stat().st_size for p, _ in inputs) > _BASE + _MAX_SIZE:
            raise ValueError("sequence exceeds the loader memory budget")
        (root / "layout.ld").write_text(f"""
ENTRY(_start)
SECTIONS {{
  . = {_BASE};
  .boot : {{ *(.boot) }}
  tohost = {_MAILBOXES['tohost']};
  fromhost = {_MAILBOXES['fromhost']};
  . = {start};
  .text : {{ *(.text) *(.rodata) }}
}}
""")
        source = Path(__file__).with_name("sequence.S").read_text()
        source += "\n".join(_call(i, digest, guests[i]) for i, (_, digest) in enumerate(inputs))
        source += f"\n li a0, 0\n li t0, {guests[-1][0]['tohost_exit']}\n jr t0\n"
        (root / "loader.S").write_text(source)
        image = root / "sequence.elf"
        # GCC's single-step link embeds a random ccXXXXXX.o STT_FILE name.
        # The reviewed ELF must be reproducible byte for byte in a fresh directory.
        compiler = [tools.cc, "-march=rv64gc", "-mabi=lp64d"]
        subprocess.run([*compiler, "-c", "loader.S", "-o", "loader.o"],
                       cwd=root, check=True, env=tools.compile_env())
        subprocess.run([*compiler, "-nostdlib", "-static",
                        "-Wl,-T,layout.ld,--no-relax,--build-id=none", "-o", image, "loader.o"],
                       cwd=root, check=True, env=tools.compile_env())
        symbols = _symbols(tools, image)
        raw = image.read_bytes()
        data, layout = flat_image(raw, limit=_MAX_SIZE)
        if layout["entry"] != _BASE or layout["segments"][-1]["address"] != start:
            raise ValueError("invalid sequence layout")
        for i, (path, digest) in enumerate(inputs):
            offset = symbols[f"blob{i}"] - _BASE
            if sha256_bytes(data[offset:offset + path.stat().st_size]) != digest:
                raise ValueError("sequence embedding changed a frozen guest")
        out.write_bytes(raw)
        return sha256_file(out)


def timings(log, digests):
    """Require exactly one bounded positive measurement per expected guest, in order."""
    lines = [line.strip() for line in log.splitlines() if _TAG in line or MARKER in line]
    if not digests or len(lines) != 3 * len(digests):
        raise ValueError("missing, extra or failed guest in sequence")
    values = []
    for i, digest in enumerate(digests):
        begin, result, end = lines[3*i:3*i+3]
        prefix = f"{MARKER} cycles="
        cycles, sep, rest = result.removeprefix(prefix).partition(" mismatches=")
        if (not is_sha256(digest) or begin != f"{_TAG} begin {i} {digest}" or end != f"{_TAG} end {i} {digest}"
                or not result.startswith(prefix) or not sep or rest != "0" or not cycles.isdecimal()
                or not 0 < int(cycles) < 2**64):
            raise ValueError(f"invalid or out-of-order result at sequence index {i}")
        values.append(int(cycles))
    return values


def partition(rows, slots):
    """Balance estimated work without changing the comparison roster or dropping slow cases."""
    if type(slots) is not int or slots < 1 or not rows:
        raise ValueError("need a nonempty panel and at least one slot")
    slots = min(slots, len(rows))
    loads = [0] * slots
    lanes = [[] for _ in loads]
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]["model_cycles"]):
        slot = min((s for s in range(slots) if len(lanes[s]) < (len(rows) + slots - 1) // slots),
                   key=lambda s: (loads[s], s))
        lanes[slot].append(i)
        loads[slot] += rows[i]["model_cycles"]
    return [sorted(lane) for lane in lanes]
