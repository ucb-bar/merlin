"""Pinned Vortex RV32 single-core memory and local blocking-barrier examples.

The subprocess determines all requests and barrier state. This harness supplies
aligned little-endian backing words and applies each accepted byte-enable once.
It makes no choice of winner for races and no assumption about MMIO values.
"""
import subprocess

REVISION = "8fe341a36ec1b58c81cd0f256fe91bde43282093"
WORD = 0xFFFFFFFF
S = 0xDFF80000
G = 0x23450
T = 0xDFF40000
MIXED = [S, G, 0xDEADBEEF, T]
PAYLOAD = [0x8001FF00, 0x7F8234FF, 0xA55A80F0, 0xFF40A57F]
OP = {"LB": 0, "LH": 1, "LW": 2, "LBU": 4, "LHU": 5, "SB": 0, "SH": 1, "SW": 2, "LD": 3, "SD": 3}


def cases():
    # The first two groups share memory. All other groups are independent.
    yield "publish", "SW", -16, 11, MIXED
    yield "consume", "LW", 2047, 11, [T, S, 0xDEADBEEF, G]
    for op in ("LB", "LBU", "SB"):
        yield f"{op}-striped", op, -2048, 15, [S + t for t in range(4)]
    for op in ("LH", "LHU", "SH"):
        yield f"{op}-striped", op, 2047, 15, [S, S + 2, G, G + 2]
    yield "multicast", "LW", 4, 15, [S] * 4
    yield "race", "SW", -4, 5, [S, G, S, T]
    yield "wrap", "LW", -4, 15, [0xFFFFFFFC, 0, 0x10000, G]
    yield "shared-bounds", "LW", 4, 15, [S - 4, S, S + 16380, S + 16384]
    yield "io-bounds", "LW", 0, 15, [0x3C, 0x40, 0xFFFC, 0x10000]
    for op in ("LD", "SD"):
        yield f"{op}-rv32", op, 0, 11, MIXED
    for op, low in (("LB", 3), ("LHU", 2), ("LW", 0), ("SW", 0)):
        for i in range(4):
            yield f"{op}-stack-{i}", op, 1, 15, [T + 16384 * (4 * i + t) + low for t in range(4)]


def memory_case(exe, name, op, offset, mask, desired, previous=None):
    disp = offset & 0xFFF
    is_store = op.startswith("S")
    packed = (0x23 | 2 << 20 | (disp & 31) << 7 | (disp >> 5) << 25
              if is_store else 0x03 | 3 << 7 | disp << 20)
    word = packed | 1 << 15 | OP[op] << 12
    base = [(addr - offset) & WORD for addr in desired]
    before = [0xCAFE0000 + i for i in range(4)]
    result = {"case": name, "op": op, "word": word, "offset": offset, "mask": mask, "x1": base, "x2": PAYLOAD,
                  "x3_before": before, "memory_before": [], "lanes": []}
    def run(data):
        fields = [word, mask, *(x for row in zip(base, PAYLOAD, data, strict=True) for x in row)]
        cmd = "memory " + " ".join(map(str, fields)) + "\n"
        reply = subprocess.run([exe], input=cmd, check=False, text=True, capture_output=True, timeout=3)
        if reply.returncode < 0 and "misaligned memory access" in reply.stdout:
            return "misaligned", []
        reply.check_returncode()
        status, *values = reply.stdout.split()
        lanes = []
        for i in range(0, len(values), 7):
            tid, lin, addr, space, size, enable, value = values[i:i + 7]
            lanes.append({"tid": int(tid), "linear": int(lin), "address": int(addr), "space": space,
                              "size": int(size), "byte_enable": int(enable), "value": int(value)})
        return status, lanes

    status, lanes = run([0] * 4)
    if status in ("illegal", "misaligned"):
        return dict(result, status=status)
    words = dict(previous or [])
    data = [0] * 4
    for lane in lanes:
        key = lane["address"] & ~3
        if lane["space"] == "io":
            continue
        words.setdefault(key, 0x80FF7F01 if lane["space"] == "shared" else 0x018080FE)
        data[lane["tid"]] = words[key]
    status, lanes = run(data)
    result.update(memory_before=rows(words), lanes=lanes)
    if any(lane["space"] == "io" for lane in lanes):
        for lane in lanes:
            if lane["space"] == "io":
                del lane["value"]
        return dict(result, status="address_only")
    occupied = set()
    after = before.copy()
    for lane in lanes:
        addr, value = lane["address"], lane["value"]
        if not is_store:
            after[lane["tid"]] = value
            continue
        key = addr & ~3
        for i in range(4):
            if lane["byte_enable"] & (1 << i):
                if key + i in occupied:
                    return dict(result, status="overlap")
                occupied.add(key + i)
                byte = value >> ((i - addr % 4) * 8) & 255
                words[key] = (words[key] & ~(255 << (8 * i))) | byte << (8 * i)
    return dict(result, status=status, x3_after=after, memory_after=rows(words))


def rows(words):
    return [[key, word] for key, word in sorted(words.items())]


def barrier_cases(exe):
    # The raw ID 0x201 is CTA slot 1 barrier 2. Only the last two bits select
    # the CTA. The 5 readiness bits exercise the single LSU block independently.
    script = [(0x201, 2, 0, 31 ^ (1 << bit)) for bit in range(5)]
    script.extend([(0x201, 2, 0, 31), (0x201, 2, 1, 27), (0x201, 2, 1, 31),
                   (0x201, 2, 1, 31), (0x200, 2, 2, 31), (0x201, 2, 0, 31),
                   (0x200, 2, 3, 31), (0x701, 1, 0, 31), (4, 2, 0, 31), (0x800, 2, 0, 31)])
    lines = "".join(f"bar {a} {b} {w} {ready}\n" for a, b, w, ready in script)
    reply = subprocess.run([exe], text=True, input=lines, capture_output=True, timeout=3, check=True)
    for (a, b, w, ready), line in zip(script, reply.stdout.splitlines(), strict=True):
        status, *fields = line.split()
        result = {"word": 0x0020C00B, "rs1": a, "rs2": b, "wid": w, "ready": ready}
        if status == "noncanonical":
            yield dict(result, status=status, rtl_index=int(fields[0]), simx_index=int(fields[1]))
        else:
            index, blocked, count, phase, wait, release = map(int, fields)
            yield dict(result, status=status, index=index, blocked=bool(blocked), count=count,
                       phase=phase, wait_mask=wait, release_mask=release)


def generate(exe):
    memory = []
    for case in cases():
        previous = memory[0]["memory_after"] if case[0] == "consume" else None
        memory.append(memory_case(exe, *case, previous=previous))
    memory.append(memory_case(exe, "active-hole", "SW", -16, 15, MIXED))
    return {"revision": REVISION, "memory": memory, "barriers": list(barrier_cases(exe))}
