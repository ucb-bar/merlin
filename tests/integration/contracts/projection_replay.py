"""Run the captured physical operands on the functional engine and collect committed commands."""

import os
import re
import subprocess
import sys
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.infra.spike_log import commit, memory_write, register_writes
from merlin.oot.engines import Job, select
from merlin.runtime.toolchain import Tools

FIXTURES = Path(__file__).with_name("row_reference")


def symbols(tool, elf):
    lines = subprocess.check_output([tool, "-S", elf], text=True).splitlines()
    return {fields[-1]: (int(fields[0], 16), int(fields[1], 16) if len(fields) == 4 else 0)
            for line in lines if len(fields := line.split()) in (3, 4)}


def _issuer(root, folder, env, step, corrupt):
    for rel, digest in {
        "mx/mxtests.py": "cb89de736204a0aa406b0faa3a2a9564101e18cb3128796cd1f3970b65a078e9",
        "mx/include/mx_native.h": "b949357decebdc05d4cb4da912b850d569567113bc1b3ffed93a02694fabbfdd",
        "mx/include/mx_types.h": "5ceed2139ade8cf1a6637265b81e40c401f67c364c20d46c641bec4b67f70932",
        "include/gemmini.h": "269c09d9cd73dfa70ae19f641aa7a7ce8e85b90c369190acb0032c9473874dad",
    }.items():
        assert sha256_file(root / rel) == digest
    hardware = subprocess.check_output([sys.executable, "-B", root / "mx/mxtests.py", "--hw",
                                        env["GEMMINI_PARAMS"], "params"])
    (folder / "include").mkdir()
    (folder / "include/gemmini_params.h").write_bytes(hardware)
    return [FIXTURES / "Projection.c", f"-DSTEP={step}", f"-DBAD={int(corrupt)}",
            "-iquote", folder, "-iquote", root / "mx", f"-I{root}"]


def _commits(command, env, elf, symbols, tile):
    """Keep register inputs at issue. Capture the host stores supplying each scale vector."""
    start, size = symbols.get("forward", (0, 0))
    assert bool(size) == tile
    regs, stores, trace, calls = {0: 0}, {}, [], 0
    console = elf.with_suffix(".log")
    with console.open("w") as output, subprocess.Popen(
        ["timeout", "150", *command], cwd=elf.parent, env=env, stdout=output,
        stderr=subprocess.PIPE, text=True
    ) as process:
        for line in process.stderr:
            if not line.startswith("core "):
                output.write(line)
                continue
            row = commit(line)
            if row is None:
                continue
            if row.pc == start:
                calls += 1
                stores.clear()
            inside = start <= row.pc < start + size
            if inside and (store := memory_write(row.effects)):
                stores[store[0]] = store[1]
            word = row.word
            opcode = word & 127
            if opcode == 123 or (inside and opcode == 15):
                assert inside == tile
                args = [regs[(word >> offset) & 31] for offset in (15, 20)] if opcode == 123 else []
                stack = regs.get(2)
                entry = {"pc": row.pc, "word": word, "args": args, "call": calls - 1, "sp": stack}
                if inside and args and args[0] == stack and stack in stores:
                    entry["gather"] = [stores.pop(stack + i) for i in range(16)]
                trace.append(entry)
            regs.update(register_writes(row.effects))
        status = process.wait()
    assert status == int(elf.stem == "corrupt"), console
    return trace, console.read_text()


def execute(folder, data, reference, name, *, obj=None, step=0):
    tools = Tools.find()
    engine = select("mx_gemmini", engine="spike-mx")
    assert engine.engine_build["pinned"]
    elf = folder / f"{name}.elf"
    env = engine.engine.env(Job(elf, folder, "mx_gemmini", None))
    assert "GEMMINI_MODE" not in env
    rt = Path(os.environ["MERLIN_EXT_CHIPYARD"]) / "generators/gemmini/software/gemmini-rocc-tests"
    corrupt = name == "corrupt"
    if obj is None:
        sources = _issuer(Path(os.environ["MERLIN_TEST_MX_CHAIN"]).resolve(), folder, env, step, corrupt)
        labels = ("xcodes", "weights", "xscale", "wscale", "gold")
    else:
        sources = [FIXTURES / "ProjectionTiles.c", obj]
        labels = ("A16", "B16", "Y16", "RED16", "A32", "B32", "Y32", "RED32", "target")
    asm = folder / "data.S"
    with asm.open("w") as f:
        print(".data", file=f)
        for label in labels:
            path = data / f"{label}.bin"
            assert sha256_file(path) == reference["buffers"][label]
            print(f'.balign 128\n.globl {label}\n{label}: .incbin "{path}"', file=f)
    assert sha256_file(rt / "rocc-software/src/xcustom.h") == (
        "9582eb00cee774e4680fde6408a0d607bba85196a0a4fd803f7b7ddd801aad69"
    )
    error = tools.link([*sources, asm, "-DBAREMETAL=1", "-DMULTITHREAD=1", f"-I{rt}"], elf)
    assert not error, error
    nm = tools.cc.with_name("riscv64-unknown-elf-nm")
    table = symbols(nm, elf)
    if obj is not None:
        code = folder / "code.bin"
        subprocess.run([tools.cc.with_name("riscv64-unknown-elf-objcopy"), "--only-section=.text", "-O",
                        "binary", obj, code], check=True)
        original = obj.parent / "shared_rhs.elf"
        assert table["forward"][1] == symbols(nm, original)["forward"][1] == code.stat().st_size
        for executable in (elf, original):
            assert executable.read_bytes().count(code.read_bytes()) == 1
    command = list(engine.engine.command(tools, elf))
    if not corrupt:
        command.insert(1, "--log-commits")
    trace, console = _commits(command, env, elf, table, obj is not None)
    receipt = folder / "trace.json"
    write_pretty_json(receipt, trace)
    pins = {"engine": engine.engine_build, "elf": sha256_file(elf), "trace": sha256_file(receipt)}
    return trace, console, {key: address for key, (address, _) in table.items()}, pins


def check_full(trace, console, addr, step, expected):
    """Eight physical issue commands per launch. Resolve operands from the linked symbol table."""
    assert (f"FULL step={step} nc=512 loops={8192 // step} bad={int(bool(expected))} "
            f"err=0 compared=65536 mismatch={len(expected)} outside=0") in console
    observed = [[int(i), int(j), int(a, 16), int(b, 16)] for i, j, a, b in
                re.findall(r"first (\d+) (\d+) actual=(\w+) gold=(\w+)", console)]
    assert observed == expected
    if expected:
        assert not trace
        return
    pitch = 64 if step == 64 else 2048
    commands = [(7, 0, 0), (0, 114692, 1 << 48), (0, 1048833, pitch), (0, 1048841, 2048), (0, 2, 4096)]
    launches = 0
    for n in range(0, 2048, 512):
        for k in range(0, 2048, step):
            half = 1 + launches % 2
            a = addr["blocked"] + k * 32 if step == 64 else addr["xcodes"] + k
            c = addr["result"] + n * 2 if k + step == 2048 else 0
            commands.extend([
                (31, addr["xscale"] + k, addr["wscale"] + (k // 32) * 2048 + n),
                (32, 32, 2048), (9, 0, (step // 16) << 32 | 32 << 16 | 2),
                (10, a, addr["weights"] + k * 2048 + n), (11, 0, c),
                (12, pitch, 2048), (13, 0, 2048), (8, half << 18 | half << 16 | int(k > 0), 0),
            ])
            launches += 1
    assert [(r["word"] >> 25, *r["args"]) for r in trace] == commands
