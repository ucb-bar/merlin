"""Execute the pinned OPU kernel on a reconstructed BME-family Spike model.

The release header and the deployed RTL are not available. Derive
the test ABI independently of Merlin's tile encoding and compare the actual
commit log, including live VL, vector inputs and scalar row selection.
"""

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from merlin.verification.tiles import TileTrace
from merlin.verification.vector_registers import LengthUpdate, VectorFile, VectorState
from tests.integration.contracts.test_matrix_words import records
from tests.integration.contracts.test_native_streams import pinned
from tests.integration.contracts.test_native_tiles import geometry

PINS = Path("examples/designs/kodiak/provenance/sources.json")
DRIVER = Path(__file__).parent / "tile_reference/driver.c"


def recorded_sources(out, reference, decoder):
    """Read the files the Kodiak source record lists at its Merlin revision and check their digests.

    The record's deployment pin is compared as text only; nothing here verifies the deployment.
    """
    saved = reference["merlin"]
    texts = {}
    for path, digest in saved["sha256"].items():
        data = subprocess.check_output(["git", "show", f"{saved['revision']}:{path}"])
        assert hashlib.sha256(data).hexdigest() == digest
        if "/baremetal/" in path:
            (out / Path(path).name).write_bytes(data)
        else:
            texts[Path(path).name] = data.decode()
    manifest = texts["SPECTFORMER_R5_SOURCE.md"]
    assert "e16a301d261fa4b5a374eb7069b78107a8c9aefb" in manifest
    files = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", manifest)
    assert len(files) == 4
    for path, digest in files:
        assert hashlib.sha256((decoder / path).read_bytes()).hexdigest() == digest
    assert "ea373800169ce7bbb9ca27ececf74101a7caf9d5" in texts["hardware_pins.yaml"]


def headers(out, package, kernel, decoder):
    model = yaml.safe_load((package / "spike/model.yaml").read_bytes())
    units = yaml.safe_load((kernel / "contracts/matrix_units.yaml").read_bytes())["units"]
    opcodes = records(decoder)
    config = yaml.safe_load((kernel / "contracts/overlay.yaml").read_bytes())
    extension = model["extension_name"]
    assert extension == config["runner"]["spike_extension"]["extension_name"]
    widths = model["datapath"]
    params = (decoder / widths["source"]).read_text()
    patch = (package / "firesim/01-saturn-OPUConfigs.patch").read_text()
    geometry = patch.split("+class " + config["rtl_source"]["config"] + " extends Config(")[1].split("WithKodiakBase")[0]
    vlen, dlen = re.search(r"WithShuttleVectorUnit\((\d+), (\d+),", geometry).groups()
    definitions = {"EXT_NAME": extension, "EXT_NAME_STR": json.dumps(extension), "VLEN": vlen, "DLEN": dlen,
                   "CONFIG": json.dumps(config["rtl_source"]["config"])}
    for name, field in {**widths["params_fields"], "max_lmul": widths["max_lmul_def"]}.items():
        definitions[name.upper()] = re.search(rf"\b{field}\b(?: : Int)?\s*=\s*(\d+)", params)[1]
    api = [
        "#include <stddef.h>", "#include <stdint.h>",
        ("#define OPU_KERNEL(fn) void fn(int32_t *c, const int8_t *at, const int8_t *b, "
        "const int32_t *bias, size_t m, size_t n, size_t k)"),
        "#define OPU_STR_(a) #a", "#define OPU_STR(a) OPU_STR_(a)", '#define OPU_REG(a) "x" OPU_STR(a)',
        f'#define OPU_ACC_LMUL {int(definitions["C_BITS"]) // int(definitions["A_BITS"])}',
    ]
    for role, mnemonic in units[model["unit"]]["kernel_roles"].items():
        match, mask = opcodes[mnemonic]
        definitions[role.upper() + "_MATCH"] = hex(match) + "u"
        definitions[role.upper() + "_MASK"] = hex(mask) + "u"
        definitions[role.upper() + "_MNEMONIC"] = json.dumps(mnemonic.lower())
        opcode, funct3, funct7 = match & 127, match >> 12 & 7, match >> 25 | 1
        api.append(f'#define OPU_{mnemonic}(d,a,b) ".insn r {opcode}, {funct3}, {funct7}, " d ", " a ", " b')
    (out / "opu_encodings.h").write_text("".join(f"#define OPU_{key} {value}\n" for key, value in definitions.items()))
    (out / "saturn_opu.h").write_text("\n".join(api) + "\n")
    return extension, vlen


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    build = os.getenv("MERLIN_TEST_TILE_SPIKE_BUILD")
    source = os.getenv("MERLIN_TEST_TILE_SPIKE_SOURCE")
    if not (build and source):
        pytest.skip("set MERLIN_TEST_TILE_SPIKE_BUILD and MERLIN_TEST_TILE_SPIKE_SOURCE")
    out = tmp_path_factory.mktemp("bme-kernel")
    kernel = pinned("MERLIN_TEST_KODIAK_SRC", "kodiak", "kodiak-mlir")
    package = Path(os.getenv("MERLIN_TEST_TILE_PACKAGE", str(kernel)))
    decoder = pinned("MERLIN_TEST_KODIAK_DECODER", "kodiak", "saturn-vectors")
    pins = json.loads(PINS.read_bytes())
    refs = pins["reference_replay"]
    assert refs["kodiak-mlir"]["revision"] == pins["sources"]["kodiak-mlir"]["revision"]
    for path, digest in refs["kodiak-mlir"]["sha256"].items():
        assert hashlib.sha256((package / path).read_bytes()).hexdigest() == digest
    recorded_sources(out, refs, decoder)
    extension, vlen = headers(out, package, kernel, decoder)
    model = out / "libbme.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", f"-I{out}", f"-I{source}/riscv",
                    f"-I{source}", f"-I{build}", kernel / "spike/opu_ext.cc", "-o", model], check=True)
    cc = [os.getenv("MERLIN_RISCV_GCC", "riscv64-unknown-elf-gcc"), "-march=rv64gcv", "-mabi=lp64d",
          "-mcmodel=medany", "-O2", "-ffreestanding", "-nostdlib", "-nostartfiles", f"-I{out}",
          "-T", out / "link.ld", out / "crt.S", out / "htif.c", out / "printf_min.c"]
    spike = [Path(build) / "spike", f"--isa=rv64gcv_zvl{vlen}b", f"--extlib={model}", f"--extension={extension}"]
    return out, kernel, package, cc, spike


def test_external_selftest(runner):
    out, _, package, cc, spike = runner
    elf = out / "selftest.elf"
    subprocess.run([*cc, package / "spike/selftest.c", "-o", elf], check=True)
    run = subprocess.run([*spike, elf], capture_output=True, text=True, timeout=30, check=True)
    lines = (run.stdout + run.stderr).splitlines()
    assert len([line for line in lines if line.startswith("SELFTEST ") and line.endswith(" 0")]) == 7
    assert "SELFTEST_DONE 0" in lines


def simulate(runner, variant):
    out, root, _, cc, spike = runner
    directory = out / variant
    directory.mkdir()
    api = (out / "saturn_opu.h").read_text()
    source = (root / "kernels/opu_tile_loop.c").read_text()
    if variant == "swapped":
        api, edits = re.subn(r'(#define OPU_OPMACC.*) d ", " a ", " b', r'\1 d ", " b ", " a', api)
        assert edits == 1
    if variant == "single":
        assert source.count("OPU_STEP(6);") == 1
        source = source.replace("OPU_STEP(6);", "OPU_STEP(5);")
    (directory / "saturn_opu.h").write_text(api)
    kernel = directory / "kernel.c"
    kernel.write_text(source)
    elf = directory / "kernel.elf"
    subprocess.run([*cc, "-fno-tree-vectorize", kernel, DRIVER, "-o", elf], check=True)
    run = subprocess.run([*spike, elf], check=False, capture_output=True, text=True, timeout=30)
    assert run.returncode == int(variant == "swapped"), run.stderr[-1000:]
    rows = [[int(x, 0) for x in line.split()[1:]]
            for line in (run.stdout + run.stderr).splitlines() if line.startswith("RESULT ")]
    assert len(rows) == 5 and all(row[5] == 0 for row in rows)
    return elf, rows


def log(spike, elf, option, pattern):
    # Retain the instruction slice only. Full scalar initialization and golden
    # comparison logs are much larger than the vector state being checked.
    cmd = ["bash", "-o", "pipefail", "-c", 'pattern=$1; shift; "$@" 2>&1 | LC_ALL=C grep -E "$pattern"',
           "spike-log", pattern, *spike, option, elf]
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90).stdout.splitlines()


def custom_words(spike, elf):
    lines = log(spike, elf, "-l", " opm(acc|vin|vout)")
    return [int(re.search(r"\((0x[0-9a-f]+)\) opm", line)[1], 16) for line in lines]


def compare_readback(spike, elf, words):
    tile = geometry("kodiak")
    state = VectorState()
    vrf = VectorFile(tile.vector.engine, tile.vector.register_bits, state)
    trace = TileTrace(tile, vrf)
    read = tile.unit.encoding.read_row
    indices = {read.decode(w)["index"] for w in words if w & read.mask == read.base}
    selected = "|".join([*(f"0x{w:08x}" for w in set(words)), "v[0-9]+ +0x", "_vtype ", "_vstart ",
                         *(f"x *{i} +" for i in indices)])
    observed, scalars = [], {}
    active = physical = overwritten = 0
    intervening = set()
    for line in log(spike, elf, "--log-commits", selected):
        match = re.search(r"\((0x[0-9a-f]+)\)", line)
        if not match:
            continue
        word = int(match[1], 16)
        if change := re.search(r"_vstart (0x[0-9a-f]+)", line):
            state.start = int(change[1], 16)
        if setting := re.search(r"_vl (0x[0-9a-f]+).*_vtype (0x[0-9a-f]+)", line):
            length, vtype = (int(s, 16) for s in setting.groups())
            mode = {0xC0: trace.inputs, 0x80: trace.inputs, 0xD2: trace.output}[vtype]
            state.setting = LengthUpdate("vsetvli", None, mode, vtype, length, range(1, tile.edge + 1),
                                         bool(vtype & 64), bool(vtype & 128))
            trace.configure(mode, rows=tile.edge, columns=tile.edge, depth=1)
        writes = {int(i): int(value, 16).to_bytes(tile.vector.register_bits // 8, "little")
                  for i, value in re.findall(r"\bv(\d+) +(0x[0-9a-f]+)", line)}
        if word not in words:
            for i, value in re.findall(r"\bx *(\d+) +(0x[0-9a-f]+)", line):
                scalars[int(i)] = int(value, 16)
            for base, values in writes.items():
                vrf.write(base, trace.inputs, list(values))
            intervening.update(writes)
            continue
        observed.append(word)
        result = trace.issue(word, scalars)
        # Count adjacent panel updates with a committed intervening write to a
        # prematurely released group. Commit order alone cannot prove overlap.
        if trace.events[-1].groups and len(trace.events) > 1:
            exposed = {g.register for g in trace.events[-2].groups if g.exposed}
            overwritten += bool(exposed & intervening)
        intervening.clear()
        if result is not None:
            registers = trace.events[-1].destination
            assert set(writes) == set(registers)
            assert b"".join(writes[i] for i in registers) == np.asarray(result, dtype="<i4").tobytes()
            active += state.setting.length
            physical += len(result)
    assert observed == words
    assert Counter(e.command for e in trace.events) == {"OPMVOUT": 485, "OPMACC": 147, "OPMVINBCAST": 11}
    assert (active, physical) == (22302, 31040)
    return overwritten


def test_compiled_tile_loop_and_negative_controls(runner):
    *_, spike = runner
    elf, results = simulate(runner, "original")
    assert sum(m * n for m, n, *_ in results) == 22302
    for m, n, k, bias, bad, _, digest in results:
        assert bad == 0
        lhs = (np.arange(k*m) * 23 - 81).reshape(k, m).astype(np.int8)
        rhs = (91 - np.arange(k*n) * 3).reshape(k, n).astype(np.int8)
        expected = lhs.T.astype(np.int32) @ rhs.astype(np.int32)
        if bias:
            expected += np.array([2147483647 if i % 3 == 0 else -2147483647 if i % 3 == 1 else i * 201
                                  for i in range(n)], dtype=np.int32)
        checksum = 0xCBF29CE484222325
        for byte in expected.astype("<i4").tobytes():
            checksum = (checksum ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
        assert checksum == digest
    words = custom_words(spike, elf)
    assert compare_readback(spike, elf, words) == 0
    _, swapped = simulate(runner, "swapped")
    assert all(r[4] > 0 for r in swapped) and sum(r[4] for r in swapped) == 21944
    unrotated, without_rotation = simulate(runner, "single")
    assert without_rotation == results
    assert compare_readback(spike, unrotated, custom_words(spike, unrotated)) == 136
