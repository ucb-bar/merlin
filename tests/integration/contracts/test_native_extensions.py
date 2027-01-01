"""Run unmodified functional device callbacks with a byte-addressed host memory."""

import ctypes
import itertools
import os
import random
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.oot import spec_test
from tests.integration.contracts.test_native_streams import pinned

HERE = Path(__file__).parent / "extension_reference"
MX = Path("examples/designs/mx_gemmini/spec")


def compile_extension(work, root, *, scaled=False):
    headers = work / "riscv"
    headers.mkdir()
    (headers / "extension.h").write_bytes((HERE / "extension.h").read_bytes())
    for name in ("mmu", "rocc", "trap"):
        (headers / f"{name}.h").touch()
    flags = ["-std=gnu++17", "-O1", "-fwrapv", f"-I{work}", f"-I{root}"]
    if scaled:
        flags += ["-DBLOCK_SCALED", *(f"-I{root / d}" for d in ("config", "perf", "spike"))]
    exe = work / "driver"
    subprocess.run(["g++", *flags, HERE / "command.cc", "-o", exe], cwd=work, check=True, timeout=120)
    return exe


def run(executable, commands, env=None, *, check=True):
    text = "".join(f"{fn:x} {a:x} {b:x}\n" for fn, a, b in commands)
    return subprocess.run([executable], input=text, text=True, env=env, cwd=executable.parent,
                          capture_output=True, check=check, timeout=15)


@pytest.fixture(scope="module")
def scaled(tmp_path_factory):
    root = pinned("MERLIN_TEST_MX_MODEL", "mx_gemmini", "software") / "libgemmini"
    env = {**os.environ, "GEMMINI_PARAMS": str(root / "params/mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml")}
    return compile_extension(tmp_path_factory.mktemp("scaled"), root, scaled=True), env


def test_readout_rounding_and_saturation(tmp_path):
    from examples.designs.gemmini.spec.nums import GemminiMath

    root = pinned("MERLIN_TEST_GEMMINI_MODEL", "gemmini", "libgemmini")
    so = tmp_path / "scale.so"
    subprocess.run(["g++", "-std=gnu++17", "-O1", "-fPIC", "-shared", f"-I{root}", HERE / "scale.cc", "-o", so],
                   cwd=tmp_path, check=True, timeout=60)
    scale = ctypes.CDLL(str(so)).scale
    scale.argtypes = (ctypes.c_int, ctypes.c_uint, ctypes.c_bool)
    rng = random.Random(1104)
    factors = (1, 0x20000000, 0x3F800000, 0x3F000000, 0x3E800000, 0x40000000, 0x3FC00000)
    cases = itertools.product(range(-128, 128), factors, (True, False))
    extra = ((rng.randrange(-(1 << 31), 1 << 31), rng.randrange(1, 0x44000000), bool(rng.getrandbits(1)))
             for _ in range(16384))
    for args in itertools.chain(cases, extra):
        assert GemminiMath.narrow_readout(*args) == scale(*args), args


def test_row_sentinel_accumulation_and_seed_context(tmp_path):
    root = pinned("MERLIN_TEST_GEMMINI_MODEL", "gemmini", "libgemmini")
    exe = compile_extension(tmp_path, root)
    one = 0x3F800000 << 32
    a, b, seed, c = 0x81000000, 0x82000000, 0x83000000, 0x84000000
    load = one | (16 << 16) | 1
    config = [(0, 65540, 1 << 48), (0, load, 16), (0, load | 8, 16), (0, 2, one | 64)]
    tile, scalar = (2 << 48) | (3 << 32), (1 << 48) | (1 << 32)
    direct = [(0x100, a, 77), (2, a, tile | 0x4009), (3, c, tile | 9), (0x101, c, 1),
              (3, c, tile | 9 | (1 << 26)), (0, load | 16, 64), (14, a, scalar | 0x80000000),
              (14, a, scalar | 0xC0000000), (3, c, scalar | 0xA0000000), (0x101, c, 4)]
    lines = run(exe, config + direct).stdout.splitlines()
    assert [line for line in lines if line.startswith("bytes ")] == ["bytes 4d", "bytes 9a000000"]
    assert [line for line in lines if line.startswith("request 3 ")] == [
        "request 3 0 6", "request 3 0 0", "request 3 0 4",
    ]
    for shrink, low, skip in itertools.product(range(2), repeat=3):
        loop = [(0, load | 16 | (shrink << 2), 64), (9, 0, 0x100010001),
                (10, a, b), (11, seed, c), (12, 16, 16), (13, 16, 16), (8, low << 2, skip << 3)]
        # This release ignores skip A. RTL qualification uses the controller harness instead.
        line = run(exe, config + loop).stdout.splitlines()[-1]
        assert line == f"request 8 {512 + (256 if shrink else 1024)} 256"


def execute_generated(scaled, design, generator, steps):
    executable, env = scaled
    expected = generator.predict(steps)
    actual = output_bytes(executable, env, design, generator, steps, max(expected) + 1)
    for offset, byte in expected.items():
        assert actual[offset] == byte, offset
    return len(expected)


def output_bytes(executable, env, design, generator, steps, length):
    commands = [(0x100, generator.input_at + i, x) for i, x in enumerate(generator.inputs)]
    for step in steps:
        for cmd, fields in step:
            word, operands = spec_test.words(design.isa, cmd, fields, perturb_unused=False)
            commands.append((word >> 25, *(operands + [0, 0])[:2]))
    commands.append((0x101, generator.output.start, length))
    result = run(executable, commands, env)
    return bytes.fromhex(result.stdout.splitlines()[-1].removeprefix("bytes "))


def test_generated_block_conversion(scaled):
    design = load_design(MX)
    generator = spec_test.generator(design, seed=0, driver="spike")
    name = "SPAD_REQUANT.spad_requant"
    cases = generator.isa.forms[name]["cases"]
    total = 0
    for codec, tiled, resident in itertools.product(
        ("e4m3fn", "e2m1_via_e3m1", "e3m2_index"), (False, True), (False, True)
    ):
        case, = [c for c in cases if c["block"]["codec"] == codec and bool(c["block"]["tile"]) == tiled
                 and bool(c["block"]["mirror"]) == resident]
        steps = generator.case(name, case).steps
        total += execute_generated(scaled, design, generator, steps)
    assert total == 10752


def test_generated_load_banks_and_vector_results(scaled):
    design = load_design(MX)
    generator = spec_test.generator(design, seed=0, driver="spike")
    amounts = []
    for key in ("VPU_EXEC.vpu_exec", "MVIN.mvin", "MVIN2.mvin2", "MVIN3.mvin3"):
        for record in generator.isa.forms[key]["cases"]:
            for _ in range(8):
                steps = generator.case(key, record).steps
                amounts.append(execute_generated(scaled, design, generator, steps))
    # Eight trials for each of 12 vector operations and three scale cases on each load bank.
    assert (len(amounts), sum(amounts)) == (8 * (12 + 3 * 3), 59_408)


def test_block_conversion_boundary_words(scaled):
    design = load_design(MX)
    generator = spec_test.generator(design, seed=0, driver="spike")
    name = "SPAD_REQUANT.spad_requant"
    original = generator.inputs
    patterns = [
        (0, 0x8000),
        (0x3F80, 0x3EA0, 0x3EA1, 0x3EA2, 0x3F20, 0x3FA0, 0x3FE0, 0xBF20),
        (0x7F80, 0xFF80, 0x3F80, 0xBF80),
        (0x7FC0, 0xFFC0, 0x3F80, 0xBF80),
        (1, 0x8001, 0x80, 0x8080),
        (0x3F80, 0x3F00, 0x3C00, 0xBC00, 0xBF80, 0x8000, 0x8001, 0),
        (0x7F7F, 0xFF7F, 0x7F00, 0xFF00),
    ]
    amounts = []
    for codec in ("e4m3fn", "e2m1_via_e3m1", "e3m2_index"):
        record, = [c for c in generator.isa.forms[name]["cases"]
                   if c["block"]["codec"] == codec and not c["block"]["tile"] and not c["block"]["mirror"]]
        case = generator.case(name, record)
        steps = case.steps
        src = steps[case.target_step][-1][1]["src"]
        # Reserve the first KiB for LUTs and fill only the BF16 input rows.
        for step in steps[:case.target_step]:
            for command, fields in step:
                if command == "CONFIG.load":
                    fields.update(byte_stride=16, scale=0)
                if command.startswith("MVIN"):
                    row = fields["destination_row"] - src
                    fields["host_address"] = generator.input_at + 1024 + (row if 0 <= row < 128 else 0) * 16
        for words in patterns:
            data = b"".join(word.to_bytes(2, "little") for word in words) * (1024 // len(words))
            generator.inputs = original[:1024] + data + original[3072:]
            amounts.append(execute_generated(scaled, design, generator, steps))
    assert (len(amounts), sum(amounts)) == (21, 15008)


def test_streaming_overlap_invalidates_the_snapshot_prediction(scaled):
    from merlin.verification.command_stream import Abstained

    design = load_design(MX)
    generator = spec_test.generator(design, seed=0, driver="spike")
    name = "SPAD_REQUANT.spad_requant"
    checked = 0
    for record in generator.isa.forms[name]["cases"]:
        case = generator.case(name, record)
        steps = deepcopy(case.steps)
        fields = steps[case.target_step][-1][1]
        delta = fields["src"] + 16 - fields["dst"]
        fields["dst"] += delta
        for step in steps[case.target_step + 1:]:
            for command, args in step:
                if command.startswith("MVOUT"):
                    args["source_row"] += delta
        with pytest.raises(Abstained, match="overwrite unread block"):
            generator.predict(steps)
        actual = output_bytes(*scaled, design, generator, steps, max(case.expected) + 1)
        assert any(actual[i] != byte for i, byte in case.expected.items())
        checked += 1
    assert checked == 12


def test_tiled_tail_preserves_unwritten_rows(scaled):
    design = load_design(MX)
    generator = spec_test.generator(design, seed=0, driver="spike")
    key = "SPAD_REQUANT.spad_requant"
    amounts = []
    for record in generator.isa.forms[key]["cases"]:
        if not record["block"]["tile"]:
            continue
        for height in (8, 24, 40):
            case = generator.case(key, record, (key, {"m": height, "n": 128}))
            amounts.append(execute_generated(scaled, design, generator, case.steps))
    assert (len(amounts), sum(amounts)) == (18, 59072)


def test_layout_change_between_producer_and_consumer(scaled):
    """A scalar header comparison cannot detect this issue. Run the model's command handler."""
    from merlin.contracts.isa.command_binding import load_command_binding
    from tests.unit.tools.cca.test_plane_layouts import A, B, LOAD, MIRROR, PAIR, SINGLE, physical, product

    if not (root := os.environ.get("MERLIN_CIRCT_FACTS")):
        pytest.skip("set MERLIN_CIRCT_FACTS to the directory of hardware fact packages")
    model, env = scaled
    design = load_design(MX)
    target = load_command_binding(MX, Path(root) / "mx_gemmini")

    def check(setup, expected, diagnostic="", **kwargs):
        commands = LOAD + setup + product(**kwargs)
        trace = physical(design, target, commands)
        actual = run(model, commands, env, check=False)
        assert trace["planes"]["status"] == expected
        assert (actual.returncode != 0) == bool(diagnostic), (actual.stdout, actual.stderr)
        assert diagnostic in actual.stdout + actual.stderr

    for source in (A, MIRROR):
        check([PAIR, source, B], "matched", resident=source == MIRROR)
        check([SINGLE, source, PAIR, B], "layout_mismatch", "act scale byte 0", resident=source == MIRROR)
    check([SINGLE, B, PAIR, A], "layout_mismatch", "weight scale byte 0")
    partial = (27, A[1], 8 | (16 << 33))
    check([PAIR, A, SINGLE, partial, PAIR, B], "layout_mismatch", "act scale byte 16")
    check([PAIR, A, SINGLE, partial, PAIR, partial, B], "matched")
    check([PAIR, A, B], "outside_domain", "no pad_J/K", pad=1 << 16)
    # The simulator supplies unit scales for uninitialized addresses. No producer can be certified.
    check([PAIR, B], "missing_producer")
