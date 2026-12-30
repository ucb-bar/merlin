"""Compare native probe outputs and controls with and without automatic interlocks."""

import json
import os
import subprocess
from itertools import product
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.testgen.qualification.streams import generate


def _check_images(runner, folder, image):
    assert image["serial"]["status"] == "emitted"
    for name, digest in image["sha256"].items():
        assert sha256_file(folder / name) == digest
    for arm in ("program", "omitted", "serial", "serial-omitted"):
        flags = [] if arm.startswith("serial") else ["--interlocked"]
        subprocess.run([
            str(runner), f"{arm}.bin", *flags, "--json", f"{arm}.json",
            "--max-cycles", "300000", "--dram", f'../inputs.bin@{image["inputs_base"]}',
            "--dram", f'initial.bin@{image["outputs_base"]}',
            "--dump-dram", f'{arm}.out@{image["outputs_base"]}:{image["size"]}',
        ], cwd=folder, check=True, capture_output=True, timeout=30)
        model = json.loads((folder / f"{arm}.json").read_text())
        assert (model["halt"], model["stop"]) == ("ecall", "halt"), arm
        data = (folder / f"{arm}.out").read_bytes()
        assert len(data) == image["size"]
        expected = (folder / "expected.bin").read_bytes()
        if arm.endswith("omitted"):
            assert data != expected
            if "omitted-expected.bin" in image["sha256"]:
                assert data == (folder / "omitted-expected.bin").read_bytes()
        else:
            assert data == expected


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
@pytest.mark.parametrize("seed", [0, 17])
def test_native_probes(tmp_path, seed):
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    root = tmp_path / "probes"
    report = generate(load_design("examples/designs/atlas/spec"), root, seed=seed, images=True)
    assert report["predictions"] == {"complete": 48}
    assert sha256_file(root / "inputs.bin") == report["inputs_sha256"]
    for row in report["cases"]:
        image = row["image"]
        folder = root / image["directory"]
        assert "omitted-expected.bin" in image["sha256"]
        _check_images(runner, folder, image)
        witness = row["attempts"][row["selected"]]["witness"]
        data = (folder / "omitted.out").read_bytes()
        assert data[witness["offset"]] == witness["without_step"] != witness["expected"], row["form"]


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
@pytest.mark.parametrize("value, delay, interlocked", [(127, 2, False), (128, 2, False), (127, 1, False), (127, 1, True)])
def test_setting_load_dependency(tmp_path, value, delay, interlocked):
    from struct import iter_unpack

    from merlin.contracts.isa.setting_effects import schedule_words
    from merlin.testgen.qualification.native import image
    from merlin.verification.command_cases import Memory

    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    design = load_design("examples/designs/atlas/spec")
    ops = [
        ("VLI_ALL", dict(destination=0, immediate=0x3f80)), ("DELAY", dict(cycles=64)),
        ("SELI", dict(scale_register=1, scale_bits=126)),
        ("SELD", dict(scale_register=1, rs1=3, offset=0)), ("DELAY", dict(cycles=delay)),
        ("VFP8PACK", dict(destination=2, source=0, scale_register=1)), ("DELAY", dict(cycles=128)),
        ("VSTORE", dict(source=2, rs1=1024, offset=0)), ("DELAY", dict(cycles=64)),
    ]
    code = image(design.isa, [ops])
    (tmp_path / "program.bin").write_bytes(code)
    words = [word for word, in iter_unpack("<I", code)]
    initial = bytes([value, 130, 131, 132])
    (tmp_path / "input.bin").write_bytes(initial)
    result = subprocess.run([str(runner), "program.bin", "--json", "model.json", "--max-cycles", "20000",
                             "--vmem", "input.bin@0", "--dump-vmem", "output.bin@4096:1024",
                             *(["--interlocked"] if interlocked else [])], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    model = json.loads((tmp_path / "model.json").read_text())
    if delay < 2 and not interlocked:
        with pytest.raises(ValueError, match="before ready"):
            list(schedule_words(design.isa, words))
        assert result.returncode != 0 and "RAW" in str(model["error"])
        return
    stamps = list(schedule_words(design.isa, words, interlocked=interlocked))
    assert [stamp["stalls"] for stamp in stamps if stamp["instruction"] == "VFP8PACK"] == [2 - delay]
    assert result.returncode == 0 and model["halt"] == "ecall"
    machine = Memory(design, range(0), lambda term: term[1])
    for i, byte in enumerate(initial):
        machine.memory["vmem", 0, i] = ("constant", byte)
    for i, (op, fields) in enumerate(ops):
        machine.issue(i, op, fields)
    expected = bytes(machine.memory["vmem", 128 + i // 32, i % 32][1] for i in range(1024))
    assert expected == (tmp_path / "output.bin").read_bytes() == bytes([0x38 if value == 127 else 0x30]) * 1024


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
def test_application_reduction(tmp_path):
    from merlin.testgen.qualification.application import generate

    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    row, = generate(load_design("examples/designs/atlas/spec"), tmp_path)
    assert row["panel_count"] == 4 and row["reversed_panel_differences"] > 0
    image = row["image"]
    directory = tmp_path / row["directory"] / image["directory"]
    assert not image["serial"]["unmodeled_timing"]
    _check_images(runner, directory, image)


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
def test_exhaustive_unary_readback(tmp_path):
    """Replay each ISA-bound table over every BF16 encoding, including internal operations."""
    import numpy as np

    from merlin.contracts.numerics.elementwise import reference_table
    from merlin.testgen.qualification.native import image

    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    design = load_design("examples/designs/atlas/spec")
    words = np.arange(65536, dtype="<u2").tobytes()
    (tmp_path / "input.bin").write_bytes(words)
    # Each vector register holds 1 KiB. VMEM addresses count four-byte words.
    dest = len(words) // 4
    for name, rule in design.numerics["elementwise"].items():
        if rule["rounding"] != "table":
            continue
        op, = [mode["id"] for mode in design.isa["instructions"] for case in mode.get("cases", ())
               if (case.get("numerical") or {}).get("rule") == name]
        steps = []
        for base in range(0, dest, 512):
            steps.append([
                ("VLOAD", {"destination": 0, "rs1": base, "offset": 0}),
                ("VLOAD", {"destination": 1, "rs1": base + 256, "offset": 0}),
                ("DELAY", {"cycles": 100}),
                (op, {"destination": 2, "source": 0}),
                ("DELAY", {"cycles": 150}),
                ("VSTORE", {"source": 2, "rs1": dest + base, "offset": 0}),
                ("VSTORE", {"source": 3, "rs1": dest + base + 256, "offset": 0}),
                ("DELAY", {"cycles": 100}),
            ])
        (tmp_path / "program.bin").write_bytes(image(design.isa, steps))
        subprocess.run([str(runner), "program.bin", "--json", "model.json", "--max-cycles", "300000",
                        "--vmem", "input.bin@0", "--dump-vmem", f"{name}.bin@{len(words)}:{len(words)}",
                        "--interlocked"], cwd=tmp_path, check=True, timeout=60)
        assert json.loads((tmp_path / "model.json").read_text())["halt"] == "ecall"
        assert (tmp_path / f"{name}.bin").read_bytes() == reference_table(rule), name


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
def test_native_binary_read_ports(tmp_path):
    """Include regression seeds 26 and 27, broadcasts, and distinct banks in both orders."""
    from merlin.contracts.isa import encode
    from merlin.testgen.qualification.native import image

    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    isa = load_design("examples/designs/atlas/spec").isa
    ops = ["VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16"]
    sources = [(12, 44), (62, 30), (12, 12), (12, 14), (14, 12)]
    if os.getenv("MERLIN_EXHAUSTIVE_READS"):
        sources = list(product(range(0, 64, 2), repeat=2))
    delay = ("DELAY", {"cycles": 128})
    for name, (a, b) in product(ops, sources):
        instr = name, {"lhs": a, "rhs": b, "destination": 0}
        # Raw encoding deliberately bypasses the stream check, including for illegal pairs.
        raw = b"".join(encode(isa["instructions"], op, args).to_bytes(4, "little")
                       for op, args in (instr, delay, ("ECALL", {})))
        (tmp_path / "program.bin").write_bytes(raw)
        result = subprocess.run([runner, "program.bin", "--interlocked", "--json", "model.json",
                                 "--max-cycles", "5000"], cwd=tmp_path, capture_output=True, timeout=30)
        model = json.loads((tmp_path / "model.json").read_text())
        if result.returncode:
            assert "MrfBankRead" in str(model["error"]), instr
            with pytest.raises(ValueError, match="contend for read bank"):
                image(isa, [[instr, delay]])
        else:
            assert (model["halt"], model["stop"]) == ("ecall", "halt"), instr
            assert image(isa, [[instr, delay]]) == raw


def _check_seeded_image(folder, probe):
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
    assert sha256_file(runner) == os.environ["MERLIN_IMAGE_RUNNER_SHA256"]
    directory = folder / probe["directory"]
    assert not probe["serial"]["unmodeled_timing"]
    assert "omitted-expected.bin" in probe["sha256"]
    _check_images(runner, directory, probe)


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_NATIVE_PROBES"), reason="set MERLIN_TEST_NATIVE_PROBES=1, MERLIN_IMAGE_RUNNER to the Atlas image runner and MERLIN_IMAGE_RUNNER_SHA256 to its digest")
def test_seeded_products_replay_the_source_operands(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("m2m.api")
    from merlin.testgen.support import generate_support

    design = load_design("examples/designs/atlas/spec")
    root = tmp_path / "support"
    cases = [r for r in generate_support(design, root)["cases"] if r.get("source") == "mixed_product"]
    assert len(cases) == 4
    assert {r["form"] for r in cases} == {"round_once", "cancellation"}
    for case in cases:
        _check_seeded_image(root / case["directory"], case["register_probe"])
        link, = case["register_handoffs"]
        if case["form"] == "cancellation":
            assert link["status"] == "indistinguishable" and "probe" not in link
            continue
        assert link["status"] == "predicted" and link["consumer"] == "relu"
        probe = link["probe"]
        assert probe["serial"]["unmodeled_timing"] == ["VRELU"]
        runner = Path(os.environ["MERLIN_IMAGE_RUNNER"]).resolve()
        _check_images(runner, root / case["directory"] / link["directory"] / probe["directory"], probe)
