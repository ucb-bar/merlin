"""One generated MXU0 machine program through Penguin, checked against a separate golden.

This is an explicit single-tile lowering fixture, not a general tile-to-ISA pass.
Run after ``merlin oot new ... --levels tile,isa``; see ../README.md.
"""

import argparse
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import ml_dtypes
import numpy as np
from xdsl.dialects.builtin import IntegerAttr, ModuleOp

from merlin.contracts.dialects.tile_runner import run as run_tile
from merlin.oot import engines
from merlin.oot.engines import declarations


def golden(activation: bytes, weight: bytes) -> bytes:
    """Independent library oracle: exact FP8 products, then BF16 RNE at every K step.

    Float64 represents every admitted FP8 product and the relevant addition bits
    exactly for this one-tile case. This does not import generated tile or RTL math.
    """
    def decode(raw):
        bits = np.frombuffer(raw, dtype=np.uint8).reshape(32, 32)
        exponent = (bits >> 3) & 15
        if np.any(exponent == 15):
            raise ValueError("FP8 exponent 15 is outside the selected contract")
        value = np.ldexp((8 + (bits & 7)).astype(np.float64), exponent.astype(int) - 10)
        return np.where(exponent == 0, 0, np.where(bits & 128, -value, value))

    a, w = decode(activation), decode(weight)
    acc = np.zeros((32, 32), dtype=ml_dtypes.bfloat16)
    for k in range(32):
        acc = (acc.astype(np.float64) + a[:, k, None] * w[None, :, k]).astype(ml_dtypes.bfloat16)
    return acc.view(np.uint16).astype("<u2").tobytes()


def inputs() -> tuple[bytes, bytes]:
    rng = Random(51)
    palette = [0x00, 0x20, 0xa0, 0x30, 0xb0, 0x38, 0xb8, 0x40, 0xc0, 0x44, 0xc4]
    a, w = (bytearray(rng.choices(palette, k=1024)) for _ in range(2))
    # The first dot must preserve K order: 256 + 1 - 256 rounds to zero, not one.
    a[:32], w[:32] = bytes([0x58, 0x38, 0xd8] + [0] * 29), bytes([0x58, 0x38, 0x58] + [0] * 29)
    return bytes(a), bytes(w)


def program(oot: Path, output: Path) -> Path:
    spec = importlib.util.spec_from_file_location("atlas_generated_machine", oot / "dialect/isa/machine.py")
    machine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(machine)
    ops = [machine.Start.create(result_types=[machine.State()])]
    words = []

    def emit(name, **fields):
        cls = getattr(machine, "Inst_" + name)
        op = cls.create(operands=[ops[-1].results[0]], result_types=[machine.State()],
                        attributes={"word_" + k: IntegerAttr(v, machine.U64) for k, v in fields.items()})
        op.verify()
        words.append(op.encoded()["word"])
        ops.append(op)

    # VMEM byte offsets are 128 times the immediate with rs1=x0.
    # Deliberately conservative spacing; no interlocks or timing optimization.
    steps = [
        ("vload", {"destination": 0, "rs1": 0, "immediate": 0}),
        ("vload", {"destination": 2, "rs1": 0, "immediate": 8}),
        ("vmatpush_w_mxu0", {"source": 2, "weight_slot": 0}),
        ("vmatmul_mxu0", {"activation": 0, "accumulator": 0, "weight_slot": 0}),
        ("vmatpop_bf16_mxu0", {"destination": 4, "accumulator": 0}),
        ("vstore", {"source": 4, "rs1": 0, "immediate": 32}),
        ("vstore", {"source": 5, "rs1": 0, "immediate": 40}),
    ]
    for name, fields in steps:
        emit(name, **fields)
        emit("delay", cycles=128)
    emit("ebreak")
    module = ModuleOp(ops)
    machine.verify_stream(module, machine.catalog)  # structure; Penguin separately checks hazards
    (output / "program.mlir").write_text(str(module) + "\n")
    binary = output / "program.bin"
    binary.write_bytes(b"".join(word.to_bytes(4, "little") for word in words))
    return binary


def verify(oot: Path, output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    a, w = inputs()
    reference = golden(a, w)
    (output / "activation.bin").write_bytes(a)
    (output / "weight.bin").write_bytes(w)
    (output / "golden.bf16le.bin").write_bytes(reference)
    virtual = run_tile(oot, oot / "tests/tile/mxu0_matmul.mlir", "mxu0_matmul", a, w)
    (output / "tile.bf16le.bin").write_bytes(virtual)
    if virtual != reference:
        raise ValueError("generated tile disagrees with independent BF16 oracle")
    # m4 holds all left half-rows, m5 all right half-rows. Check both guard lines too.
    rows = np.frombuffer(reference, dtype="<u2").reshape(32, 32)
    packed = rows[:, :16].tobytes() + rows[:, 16:].tobytes()
    guard = bytes([0xa5]) * 32
    (output / "sentinel.bin").write_bytes(bytes([0xa5]) * 2112)
    (output / "expected.bin").write_bytes(guard + packed + guard)
    binary = program(oot, output)
    sims = Path(__file__).resolve().parents[1] / "sims"
    option = declarations.option(sims, "penguin-functional")
    option = replace(option, run=option.run | {
        "args": [*option.run["args"], "--vmem", "activation.bin@0", "--vmem", "weight.bin@1024",
                 "--vmem", "sentinel.bin@4064", "--dump-vmem", "output.bin@4064:2112"],
        "outputs": [{"actual": "output.bin", "expected": "expected.bin"}],
    })
    engine = engines.build(option)
    build = declarations.check(engine, None)
    outcome = engines.Outcome("mxu0_matmul", "matmul", {"m": 32, "n": 32, "k": 32}, False,
                              elf=str(binary), sha256=declarations.sha256(binary))
    with engine.hold():
        engine.execute(None, [engines.Job(binary, output, "atlas", outcome)], timeout_s=30)
    report = {"engine_build": build, "outcome": asdict(outcome), "checked_bf16_words": 1024,
              "guard_bytes": 64, "generated_tile_matches": True, "schedule": "explicit conservative delays; no interlocks"}
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if not outcome.passed:
        raise ValueError(outcome.detail)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(args.oot.resolve(), args.output)
    print(result["outcome"]["detail"])
