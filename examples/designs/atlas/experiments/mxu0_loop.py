"""Prepare a one-turn MXU0 compiler experiment from a frozen capsule or workload suite."""
import argparse
import json
import shutil
from pathlib import Path

from merlin.oot.repository import scaffold

SPEC = Path(__file__).resolve().parents[1] / "spec"


def create_starter(starter):
    scaffold.create(starter, target="atlas", flavor="xdsl", levels=["tile", "isa"], design=SPEC, output="encoded_isa")
    tools = starter / "tools"
    for source, dest in (("mxu0_driver.py", "tools/compile.py"),
                         ("mxu0_tiles.py", "conversion/input_to_tile/__init__.py"),
                         ("mxu0_isa.py", "conversion/tile_to_isa/__init__.py")):
        shutil.copyfile(Path(__file__).with_name(source), starter / dest)
    (tools / "mapping.py").write_text(
        'def lower(context, emit):\n    raise NotImplementedError("MXU0 lowering required")\n\n\n'
        'def emit_tile(emit):\n    raise NotImplementedError("MXU0 lowering required")\n')


def prepare(capsule, out, *, held_out=None):
    capsule = capsule.resolve()
    sources = [capsule]
    if held_out is not None:
        held_out = held_out.resolve()
        public, final = (json.loads((path / "suite.json").read_text()) for path in (capsule, held_out))
        # Rounding witnesses are fixed by the numerical contract, independent of the seed.
        origins = public.get("origins", {"rounding": {"boundary": "rounding"}})
        if (public["design_sha256"] != final["design_sha256"] or public["seed"] == final["seed"]
                or public["cases"].keys() != final["cases"].keys() or public.get("origins") != final.get("origins")
                or any(public["cases"][name]["tensors.npz"] == final["cases"][name]["tensors.npz"]
                       for name in public["cases"] if not origins.get(name, {}).get("boundary"))):
            raise ValueError("held-out grading needs a second input seed for the same Atlas design")
        sources.append(held_out)
    tiers = [
        {"name": "mxu0" if i == 0 else "held-out", "cwd": str(source), "timeout_s": 180,
         "argv": ["{python}", "-m", "merlin.oot", "atlas-capsule", "--capsule", ".", "--sandbox", "--verdict"],
         "final": i != 0}
        for i, source in enumerate(sources)
    ]
    out.mkdir(parents=True, exist_ok=False)
    create_starter(out / "starter")
    config = {
        "name": "atlas-mxu0-smoke", "loop": "compiler", "workspace_template": "starter",
        "oot": {"target": "atlas", "flavor": "xdsl", "levels": ["tile", "isa"]},
        "task": {"prompt": (
            "Implement lower(context, emit) in tools/mapping.py for one finite 32x32 FP8 product. "
            "Require exactly one context['conditional_candidates'] row with rule 'ordered-finite-dot', status "
            "'conditional', mapping 'mxu0_matmul', tile_mnk [32,32,32], k 32 and operand_proofs with "
            "source_argument 0 then 1. Reject unsupported/ambiguous inputs. After that check call emit_tile(emit). "
            "Implement that function in the same file. The driver also calls it for each product in a legal row plan. "
            "You own all machine instructions, "
            "DMA, register allocation, scheduling and halt. Call emit('UPPERCASE_ISA_NAME', **raw_fields) "
            "for each instruction. The driver verifies and encodes the stream with the generated machine dialect. "
            "Read dialect/isa/machine.json for instruction IDs, fields and semantics; print only the relevant "
            "fields. No other compiler, assembler, simulator, reference program or precomputed words. "
            "The DRAM ABI uses byte addresses 0x90000000 and 0x90000800 for 1024-byte row-major lhs and "
            "weights (already N,K); write 2048 BF16 bytes at 0x90001000, split into 1024-byte left and right "
            "MREG halves. DMA local addresses and vector base registers are in 4-byte VMEM words; a vector "
            "immediate unit is 32 words. DMA lengths are bytes. DMA_WAIT_ANY waits on its channel. "
            "Scalar ALU ops follow RV32I. The raw ADDI immediate is unsigned 12-bit two's complement. "
            "Software must space asynchronous vector/MXU uses; conservative DELAYs are fine. "
            "The external grader executes the result, with a limit of 10000 cycles. Edit only mapping.py; "
            "keep the turn short.")},
        "codex": {"runner": "exec", "model": "gpt-6.2-sol", "effort": "high", "helpers": 0,
                  "ignore_user_config": True, "deny_read": [*map(str, sources), str(Path(__file__).resolve().parent)]},
        "grader": {"snapshot": True, "tiers": tiers},
        "budget": {"max_rounds": 1, "round_timeout_s": 240, "max_rate_limit_waits": 0},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capsule", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--held-out", type=Path, help="second frozen suite graded once after the round")
    args = parser.parse_args()
    prepare(args.capsule, args.out, held_out=args.held_out)
