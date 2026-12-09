"""Prepare a one-turn MXU0 compiler experiment from a captured finite tile."""
import argparse
import json
import shutil
from pathlib import Path

from quantized_tile import _virtual

from merlin.contracts import load_design
from merlin.oot.repository import scaffold

SPEC = Path(__file__).resolve().parents[1] / "spec"


def prepare(capsule, out):
    capsule = capsule.resolve()
    out.mkdir(parents=True, exist_ok=False)
    starter = out / "starter"
    scaffold.create(starter, target="atlas", flavor="xdsl", levels=["tile", "isa"], design=SPEC)
    _, _, transport = _virtual(load_design(SPEC), capsule)
    compute, = (line for line in transport.splitlines() if '"atlas.virtual_mxu_matmul"' in line)
    tools = starter / "tools"
    (tools / "transport.mlir").write_text(transport.replace(compute, "COMPUTE"))
    shutil.copyfile(Path(__file__).with_name("mxu0_driver.py"), tools / "compile.py")
    (tools / "mapping.py").write_text('def select_compute(context):\n    raise NotImplementedError("MXU0 mapping required")\n')
    config = {
        "name": "atlas-mxu0-smoke", "loop": "compiler", "workspace_template": "starter",
        "oot": {"target": "atlas", "flavor": "xdsl", "levels": ["tile", "isa"]},
        "task": {"prompt": (
            "Implement select_compute(context) in tools/mapping.py for this single finite tile ABI. "
            "From context['conditional_candidates'], require exactly one row with rule 'ordered-finite-dot', "
            "status 'conditional', mapping 'mxu0_matmul', tile_mnk [32,32,32], k 32, and two operand_proofs "
            "whose source_argument fields are 0 and 1 in that order. Reject unsupported or ambiguous input. "
            "Return one generic atlas.virtual_mxu_matmul statement defining %v from %a and %w with unit 0 : i32, "
            "two !atlas.virtual_fp8 inputs and one !atlas.virtual_bf16 result. The driver handles DMA and assembly. "
            "Edit only the selector. The external grader runs the test.")},
        "codex": {"runner": "exec", "model": "gpt-6.2-sol", "effort": "low", "helpers": 0,
                  "ignore_user_config": True, "deny_read": [str(capsule)]},
        "grader": {"snapshot": True, "tiers": [{
            "name": "mxu0", "cwd": str(capsule), "timeout_s": 180,
            "argv": ["{python}", "-m", "merlin.oot", "atlas-capsule", "--capsule", ".", "--sandbox", "--verdict"],
        }]},
        "budget": {"max_rounds": 1, "round_timeout_s": 120, "max_rate_limit_waits": 0},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capsule", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.capsule, args.out)
