"""Task-local Merlin worker loader for one pinned quantized SmolVLA flow stage."""

import hashlib
import json
from pathlib import Path

import torch
from loader import get_model_and_inputs as load_smolvla
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization

PLAN = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/model2mlir/workloads/smolvla/fixtures/full_session_seed0/plan.json"
)


def get_model_and_inputs():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    if (
        plan["schema"] != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["schedule"] != {"prefix_encode": 1, "flow_denoise": 10, "action_decode": 1}
        or plan["selected_linear_count"] != 302
    ):
        raise ValueError("full-session quantization plan changed")
    capture, _ = load_smolvla()
    if not capture.full_checkpoint:
        raise ValueError("not the complete pinned SmolVLA checkpoint")
    quant = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={
            "scale_codes_by_module": plan["selected_scale_codes"],
            "unselected_modules": plan["unselected_linear_sites"],
        },
    )
    capture.model = apply_quantization(capture.model, quant)
    session = capture.external_runtime_session()
    if tuple(p.name for p in session.programs) != ("prefix_encode", "flow_denoise", "action_decode"):
        raise ValueError("SmolVLA stage schedule changed")
    stage = session.programs[1]
    if stage.steps != 10:
        raise ValueError("flow schedule changed")
    provenance = {
        "checkpoint": plan["source"]["checkpoint"],
        "checkpoint_revision": plan["source"]["revision"],
        "quantization_id": plan["quantization_id"],
        "quantization_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "source_input_provenance": "synthetic_random",
        "paper_ready": False,
        "stage": "flow_denoise",
        "stage_steps": 10,
        "capture_scope": "one flow-stage module on its first-step inputs; session continuity unclaimed",
    }
    inputs = tuple(stage.inputs)
    exported = torch.export.export(stage.module.eval(), inputs)
    exported.session_provenance = provenance
    return exported, inputs
