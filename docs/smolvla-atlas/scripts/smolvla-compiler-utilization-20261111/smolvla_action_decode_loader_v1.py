"""SmolVLA action decode as lerobot's SmolVLAPolicy._get_action_chunk tail.

Unpads the final flow state (chunk_size x max_action_dim = 50 x 32) to the
checkpoint's action feature (config output_features.action.shape = [6];
adapt_to_pi_aloha = False). The policy has no action unnormalization buffers
(lerobot/smolvla_base c83c3163 has no stats), so this is the complete model output.
The example input is the source F32 final flow state (step 9) of the like-for-like trajectory.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

_ROOT = Path(__file__).resolve().parent
_CONFIG = Path("/scratch/agustin/merlin/tasks/smolvla-pretrained-capture/.tmp/hf-cache/hub/models--lerobot--smolvla_base/"
               "snapshots/c83c3163b8ca9b7e67c509fffd9121e66cb96205/config.json")


class SmolVLAActionDecode(nn.Module):
    def __init__(self, horizon: int, action_dim: int) -> None:
        super().__init__()
        self.horizon, self.action_dim = int(horizon), int(action_dim)

    def forward(self, flow_state):
        return flow_state[:, :self.horizon, :self.action_dim]


def get_model_and_inputs():
    config = json.loads(_CONFIG.read_text())
    if config.get("adapt_to_pi_aloha"):
        raise RuntimeError("pi-aloha action encoding is not part of this decode")
    action_dim = int(config["output_features"]["action"]["shape"][0])
    state = np.load(_ROOT / "flow-source-trajectory-bf16v2/trajectory.npz")["step9"]
    return SmolVLAActionDecode(int(config["chunk_size"]), action_dim).eval(), (torch.from_numpy(state.copy()),)
