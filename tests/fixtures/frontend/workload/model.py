import torch
from torch import nn
from m2m.workload import Program


class Fixture(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3)
        self.bn = nn.BatchNorm2d(channels)
        self.norm = nn.LayerNorm(channels)
        self.fc = nn.Linear(channels, channels)
        self.head = nn.Linear(channels, 2)

    def forward(self, image, mask):
        x = torch.relu(self.bn(self.conv(image)))
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        hidden = torch.where(mask[..., None], self.fc(tokens), tokens)
        return self.head(torch.nn.functional.gelu(hidden)).mean(1)


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 3, 6, 6, generator=g), torch.rand(1, 16, generator=g) > 0.3


def build(params, *, seed):
    torch.manual_seed(seed)
    model = Fixture(int(params["channels"])).eval()
    with torch.no_grad():
        model.bn.running_mean.uniform_(-0.2, 0.2)
        model.bn.running_var.uniform_(0.5, 1.5)
    return [Program("forward", model, _inputs(seed + 1), calibration=lambda: (_inputs(seed + 2 + i) for i in range(4)))]
