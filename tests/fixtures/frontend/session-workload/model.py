"""encode -> step (recurrent) -> head: bindings between programs and a float-only program."""

import torch
from torch import nn

from m2m.workload import Program


class Encode(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        return torch.relu(self.proj(x))


class Step(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(width, width)

    def forward(self, context, state):
        return state + 0.5 * self.mix(context * state)


class Head(nn.Module):
    def forward(self, state):
        return state[:, :4]


def build(params, *, seed):
    width = int(params["width"])
    torch.manual_seed(seed)
    encode, step = Encode(width).eval(), Step(width).eval()

    def sample(i):
        return (torch.randn(2, width, generator=torch.Generator().manual_seed(seed + i)),)

    return [
        Program("encode", encode, sample(1), calibration=lambda: (sample(2 + i) for i in range(4))),
        Program("step", step, (encode(*sample(1)).detach(), torch.ones(2, width)),
                calibration=lambda: ((encode(*sample(2 + i)).detach(), torch.ones(2, width)) for i in range(4)),
                bindings={0: ("encode", 0), 1: ("step", 0)}),
        Program("head", Head().eval(), (torch.ones(2, width),), bindings={0: ("step", 0)}),
    ]
