import torch
from torch import nn
from m2m.workload import Program


class Attention(nn.Module):
    """One attention block, 2 heads of 32, whose Q K^T and P V become static per-head planes."""

    def __init__(self, width=64, heads=2):
        super().__init__()
        self.heads, self.width = heads, width
        self.norm = nn.LayerNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        split = lambda t: t.view(1, -1, self.heads, self.width // self.heads).transpose(1, 2)  # noqa: E731
        a = nn.functional.scaled_dot_product_attention(split(self.q(h)), split(self.k(h)), split(self.v(h)))
        return x + self.o(torch.relu(a.transpose(1, 2).reshape(1, -1, self.width)))


def _tokens(seed):
    return (torch.randn(1, 24, 64, generator=torch.Generator().manual_seed(seed)),)


def build(params, *, seed):
    torch.manual_seed(seed)
    return [Program("forward", Attention().eval(), _tokens(seed + 1),
                    calibration=lambda: (_tokens(seed + 2 + i) for i in range(4)))]
