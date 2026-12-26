"""One transformer block of TinyLlama in the number formats of an accelerator.

The block is ``LlamaDecoderLayer`` of transformers, unchanged, with the weights of layer 0 of the checkpoint and the
embeddings of a prompt as its input, both from ``fetch.py``. ``hidden`` takes the first channels of every weight, with the
attention heads and the MLP in proportion (2048: 32 heads, 4 key/value heads, 5632 MLP channels). At 2048 it is the real
block. ``numbers`` says what it computes in:

``fp8``      Products of FP8 matrices with BF16 sums, and BF16 for everything else, with the wrapper that Merlin's generated tests
             use. Transformers computes RMSNorm and softmax in FP32 whatever the format of the model is. Here these are BF16,
             too. Two thirds and more of the weights are below 2^-6, where FP8 has few or no bits left. So each factor of a
             product is multiplied by the largest power of two that keeps it within ``largest``, and the result is divided
             by both. The powers are fixed: they come from one run of the FP32 block. Weights are stored scaled.
             ``largest`` depends on the array. MX-Gemmini adds 15 products in a format that ends near 250, so 4 is the
             limit (15 * 4 * 4 = 240). Atlas adds in a wider format and takes numbers below 2^-6 for zero, so 256 fits.
``int8``     Products of int8 matrices with int32 sums, FP32 for everything else. Each row of the first factor and each column
             of the second one is scaled so that its largest element becomes 127. Weights are stored in int8, with their scales.
"""

import math
from pathlib import Path

import numpy as np
import torch
from m2m.workload import Program
from torch.overrides import TorchFunctionMode
from transformers.models.llama.modeling_llama import LlamaConfig, LlamaDecoderLayer, LlamaRotaryEmbedding

PRODUCTS = ("linear", "matmul")


def quantize(value, axis):
    """The int8 numbers of a matrix and the scales with which the largest one along ``axis`` becomes 127."""
    scale = torch.clamp(value.abs().amax(axis, keepdim=True), min=2.0**-60) / 127
    return torch.clamp(torch.round(value / scale), -127, 127).to(torch.int8), scale


class Block(torch.nn.Module):
    def __init__(self, layer, cos, sin, mask):
        super().__init__()
        self.layer = layer
        for name, value in (("cos", cos), ("sin", sin), ("mask", mask)):
            self.register_buffer(name, value)

    def forward(self, hidden_states):
        return self.layer(hidden_states, attention_mask=self.mask, position_embeddings=(self.cos, self.sin))


def block(params):
    """The block in FP32 and its input. Each key/value head serves up to 8 query heads, 8 in the checkpoint."""
    with np.load(Path(__file__).resolve().parent / params["weights"]) as data:
        weights = {name: torch.from_numpy(data[name].copy()) for name in data.files}
    hidden, tokens = int(params["hidden"]), int(params["tokens"])
    heads = hidden // 64
    groups = min(heads, 8)
    if hidden % 64 or not 64 <= hidden <= 2048 or heads % (heads // groups):
        raise ValueError("hidden is a multiple of 64, the size of a head, up to 2048, and the key/value heads divide the heads")
    config = LlamaConfig(hidden_size=hidden, intermediate_size=hidden * 11 // 4, num_attention_heads=heads,
                         num_key_value_heads=heads // groups, rms_norm_eps=1e-5, attn_implementation="eager",
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, vocab_size=32000)
    layer = LlamaDecoderLayer(config, 0)
    state = {name: weights[name][tuple(slice(size) for size in value.shape)].clone()
             for name, value in layer.state_dict().items()}
    layer.load_state_dict(state)
    layer = layer.eval().requires_grad_(False)
    value = weights["input"][:tokens, :hidden].clone().unsqueeze(0)
    cos, sin = LlamaRotaryEmbedding(config)(value, torch.arange(tokens).unsqueeze(0))
    mask = torch.triu(torch.full((tokens, tokens), torch.finfo(torch.float32).min), 1).reshape(1, 1, tokens, tokens)
    return Block(layer, cos, sin, mask).eval(), value


class _Int8(TorchFunctionMode):
    """Every product as one int8 product. ``weights`` has the int8 numbers and the scales of each weight, by its id."""

    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name = getattr(call, "__name__", "")
        if name not in PRODUCTS:
            return call(*args, **(kwargs or {}))
        (a, row), (b, column) = quantize(args[0], -1), self.weights[id(args[1])] if name == "linear" else quantize(args[1], -2)
        return (a.to(torch.int32) @ b.to(torch.int32)).float() * (row * column)


class Int8(torch.nn.Module):
    """The block with int8 products. The weights are stored in int8, with one scale for each column."""

    def __init__(self, module):
        super().__init__()
        self.module, self.names = module, []
        for name, part in module.named_modules():
            if isinstance(part, torch.nn.Linear):
                codes, scale = quantize(part.weight.t(), 0)
                key = name.replace(".", "_")
                self.register_buffer(f"{key}_int8", codes.contiguous())
                self.register_buffer(f"{key}_scale", scale)
                self.names.append((part, key))

    def forward(self, value):
        with _Int8({id(part.weight): (getattr(self, f"{key}_int8"), getattr(self, f"{key}_scale")) for part, key in self.names}):
            return self.module(value)


class _Stay(TorchFunctionMode):
    """Computes in BF16 where transformers asks for FP32."""

    def __torch_function__(self, call, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if getattr(call, "__name__", "") == "to":
            args = tuple(torch.bfloat16 if one is torch.float32 else one for one in args)
        if kwargs.get("dtype") is torch.float32:
            kwargs["dtype"] = torch.bfloat16
        return call(*args, **kwargs)


class Bf16(torch.nn.Module):
    """The block in BF16."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, value):
        with _Stay():
            return self.module(value)


class _Watch(TorchFunctionMode):
    """Notes the largest number of each factor of every product."""

    def __init__(self):
        super().__init__()
        self.largest = []

    def __torch_function__(self, call, types, args=(), kwargs=None):
        if getattr(call, "__name__", "") in PRODUCTS:
            self.largest.append([float(one.abs().max()) for one in args[:2]])
        return call(*args, **(kwargs or {}))


class _Scale(TorchFunctionMode):
    """Multiplies the computed factors of every product by their powers of two, and divides the result by both."""

    def __init__(self, powers):
        super().__init__()
        self.powers = iter(powers)

    def __torch_function__(self, call, types, args=(), kwargs=None):
        name = getattr(call, "__name__", "")
        if name not in PRODUCTS:
            return call(*args, **(kwargs or {}))
        first, second = next(self.powers)
        a, b, *rest = args
        return call(a * first, b if name == "linear" else b * second, *rest, **(kwargs or {})) * (1 / (first * second))


class Scaled(torch.nn.Module):
    """The block with scaled factors."""

    def __init__(self, module, value, largest):
        super().__init__()
        with torch.no_grad(), _Watch() as watch:
            module(value)
        self.module, self.powers = module, [[2.0 ** math.floor(math.log2(largest / one)) for one in row] for row in watch.largest]
        attention, mlp = module.layer.self_attn, module.layer.mlp
        order = [attention.q_proj, attention.k_proj, attention.v_proj, None, None, attention.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj]
        for linear, (_, power) in zip(order, self.powers, strict=True):
            if linear is not None:
                linear.weight.mul_(power)

    def forward(self, value):
        with _Scale(self.powers):
            return self.module(value)


def build(params, *, seed):
    """The program that model2MLIR captures."""
    module, value = block(params)
    if params["numbers"] == "int8":
        return [Program("forward", Int8(module).eval(), (value,))]
    from merlin.testgen.modules.formats import Formats, native

    module.mask = module.mask.clamp(min=torch.finfo(torch.bfloat16).min)
    module, inputs = native(Bf16(Scaled(module, value, params["largest"])), (value,), Formats("f8E4M3FN", "bf16"))
    return [Program("forward", module.eval(), inputs)]
