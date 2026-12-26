"""Register independent PyTorch tile references for capture and replay."""

from functools import cache
from importlib import import_module
from pathlib import Path


def reference_module(kind):
    from merlin.contracts.providers import designs, provider

    matches = {tiles[kind] for name in designs()
               if kind in (tiles := getattr(provider(name, "references"), "tiles", {}))}
    if len(matches) > 1:
        raise ValueError(f"ambiguous tile reference {kind!r}")
    if matches:
        return import_module(matches.pop())
    if kind == "signed_i8_i32":
        return import_module("merlin.testgen.workload.tile_references")
    return None


def reference_source(kind):
    """Return the source to copy into a captured bundle for independent replay."""
    module = reference_module(kind)
    if module is None:
        raise ValueError(f"unknown CPU tile reference {kind!r}")
    return Path(module.__file__)


def register_tile(recipe, reference):
    provider = reference_module(reference["kind"])
    if provider is None:
        raise ValueError(f"unknown CPU tile reference {reference['kind']!r}")
    if provider.__name__ == "merlin.testgen.workload.tile_references":
        return register_local_tile(recipe, reference)
    return provider.register_tile(recipe, reference)


def register_local_tile(recipe, reference):
    import torch

    kind = reference["kind"]
    if kind == "signed_i8_i32":
        return bind_reference(recipe, reference, signed_i8_i32_tile,
                              tile_result(tuple(reference["output_shape"]), torch.int32))
    raise ValueError(f"unknown CPU tile reference {kind!r}")


def bind_reference(recipe, reference, implementation, abstract):
    from m2m.contract_tile import register_implementation

    identity = (reference["unit"], recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
    register_implementation(*identity, implementation, fake=abstract)
    return identity


def signed_i8_i32_tile(lhs, rhs, seed=None):
    """Evaluate the exact raw dot in CPU Torch with a widened intermediate."""
    import torch

    if seed is not None:
        raise ValueError("the selected tile does not take a seed")
    return (lhs.to(torch.int64) @ rhs.to(torch.int64)).to(torch.int32)


@cache
def tile_result(shape, dtype):
    def abstract(lhs, rhs, seed=None):
        return lhs.new_empty(shape, dtype=dtype)

    return abstract
