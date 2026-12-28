"""The rewrites every prepared program receives: exact, target-independent and not optional.

    normalized = normalize(prepared)          # a FrontendProgram from merlin.compiler.frontend.prepare
    arrays = normalized.bind(arguments)        # bound tensors in the normalized signature

Merlin separates three kinds of program change:

* **Numerics** (quantization scope and placement, weight quantization, integer
  approximations of nonlinear functions) are decided by the producer and arrive in
  the bundle. Merlin admits them or refuses them; it never changes them.
* **Normalization** (this package) removes work and structure that no target wants:
  identity reshapes, unread values, duplicate computations hidden by per-op
  provenance, a per-inference transpose of every stored weight, integers widened only
  to be pooled, and chains of pointwise operations kept apart only by how they were captured. Each rewrite is
  exact, so it is applied to every program and is not a choice for an agent or a
  backend.
* **Performance choices** that depend on a target's costs or facts (tiling, residency,
  layout demands, recomputation, absorbing an exit into an accelerator's readout)
  are library passes in ``merlin.compiler.global_opt`` and ``merlin.compiler.target``.

Normalization keeps every boundary those choices rely on: an operation marked
``prov.int8_conversion`` (the verifier's anchors) and the single-use pointwise chain
leaving a contraction (where a target may absorb the exit into its readout) are
never fused or merged, and contractions are never changed except that a weight
operand may become the argument it was transposed from, or a reshape of it.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import canonicalize, eliminate_dead
from merlin.compiler.normalize.cse import eliminate_common
from merlin.compiler.normalize.fusion import fuse_pointwise
from merlin.compiler.normalize.narrowing import narrow_max_pools
from merlin.compiler.normalize.products import expose_float_products
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts, bind_weight_layouts

#: Applied in this order; each entry reports how many rewrites it made.
PASSES = ("canonicalize", "eliminate-common", "expose-float-products", "bind-weight-layouts", "narrow-max-pools",
          "fuse-pointwise", "eliminate-common", "eliminate-dead")


@dataclass
class Normalized:
    name: str
    prepared_sha256: str
    text: str
    sha256: str
    module: Any
    layouts: list[WeightLayout]
    rewrites: dict[str, int]
    timing: dict[str, float] = field(default_factory=dict)

    def bind(self, arguments: list[Any]) -> list[Any]:
        """The prepared program's arguments, in function order, as the normalized program takes them."""
        return bind_layouts(self.layouts, arguments)

    def record(self) -> dict[str, Any]:
        return {"schema": "merlin.normalized", "program": self.name, "prepared_sha256": self.prepared_sha256,
                "sha256": self.sha256, "rewrites": self.rewrites,
                "weight_layouts": [layout.record() for layout in self.layouts]}


def _labels(function: Any, key: str) -> dict[int, str]:
    """What the program itself says about its arguments, for one that comes without a manifest."""
    return {index: row.data[key].data for index, row in enumerate(function.arg_attrs or ()) if key in row.data}


def normalize(prepared: Any, *, trace_origins=False, elementwise_designs=(), float_designs=()) -> Normalized:
    """Normalize a prepared program; ``prepared`` and its module are not modified.

    ``float_designs`` compute floats in their own arithmetic (``interface.device_float``). The program then shows its products
    of narrow numbers as such, and keeps the loops apart that one vector operation computes.
    """
    module = ir.parse(prepared.prepared_text, dialects=getattr(prepared, "dialects", ()))
    function = ir.entry_function(module)
    arguments = prepared.program.arguments if prepared.program is not None else ()
    kinds = {a.index: a.kind for a in arguments} or _labels(function, "prov.arg_kind")
    names = {a.index: a.name for a in arguments} or _labels(function, "prov.arg_name")
    rewrites: dict[str, int] = {}
    timing: dict[str, float] = {}
    layouts: list[WeightLayout] = []
    casts, absorbed = set(), set()
    for name in PASSES:
        start = time.perf_counter()
        if name == "canonicalize":
            count = canonicalize(function)
        elif name == "eliminate-common":
            count = eliminate_common(function, trace_origins=trace_origins)
        elif name == "expose-float-products":
            count, casts, absorbed = expose_float_products(function, float_designs)
        elif name == "bind-weight-layouts":
            layouts = bind_weight_layouts(function, kinds, names, absorbed=absorbed)
            count = len(layouts)
        elif name == "narrow-max-pools":
            count = narrow_max_pools(function)
        elif name == "fuse-pointwise":
            from merlin.compiler.discovery import device_float
            from merlin.compiler.discovery.elementwise import preserved

            count = fuse_pointwise(function, trace_origins=trace_origins,
                                   preserve=preserved(function, elementwise_designs) | casts
                                   | device_float.preserved(function, float_designs))
        else:
            count = eliminate_dead(function)
        rewrites[name] = rewrites.get(name, 0) + count
        timing[f"{name}_s"] = round(timing.get(f"{name}_s", 0.0) + time.perf_counter() - start, 3)
    module.verify()
    text = ir.print_generic(module)
    return Normalized(prepared.name, prepared.prepared_sha256, text, hashlib.sha256(text.encode()).hexdigest(),
                      module, layouts, rewrites, timing)


__all__ = ["PASSES", "Normalized", "WeightLayout", "normalize"]
