"""Shared scaffolding for the merlin core xDSL dialects.

Holds the enums whose value sets are shared across dialects
(``Visibility`` is used by both ``interface`` and ``dse``), and the print/parse helpers
every dialect module reuses (``roundtrip``, ``make_context``, ``text``).

xDSL idioms used throughout:
- types: ``ParametrizedAttribute, TypeAttribute`` with field-annotation parameters;
- closed enums: ``EnumAttribute[StrEnum]`` + ``SpacedOpaqueSyntaxAttribute``;
- region-bearing ops: ``region_def()`` + ``traits_def(NoTerminator())``;
- it's ``func.ReturnOp`` (not ``Return``).
"""

from __future__ import annotations

import json
from io import StringIO

from merlin.compiler.dialects.visibility import Visibility  # noqa: F401 - shared by the dialect modules

_LINALG_DIALECT = None


def linalg_dialect():
    """Keep the named signed i8 matmul's implicit body faithful to MLIR.

    The pinned xDSL omits the casts into the i32 accumulator domain. Register a
    local operation class instead of mutating the upstream dialect. Generic
    syntax supplies its own region and never calls this implicit builder.
    """
    global _LINALG_DIALECT
    if _LINALG_DIALECT is None:
        from xdsl.builder import Builder
        from xdsl.dialects import arith
        from xdsl.dialects.builtin import UnregisteredAttr, i8, i32
        from xdsl.dialects.linalg import Linalg
        from xdsl.dialects.linalg.ops import MatmulOp, YieldOp
        from xdsl.ir import Dialect

        class SignedAccumulatorMatmulOp(MatmulOp):
            @classmethod
            def get_hidden_region(cls, inputs, outputs):
                types = cls.body_arg_types((*inputs, *outputs))
                if len(inputs) != 2 or len(outputs) != 1 or tuple(types) != (i8, i8, i32):
                    return super().get_hidden_region(inputs, outputs)

                @Builder.implicit_region(types)
                def region(args):
                    lhs = arith.ExtSIOp(args[0], i32)
                    rhs = arith.ExtSIOp(args[1], i32)
                    product = arith.MuliOp(lhs, rhs)
                    total = arith.AddiOp(args[2], product)
                    YieldOp(total)

                return region

            @classmethod
            def parse(cls, parser):
                op = super().parse(parser)
                types = cls.body_arg_types((*op.inputs, *op.outputs))
                if tuple(types) == (i8, i8, i32):
                    cast = op.attributes.get("cast", op.properties.get("cast"))
                    if cast is not None and not (
                        isinstance(cast, UnregisteredAttr)
                        and cast.attr_name.data == "linalg.type_fn"
                        and not cast.is_type.data
                        and not cast.is_opaque.data
                        and cast.value.data.strip() == "cast_signed"
                    ):
                        parser.raise_error("implicit i8 matmul requires the default or signed cast")
                return op

        _LINALG_DIALECT = Dialect(
            Linalg.name,
            [SignedAccumulatorMatmulOp if op is MatmulOp else op for op in Linalg.operations],
            list(Linalg.attributes),
        )
    return _LINALG_DIALECT

def make_context(*dialects):
    """A Context preloaded with Builtin + Func + the given Dialect objects."""
    from xdsl.context import Context
    from xdsl.dialects.builtin import Builtin
    from xdsl.dialects.func import Func
    from xdsl.dialects.linalg import Linalg

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)
    for d in dialects:
        ctx.load_dialect(linalg_dialect() if d is Linalg else d)
    return ctx

def text(module, *, generic: bool = False) -> str:
    """Print a module; generic form preserves every attribute and property."""
    import io

    from merlin.compiler.ir.xdsl_io import DenseFloatPrinter

    class PortablePrinter(DenseFloatPrinter):
        def print_op(self, op):
            # xDSL's custom yield format puts attributes before operands,
            # which upstream MLIR rejects. Generic syntax retains provenance
            # and avoids depending on that incompatible custom assembly.
            previous = self.print_generic_format
            attributed_declaration = (
                op.name == "func.func"
                and not op.body.blocks
                and (op.arg_attrs is not None or op.res_attrs is not None)
            )
            # ReduceOp's custom printer omits its attribute dictionary entirely.
            # Keep source provenance and transform contracts on reductions too.
            # Loop metadata on an LLVM branch is an inherent attribute upstream; xDSL's custom form keeps
            # it in the attribute dictionary, which upstream MLIR (strict properties) refuses to parse.
            loop_metadata = op.name in {"llvm.br", "llvm.cond_br"} and "loop_annotation" in op.attributes
            if (op.name in {"linalg.yield", "linalg.reduce"} and op.attributes) or attributed_declaration or loop_metadata:
                self.print_generic_format = True
            try:
                super().print_op(op)
            finally:
                self.print_generic_format = previous

    s = io.StringIO()
    PortablePrinter(stream=s, print_generic_format=generic).print_op(module)
    return s.getvalue()

def roundtrip(module, *dialects):
    """Print and re-parse a module; returns the parsed module."""
    from merlin.compiler.ir.xdsl_io import DenseFloatParser

    return DenseFloatParser(make_context(*dialects), text(module)).parse_module()


# ---- ir_inspection -----------------------------------------------------------------------------
# Read-only xDSL inspection serialization; never executable compiler input.


def compact_text(module, *, elements_limit: int = 64, tensor_sink=None) -> str:
    """Generic operation syntax with large dense tensor attributes elided structurally.

    Custom operation printers may bypass attribute dispatch, so inspection deliberately
    uses generic syntax. This is a diagnostic view, not a round-trippable module or
    executable tensor externalization. An optional sink preserves original dense storage
    bytes for inspection alongside the view. Neither attributes nor operations are modified.
    """
    from xdsl.dialects.builtin import DenseIntOrFPElementsAttr
    from xdsl.printer import Printer

    if elements_limit < 0:
        raise ValueError("inspection element limit must be nonnegative")

    class InspectionPrinter(Printer):
        def print_attribute(self, attribute):
            if isinstance(attribute, DenseIntOrFPElementsAttr) and len(attribute) > elements_limit:
                if tensor_sink is None:
                    self.print_string("dense<...> : ")
                else:
                    descriptor = tensor_sink(
                        attribute.data.data,
                        element_type=str(attribute.get_element_type()),
                        shape=tuple(attribute.get_shape()),
                    )
                    self.print_string(
                        f"inspection_tensor<file={json.dumps(descriptor['file'])}, "
                        f"sha256={json.dumps(descriptor['sha256'])}> : "
                    )
                self.print_attribute(attribute.get_type())
            else:
                super().print_attribute(attribute)

    output = StringIO()
    storage = "referenced as raw payloads" if tensor_sink is not None else "elided"
    output.write(f"// xDSL generic inspection; dense tensors above {elements_limit} elements are {storage}.\n")
    InspectionPrinter(stream=output, print_generic_format=True).print_op(module)
    return output.getvalue()
