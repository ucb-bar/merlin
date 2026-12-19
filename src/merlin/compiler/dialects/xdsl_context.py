# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/dialects/xdsl_context.py
"""Shared scaffolding for the merlin core xDSL dialects.

Holds the ``HAS_XDSL`` guard, the enums whose value sets are shared across dialects
(``Visibility`` is used by both ``interface`` and ``dse``), and the print/parse helpers
every dialect module reuses (``roundtrip``, ``make_context``, ``text``).

xDSL 0.65 idioms used throughout (proven in targetgen's generated dialects):
- types: ``ParametrizedAttribute, TypeAttribute`` with field-annotation parameters
  (``ParameterDef`` was removed in 0.65);
- closed enums: ``EnumAttribute[StrEnum]`` + ``SpacedOpaqueSyntaxAttribute``;
- region-bearing ops: ``region_def()`` + ``traits_def(NoTerminator())``;
- it's ``func.ReturnOp`` (not ``Return``).
"""

from __future__ import annotations

import json
from io import StringIO

# ---- _common -----------------------------------------------------------------------------------

from merlin.compiler.dialects.visibility import HAS_XDSL, Visibility

if HAS_XDSL:
    _LINALG_DIALECT = None

    def linalg_dialect():
        """Keep the named signed i8 matmul's implicit body faithful to MLIR.

        xDSL 0.68 omits the casts into the i32 accumulator domain. Register a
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

        # Teach the parser the fp8 element types the corpus uses before any parse.

        register_fp8_types()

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
        from merlin.common.xdsl_parse import parse_module
        from merlin.compiler.ir.xdsl_io import DenseFloatParser

        return parse_module(make_context(*dialects), text(module), parser=DenseFloatParser)

else:  # pragma: no cover - exercised only when xDSL is absent
    Visibility = None

    def make_context(*dialects):
        return None

    def text(module, *, generic: bool = False) -> str:
        return ""

    def roundtrip(module, *dialects):
        return module


# ---- fp8 ---------------------------------------------------------------------------------------
# Make the granted xDSL kit parse the 8-bit float element types the corpus uses.
#
# The frozen ``merlin_iface`` interface grammar is target-agnostic, so a capsule may declare
# any element type the workload needs. Low-precision (fp8) capsules spell their tensors with
# MLIR's builtin 8-bit float names — ``f8E4M3FN`` and ``f8E5M2`` — e.g.
# ``tensor<32x16xf8E4M3FN>``. The pinned xDSL (0.68) predates builtin fp8 types: its type
# parser only knows ``f16/f32/f64/f80/f128`` and ``bf16``, so every fp8 capsule interface
# fails to parse out of the box (``Expected shape type``). This module fills that gap so an
# agent parsing a capsule never has to reverse-engineer the parser to register the type
# itself.
#
# It is a small, self-contained addition — two builtin-style float element types plus one
# idempotent parser hook — not a fork of xDSL. The types mirror the spelling and print form of
# xDSL's own builtin floats (bare ``f8E4M3FN`` / ``f8E5M2``, no ``!`` prefix) so parsed
# modules round-trip textually. Byte packing is intentionally left unimplemented: the contract
# surface only names these types (shapes/dtypes), it never materializes fp8 buffers here.

# The 8-bit float element-type spellings this kit teaches the parser, keyed by their exact
# MLIR bare-identifier text. These are dtype names (not target names) and match LLVM/MLIR's
# builtin fp8 formats: E4M3 with finite-only semantics, and E5M2.
FP8_TYPE_NAMES = ("f8E4M3FN", "f8E5M2")

if HAS_XDSL:
    from xdsl.dialects import builtin as _builtin

# A custom type with the same printed name fails exact type constraints on
# modern xDSL. Install the compatibility hooks only for the older interface kit.
if HAS_XDSL and not all(hasattr(_builtin, name) for name in FP8_TYPE_NAMES):
    from xdsl.dialects.builtin import _FloatType  # noqa: PLC2701 - builtin float base
    from xdsl.ir import ParametrizedAttribute
    from xdsl.irdl import irdl_attr_definition

    class _Fp8Type(ParametrizedAttribute, _FloatType):
        """Common base for the 8-bit builtin-style float element types.

        Inherits ``_FloatType`` so the printer emits the bare spelling (``print_builtin``)
        and the type is recognized as a builtin attribute — the same treatment ``bf16`` and
        ``f16`` get. Values are 8 bits wide; the packing hooks raise because the contract
        surface never encodes fp8 buffers through this path (fail closed, don't fake bytes).
        """

        @property
        def bitwidth(self) -> int:
            return 8

        @property
        def compile_time_size(self) -> int:
            return 1

        def iter_unpack(self, buffer, /):  # pragma: no cover - not used by the contract path
            raise NotImplementedError("fp8 byte packing is not modeled by the interface kit")

        def unpack(self, buffer, num, /):  # pragma: no cover - not used by the contract path
            raise NotImplementedError("fp8 byte packing is not modeled by the interface kit")

        def pack_into(self, buffer, offset, value):  # pragma: no cover - not used here
            raise NotImplementedError("fp8 byte packing is not modeled by the interface kit")

        def pack(self, values):  # pragma: no cover - not used by the contract path
            raise NotImplementedError("fp8 byte packing is not modeled by the interface kit")

    @irdl_attr_definition
    class Float8E4M3FNType(_Fp8Type):
        """!f8E4M3FN — 8-bit float, 4 exponent / 3 mantissa bits, finite-only (no inf)."""

        name = "f8E4M3FN"

    @irdl_attr_definition
    class Float8E5M2Type(_Fp8Type):
        """!f8E5M2 — 8-bit float, 5 exponent / 2 mantissa bits."""

        name = "f8E5M2"

    # Instances keyed by their MLIR bare spelling, for the parser hook.
    _FP8_BY_NAME = {
        "f8E4M3FN": Float8E4M3FNType(),
        "f8E5M2": Float8E5M2Type(),
    }

    # Sentinel marking the AttrParser class we have already patched, so repeated calls (and
    # repeated imports) stay idempotent and never wrap the hook twice.
    _PATCH_FLAG = "_merlin_fp8_parse_hook"

    def register_fp8_types() -> None:
        """Teach xDSL's builtin type parser the fp8 bare idents. Idempotent.

        xDSL resolves bare-ident number types in
        ``AttrParser._parse_optional_integer_or_float_type``; 0.68's table stops at
        ``f128``/``bf16``. We wrap that method so an ``f8E4M3FN`` / ``f8E5M2`` identifier
        resolves to the matching element type before falling back to the original logic.
        Everything else is delegated unchanged, so no other type parsing is affected.
        """
        from xdsl.parser.attribute_parser import AttrParser
        from xdsl.utils.mlir_lexer import MLIRTokenKind

        if getattr(AttrParser, _PATCH_FLAG, False):
            return

        _original = AttrParser._parse_optional_integer_or_float_type

        def _hooked(self):
            token = self._current_token
            if token.kind == MLIRTokenKind.BARE_IDENT:
                fp8 = _FP8_BY_NAME.get(token.text)
                if fp8 is not None:
                    self._consume_token()
                    return fp8
            return _original(self)

        AttrParser._parse_optional_integer_or_float_type = _hooked
        setattr(AttrParser, _PATCH_FLAG, True)

    _CONSTR_FLAG = "_merlin_fp8_float_constraint"

    def register_fp8_float_constraints() -> None:
        """Let the fp8 element types satisfy ``arith``/``math``'s "is a float" constraints. Idempotent.

        Registering the type with the PARSER is only half the job. ``arith.truncf`` / ``arith.extf``
        -- the ordinary quantize/dequantize casts -- constrain their operand and result to
        ``floatingPointLike``, which is ``ContainerOf(AnyFloatConstr)``: an ``AnyOf`` over the six
        BUILTIN float classes. An fp8 type parses fine and then fails VERIFICATION with
        ``Unexpected attribute f8E4M3FN``, which reads like a parse error but is not one.

        MEASURED: this made ``arith.truncf %x : f32 to f8E4M3FN`` unreadable, so an ordinary fp8
        requantize kernel could not be loaded at all -- on a target whose whole datapath is fp8.

        ``AnyFloatConstr`` is captured BY VALUE into ``arith.floatingPointLike`` at import, so
        rebinding the name would not reach it. The ``AnyOf`` dispatches through a per-class dict, so
        the fp8 classes are added to that dict IN PLACE on the object the constraint already holds.
        Nothing else about float verification changes: the six builtin types keep their own entries.

        On xDSL 0.68 ``arith.floatingPointLike`` and ``math.floatingPointLike`` are two
        ``ContainerOf`` wrappers around THE SAME ``AnyFloatConstr`` instance, so patching either one
        already fixes both -- verified by identity, not assumed. Both are walked anyway, and the
        insert is ``setdefault``, so this keeps working if a later xDSL gives them separate objects.
        """
        from xdsl.dialects.builtin import AnyFloatConstr
        from xdsl.irdl.constraints import BaseAttr

        for module_name in ("arith", "math"):
            try:
                module = __import__(f"xdsl.dialects.{module_name}", fromlist=["floatingPointLike"])
                container = getattr(module, "floatingPointLike")
            except (ImportError, AttributeError):
                continue
            # Older releases wrap AnyFloatConstr in ContainerOf; newer releases
            # have a scalar/vector/tensor AnyOf. Extend only these known float
            # constraints, preserving every existing type and shape constraint.
            for constraint in (container, getattr(container, "elem_constr", None), AnyFloatConstr):
                based = getattr(constraint, "_based_constrs", None)
                if not isinstance(based, dict):
                    continue
                for fp8_type in _FP8_BY_NAME.values():
                    based.setdefault(type(fp8_type), BaseAttr(type(fp8_type)))

    _LINALG_FLAG = "_merlin_fp8_linalg_body_arg_types"

    def register_fp8_linalg_named_ops() -> None:
        """Admit FP8 elements in xDSL's named Linalg parser without changing other types.

        xDSL 0.68's named-op parser asserts a fixed ``AnyFloat`` union while
        constructing the scalar region for ``linalg.copy`` and
        ``linalg.transpose``. That union cannot be extended through the IRDL
        constraint registration above. Delegate every non-FP8 operand to the
        original method so its existing checks remain authoritative.
        """
        from xdsl.dialects.builtin import MemRefType, TensorType
        from xdsl.dialects.linalg.abstract_ops import NamedOperation

        if getattr(NamedOperation, _LINALG_FLAG, False):
            return
        original = NamedOperation.body_arg_types

        def element_type(operand):
            type_ = operand.type
            return type_.get_element_type() if isinstance(type_, (MemRefType, TensorType)) else type_

        def body_arg_types(operands):
            if not any(isinstance(element_type(operand), _Fp8Type) for operand in operands):
                return original(operands)
            result = []
            for operand in operands:
                element = element_type(operand)
                result.extend((element,) if isinstance(element, _Fp8Type) else original((operand,)))
            return result

        NamedOperation.body_arg_types = staticmethod(body_arg_types)
        setattr(NamedOperation, _LINALG_FLAG, True)

    # Install the hook as a side effect of importing the kit, so any parse path that touches
    # merlin's xDSL dialects (interface load, make_context, roundtrip) can read fp8 capsules.
    register_fp8_types()
    register_fp8_float_constraints()

else:
    if HAS_XDSL:
        from xdsl.dialects.builtin import Float8E4M3FNType, Float8E5M2Type

    _FP8_BY_NAME = {name: getattr(_builtin, name) for name in FP8_TYPE_NAMES} if HAS_XDSL else {}

    def register_fp8_types() -> None:
        return

    def register_fp8_float_constraints() -> None:
        return

    def register_fp8_linalg_named_ops() -> None:
        return


# ---- ir_inspection -----------------------------------------------------------------------------
# Read-only xDSL inspection serialization; never executable compiler input.


def reconstruct_tensor(directory, descriptor, *, tensor_type):
    """Reconstruct dense storage in an explicitly supplied static, unencoded tensor.

    Existing inspection descriptors do not identify the original shaped container
    or encoding. This therefore reconstructs only the requested supported tensor,
    not an original operation/module or an executable inspection view. Raw storage
    is xDSL's representation, not a portable numeric interchange format.
    """
    from math import prod

    from xdsl.dialects.builtin import (
        BFloat16Type,
        BytesAttr,
        DenseIntOrFPElementsAttr,
        Float16Type,
        Float32Type,
        Float64Type,
        IntegerType,
        NoneAttr,
        TensorType,
    )

    from merlin.compiler.ir.lowering_audit import read_tensor_payload

    payload = read_tensor_payload(directory, descriptor)
    if not isinstance(tensor_type, TensorType) or not isinstance(tensor_type.encoding, NoneAttr):
        raise ValueError("reconstruction requires a static unencoded TensorType")
    shape = tensor_type.get_shape()
    element = tensor_type.get_element_type()
    if any(dim < 0 for dim in shape):
        raise ValueError("reconstruction requires a static unencoded TensorType")
    if isinstance(element, IntegerType):
        if element.width.data not in (8, 16, 32, 64):
            raise ValueError("unsupported inspection tensor element type")
    elif not isinstance(element, (Float16Type, BFloat16Type, Float32Type, Float64Type)):
        raise ValueError("unsupported inspection tensor element type")
    if list(shape) != descriptor["shape"] or str(element) != descriptor["element_type"]:
        raise ValueError("requested tensor type differs from inspection descriptor")
    if len(payload) != prod(shape) * element.compile_time_size:
        raise ValueError("inspection tensor storage does not match its static type")
    return DenseIntOrFPElementsAttr(tensor_type, BytesAttr(payload))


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


def record_stage(audit, name: str, module, *, generic: bool = False) -> None:
    """Serialize in the caller's executable syntax for exact-byte attribution.

    With no audit directory the module is serialized only if an open compile trace wants this stage
    (:func:`merlin.compiler.ir.compile_trace.observe` renders lazily); with one, the audit reports it."""

    if audit.directory is None:
        from merlin.compiler.ir import compile_trace

        compile_trace.observe(name, pipeline=audit.record["producer"], render=lambda: text(module, generic=generic))
        return

    tensors = []

    def tensor_sink(payload, *, element_type, shape):
        descriptor = audit.tensor(payload, element_type=element_type, shape=shape)
        tensors.append(descriptor)
        return descriptor

    inspection = compact_text(module, tensor_sink=tensor_sink) if audit.mode in {"compact", "both"} else None
    audit.stage(
        name,
        text(module, generic=generic),
        inspection=inspection,
        inspection_tensors=tensors if inspection is not None else None,
    )
