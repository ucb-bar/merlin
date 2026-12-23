"""The xDSL parser that keeps the hex words of dense floats, for the compiler and for the evaluator that may not import it."""

from xdsl.dialects.builtin import AnyFloat, BytesAttr, DenseIntOrFPElementsAttr
from xdsl.parser import Parser
from xdsl.utils.mlir_lexer import MLIRLexer, MLIRTokenKind


class _Names(dict):
    def copy(self):
        return self


class ScopedParser(Parser):
    """xDSL's parser without its copy of every visible name for each region.

    It is for captured models of hundreds of megabytes, whose one function keeps hundreds of thousands of names visible.

    xDSL puts that copy back when the region ends. Here all regions share one table, and each drops the names that it
    defined. They are the newest ones, since xDSL refuses a second definition of a visible name.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ssa_values = _Names(self.ssa_values)

    def parse_optional_region(self, arguments=None):
        outer = len(self.ssa_values)
        region = super().parse_optional_region(arguments)
        while len(self.ssa_values) > outer:
            self.ssa_values.popitem()
        return region


class DenseFloatParser(ScopedParser):
    """Retain typed hex bit patterns without passing them through Python floats.

    The parent parses and validates the complete dense grammar. Hex float leaves
    use a temporary zero during its packing, then their exact original bytes replace
    those slots. This also avoids overflow and signaling-NaN quieting in conversion.
    Nested attribute parsing has its own saved leaf list, never global parser state.
    """

    class _DenseElement(Parser._TensorLiteralElement):
        def to_type(self, parser, type):
            leaves = getattr(parser, "_dense_float_leaves", None)
            if leaves is None:
                return super().to_type(parser, type)
            raw = None
            if isinstance(type, AnyFloat):
                lexer = MLIRLexer(self.span.input)
                lexer.pos = self.span.start
                token = lexer.lex()
                signed = token.kind == MLIRTokenKind.MINUS
                if signed:
                    token = lexer.lex()
                hexadecimal = token.text.lower().startswith("0x")
                if signed and hexadecimal:
                    parser.raise_error(
                        "Floating-point hex bit patterns cannot have a sign prefix", at_position=self.span
                    )
                if hexadecimal:
                    try:
                        raw = self.value.to_bytes(type.compile_time_size, "little")
                    except (OverflowError, ValueError) as exc:
                        parser.raise_error(
                            f"Floating-point bit pattern does not fit {type}: {exc}", at_position=self.span
                        )
            leaves.append(raw)
            return 0.0 if raw is not None else super().to_type(parser, type)

    def _parse_tensor_literal_element(self):
        element = super()._parse_tensor_literal_element()
        return self._DenseElement(element.is_negative, element.value, element.span)

    def parse_dense_int_or_fp_elements_attr(self, type):
        previous = getattr(self, "_dense_float_leaves", None)
        self._dense_float_leaves = []
        try:
            attribute = super().parse_dense_int_or_fp_elements_attr(type)
            leaves = self._dense_float_leaves
            if not any(raw is not None for raw in leaves):
                return attribute
            data = bytearray(attribute.data.data)
            width = attribute.get_element_type().compile_time_size
            if len(leaves) == 1:
                data[:] = leaves[0] * len(attribute)
            else:
                for index, raw in enumerate(leaves):
                    if raw is not None:
                        data[index * width : (index + 1) * width] = raw
            return DenseIntOrFPElementsAttr(attribute.type, BytesAttr(bytes(data)))
        finally:
            self._dense_float_leaves = previous
