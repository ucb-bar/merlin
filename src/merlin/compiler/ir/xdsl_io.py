# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/ir/xdsl_io.py
"""Bit-preserving xDSL dense-float I/O."""

from __future__ import annotations

from xdsl.dialects.builtin import AnyFloat, DenseIntOrFPElementsAttr
from xdsl.printer import Printer

from merlin.common.dense_float_parser import DenseFloatParser

# ---- dense_float_ir ----------------------------------------------------------------------------
# Bit-preserving dense float IO at Merlin's xDSL boundary.
#
# xDSL 0.68 reads unquoted dense float hex literals as numeric integers, and
# its default printer decodes/re-encodes NaNs. Keep actual bytes authoritative.
# All grammar, shape checks and non-floating literals remain xDSL-owned. These
# adapters confer no numerical equivalence or permission to change arithmetic.


class DenseFloatPrinter(Printer):
    """Use MLIR's raw-byte form, retaining NaN payloads and signed zeros."""

    def print_bytes_literal(self, bytestring):
        # Match xDSL's byte escaping exactly, preserving every byte value.
        escaped = []
        for byte in bytestring:
            if byte == 0x5C:
                escaped.append("\\\\")
            elif byte == 0x22 or byte < 0x20 or byte >= 0x7F:
                escaped.append(f"\\{byte:02X}")
            else:
                escaped.append(chr(byte))
        self.print_string('"' + "".join(escaped) + '"')

    def print_attribute(self, attribute):
        if isinstance(attribute, DenseIntOrFPElementsAttr) and isinstance(attribute.get_element_type(), AnyFloat):
            data = attribute.data.data
            width = attribute.get_element_type().compile_time_size
            # Compare bytes: NaN equality and +0/-0 equality cannot identify splats.
            if data and data == data[:width] * (len(data) // width):
                data = data[:width]
            self.print_string(f'dense<"0x{data.hex().upper()}"> : ')
            self.print_attribute(attribute.type)
            return
        super().print_attribute(attribute)


__all__ = ["DenseFloatParser", "DenseFloatPrinter"]
