"""Compatibility imports for :mod:`merlin.testgen.quantization.floating`."""

from merlin.testgen.quantization.floating import (
    _inputs,
    _model,
    capture,
    replay,
    verify_frontend_roundtrip,
)

__all__ = ["capture", "replay", "verify_frontend_roundtrip"]
