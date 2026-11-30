"""Generate tests from accelerator contracts and captured frontend programs."""

from pathlib import Path

from .matmul import case_digest, case_operands, declared_digests, draw_cases, generate_matmul

# Published OOT tests import the original module names. Python looks in this
# directory for those re-exports only when the canonical package has no match.
__path__.append(str(Path(__file__).with_name("_compat")))

__all__ = ["case_digest", "case_operands", "declared_digests", "draw_cases", "generate_matmul"]
