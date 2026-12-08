"""Decoded Gemmini design. Build the blocks and their connections in sys.py."""

from pathlib import Path

# The upstream software view imports its architecture binding as a sibling.
__path__.append(str(Path(__file__).with_name("_support")))
