"""Merlin-owned assembly and execution of compiled programs."""

from .graph import LinkedGraph, assemble_regions, link_calls, link_regions

__all__ = ["LinkedGraph", "assemble_regions", "link_calls", "link_regions"]
