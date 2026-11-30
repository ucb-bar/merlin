"""Compatibility exports for :mod:`merlin.contracts.dialects.tile_runner`."""

if __name__ == "__main__":
    from runpy import run_module

    run_module("merlin.contracts.dialects.tile_runner", run_name="__main__")
else:
    from merlin.contracts.dialects.tile_runner import run
