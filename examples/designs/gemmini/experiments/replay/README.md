# Gemmini replay tools

- [Historical study](historical/) rebuilds candidate and proof evidence for the frozen October 26 roster. Run `historical_capsules.py --help` for the pinned archive inputs. `historical_source.py` re-exports the six source-screen cases when the retained inputs are available. The sibling test files become replay tests in the generated output directory.
- [Validation examples](validation/) cover padded convolution equivalence, calibrated readout, and execution of a capsule on Spike. Run `eqsat_convolution.py --help` or `spike_capsule.py --help` from an environment with the relevant dependencies. Run the tests with `python -m pytest examples/designs/gemmini/experiments/replay/validation`. [Equality saturation and Lean replay](../../../../../docs/equality-saturation.md)

For an existing historical index, pass the portable spec snapshot identified by its `design_sha256`. For new runs, prepare a fresh snapshot from the current Gemmini spec with Notebook 02.
