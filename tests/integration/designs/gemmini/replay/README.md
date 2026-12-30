# Gemmini replay tools

- [Historical study](historical/) rebuilds candidate and proof evidence for the frozen October 26 roster. Run `historical_capsules.py --help` for the pinned archive inputs. `historical_source.py` re-exports the six source-screen cases when the retained inputs are available. The sibling test files become replay tests in the generated output directory.
- [Validation examples](validation/) cover padded convolution equivalence, calibrated readout, and execution of a capsule on Spike. Run `eqsat_convolution.py --help` or `spike_capsule.py --help` from an environment with the relevant dependencies. Run the tests with `python -m pytest tests/integration/designs/gemmini/replay/validation`. [Equality saturation and Lean replay](../../../../../docs/equality-saturation.md)

For an existing historical index, pass the portable spec snapshot identified by its `design_sha256`. For new runs, prepare a fresh snapshot from the current Gemmini spec with Notebook 02.

## Rebuild the no-reference timing comparison

Use the extracted paper archive containing `kernel-reproducibility-inventory.json`,
`kernels/` and `measurements/`. Set the fixture and capture variables to the
frozen paper inputs. Use an empty destination path and the same pinned
Annotated Spike installation as the study.

```sh
python tests/integration/designs/gemmini/replay/historical/timing_reference.py \
    --archive "$MLSYS_ARCHIVE" --fixtures "$MERLIN_PAPER_FIXTURES" \
    --captures "$MERLIN_PAPER_CAPTURES" --jobs 8 --out out/paper/no-reference
```

The replay checks the inventory, objects, interfaces and tensor hashes for
`F10-FULL-NOREF-NOCCA`. It binds each argument by tensor name, links the frozen
object into the current harness, runs one complete warmup and measures one
complete invocation. The harness checks the outputs against the archived goldens.
Each case directory contains the adapter, executable and counter report.

Use the resulting `paper-reference.json` as `MERLIN_PAPER_TIMING_REFERENCE`.
The paired score uses the new modeled cycles. The optional `firesim_cycles`
field records the median of archived warm hardware medians for context. These
historical objects are evaluator inputs only.
