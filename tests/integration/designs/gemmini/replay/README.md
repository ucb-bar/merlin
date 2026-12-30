# Gemmini replay tools

Two separate sets of tools live here.

- [`validation/`](validation/) holds three tests and two helper scripts: padded convolution equivalence by [equality saturation](../../../../../docs/04-derive-tests-and-proofs/find-equivalent-forms-by-equality-saturation.md), a calibrated readout, and a capsule executed on Spike. Run them with `python -m pytest tests/integration/designs/gemmini/replay/validation`. `eqsat_convolution.py --help` and `spike_capsule.py --help` describe the scripts.
- [`historical/`](historical/) replays an archived benchmark study of the Gemmini design with the current compiler and timing engine.

## The archived study

The archive holds the cases of an earlier Gemmini benchmark study. For each case it has a receipt, the program captured from PyTorch, the kernel objects the compilers of that study produced, and their measurements.

The archive is not distributed with this repository, so nothing in `historical/` runs without it. Each script takes the archive directory as an argument and refuses files whose SHA-256 differs from the digests it pins.

| Script | What it checks |
| --- | --- |
| `historical_capsules.py SPEC ARCHIVE OUT` | Runs region discovery on every archived program and writes the candidates, their proof obligations and `index.json` to `OUT`. `--lean-project` also checks the proofs with Lean. |
| `historical_source.py` | Exports again, through model2MLIR, the six cases archived as PyTorch source only, and compares the results with PyTorch and with the archived outputs. |
| `timing_reference.py` | Links the archived kernel objects of one compiler into the current harness and times them. |

`historical_replay_test.py` and `historical_source_test.py` are templates. Each script copies one beside the `index.json` it writes, where it runs as an ordinary pytest file. In this folder they skip.

The copied tests read these variables:

| Variable | Set it to |
| --- | --- |
| `MERLIN_HISTORICAL_REPLAY` | The archive directory, when it is no longer at the path `index.json` records as `archive_hint`. |
| `MERLIN_DESIGN_SPEC` | Optional. The design specification whose digest `index.json` records as `design_sha256`; the test then repeats discovery. For a new index, prepare the specification from the current Gemmini design with the [experiment preparation notebook](../../../../../examples/tutorials/02-experiment-prep.ipynb). |
| `MERLIN_LEAN_PROJECT`, `MERLIN_LAKE` | Optional. A Lean project and the `lake` executable; the test then checks every certificate. |

<a id="rebuild-the-no-reference-timing-comparison"></a>
## Rebuild the timing reference

`timing_reference.py` needs the extracted archive (`kernel-reproducibility-inventory.json`, `kernels/`, `measurements/`), the directory with the study's `cases.json` (`MERLIN_HISTORICAL_FIXTURES`), the directory with its `summary.json` (`MERLIN_HISTORICAL_CAPTURES`), a destination that does not exist yet, and the Annotated Spike build pinned in [`sims/cycle-approx.json`](../../../../../examples/designs/gemmini/sims/cycle-approx.json).

```sh
python tests/integration/designs/gemmini/replay/historical/timing_reference.py \
    --archive path/to/archive --fixtures "$MERLIN_HISTORICAL_FIXTURES" \
    --captures "$MERLIN_HISTORICAL_CAPTURES" --jobs 8 --out out/historical/timing-reference
```

The script checks the inventory, objects, interfaces and tensor hashes of the archived compiler that `SYSTEM` names in the script. It binds each argument by tensor name, links the archived object into the current harness, runs one complete warm-up and measures one complete invocation. The harness compares the outputs with the archived expected outputs. Each case directory holds the adapter, the executable and the counter report.

Pass the resulting `historical-reference.json` as `MERLIN_HISTORICAL_TIMING_REFERENCE`. The paired score uses the newly modeled cycles. The optional field `firesim_cycles` holds the median of the archived FPGA measurements, for context. Only the evaluator reads the archived objects.
