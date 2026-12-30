# Common compute abstraction (CCA)

CCA reads accelerator programs. It lifts the **device commands** out of a binary or a planned schedule, traces every operand back to the transfer that supplied it, and compares two programs on that basis. After this page you know what a finding is and where CCA gets its knowledge of a device.

```text
expert program ─────► lift ──┐
                             ├─► compare uses and transfers ──► try a rewrite
compiler output ────► lift ──┘                                       │
       ▲                                                             │
       └────────── check emitted commands, outputs and cycles ◄──────┘
```

## The idea in one example

Two programs compute with the same 16-byte weight. The candidate, typically the output of your compiler, loads it twice. The expert program loads it once:

```text
candidate:  load W   read W            load W   read W
expert:     load W   read W   read W
```

The unit test [test_analysis.py](../../tests/unit/tools/cca/test_analysis.py) builds both lifts by hand and compares them:

```python
result = compare(_candidate(), expert)
assert result["opportunities"][0]["candidate_loads"] == [0, 3]
assert result["opportunities"][0]["expert_loads"] == [0]
assert result["opportunities"][0]["logical_ranges"] == (("weight", 0, 16),)
assert result["opportunities"][0]["status"] == "hypothesis"
```

CCA reports one opportunity: commands 0 and 3 of the candidate load what the expert loads once. Addresses differ between the two programs, so the match is by logical range, bytes 0 to 16 of the buffer `weight`. The status stays **`hypothesis`** until a rewritten program is graded.

The next test in the file puts a host write or an unknown effect between the two loads, and CCA reports nothing. An effect CCA cannot resolve breaks the chain. That holds for every finding.

## The design boundary

CCA contains no knowledge of a particular accelerator. Commands that read a program take `--target`, the spec directory of a [design](../01-describe-a-design/README.md), and `--facts`, the RTL facts written by `merlin circt extract`. Everything CCA knows about a device comes from these two.

A design pins its expert sources in `kernels/<collection>.json`. To inspect
[MX-Gemmini programs](../../examples/designs/mx_gemmini/kernels/compiler-dev.json)
from the benchmark checkout, run

```sh
merlin cca experts examples/designs/mx_gemmini/kernels/compiler-dev.json \
  --checkout "$MERLIN_BENCHMARKS/targets/mx-gemmini/upstream/npu-exploration" --out "$out/mx-sources"
```

Merlin reads the pinned Git commit, even if you have edited the working tree.
A collection selects filenames with `pattern` or `patterns`. Set `recursive`
to preserve matching subdirectories. The export includes file hashes, a
verified license and any declared notice. It gives you sources to inspect.
Building and [profiling](../10-run-programs/run-one-binary-on-several-simulators.md)
a program are separate steps.

[Tutorial 07](../../examples/tutorials/07-cca.ipynb) walks through a lift. Once you have findings, a [calibrated estimate](decide-when-to-measure-a-rewrite.md) says which of them deserve a timed trial.

## Pages in reading order

1. [Inspect a schedule before code generation](inspect-a-schedule-before-code-generation.md)
2. [Compare a binary with expert code](compare-a-binary-with-expert-code.md)
3. [Inspect the commands of a sequencer](inspect-the-commands-of-a-sequencer.md)
4. [Close a gap to expert code](close-a-gap-to-expert-code.md)
5. [Decide when to measure a rewrite](decide-when-to-measure-a-rewrite.md)
6. [Measure whether a schedule change pays](measure-whether-a-schedule-change-pays.md)

Next: [Inspect a schedule before code generation](inspect-a-schedule-before-code-generation.md)
