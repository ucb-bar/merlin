# Select the vector unit profile

The design declares one optional variant: the Rocket host with the scalar vector unit, which adds BF16 add and multiply with an immediate operand. A profile is a JSON record of the hardware you built. `--profile` takes the path to that file.

```sh
merlin design export examples/designs/mx_gemmini/spec \
  --profile "$MX_VPU_PROFILE" \
  --out out/mx-vpu-design
python -m mx_gemmini_support.prep_oot --design out/mx-vpu-design \
  --vpu-profile "$MX_VPU_PROFILE" --resident-vpu --out out/mx-vpu-compiler
```

The second command comes from the backend repository [mx-gemmini-mlir](https://github.com/ucb-bar/mx-gemmini-mlir). It installs the lowering for the Rocket host.

## What the loader checks

The loader compares the vector unit and the storage geometry of the profile with the design. Only the 16-lane Rocket profile with a vector unit loads. The export records the digests of the profile and of the design sources beside its output.

## Where the values come from

| Value | Source |
|---|---|
| Rounding of the two operations | [nums.py](spec/nums.py) |
| Selector values and register ownership | [sw.py](spec/sw.py) derives them from the decoded cases in [isa.py](spec/isa.py) |
| Row limit | The encoded row count, the widths of the source and result addresses, the bank size and the two physical spans |

The Rocket backend processes eight lanes per row. It uses two disjoint scratchpad spans aligned for DMA and issues a fence when it completes.

The profile adds the scalar operations to the compiler views that exist without it. Whether packed operations are available, and whether timing is qualified, stays a check of the backend for each profile.
