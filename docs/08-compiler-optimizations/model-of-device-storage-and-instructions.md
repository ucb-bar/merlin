# Model of device storage and instructions

The machine is Merlin's model of how much storage a device has and which instructions reach it. After this page you can print it and **check it against the RTL**.

## Print the declared view

```console
$ merlin design inspect examples/designs/gemmini/spec
"memories": {"scratchpad": {"rtl_fact": "storage.ScratchpadBank.mem", "bytes": 262144,
                            "banks": 4, "row_bytes": 16, "rows": 16384, ...},
             "accumulator": {"rtl_fact": "storage.TwoPortSyncMem.mem", "bytes": 65536,
                             "banks": 2, "row_bytes": 64, "rows": 1024, ...}}
```

These numbers come from the design alone. `rtl_fact` names the **RTL** memory each one claims to describe.

## Check it against the RTL

Pass the RTL facts written by `merlin circt extract`, and Merlin compares every quantity both sources speak to:

```sh
merlin design inspect examples/designs/gemmini/spec --facts "$FACTS"
```

A memory must match its named RTL store in capacity, row width and bank count. The tile edge must match the compute array, and each instruction an RTL command of equal mask and value. A disagreement raises `GeometryDisagreement` or `DecodeDisagreement` with both values and their sources. A quantity neither source determines stays unknown. The docstring of [derive.py](../../src/merlin/compiler/schedule/derive.py) gives the exact rules.

A design can describe an instruction and still forbid compilers to emit it. The machine carries that list, so command checks and emission refuse them.

Next: [Common compute abstraction (CCA)](../09-common-compute-abstraction/README.md)
