# VTA

The tensor accelerator of TVM, driven by **instruction packets**. The design follows the Xilinx implementation with the sizes of the simulator configuration.

| Fact | Value |
|---|---|
| Batch and block | 1 and 16 |
| Command FIFO per engine | 512 packets |
| Dependency FIFO per direction | 1,024 tokens |
| Product | `sum = prior + Σ x · w`, 8-bit operands into a wrapping 32-bit accumulator |
| Other functions | Minimum, maximum, wrapping add and signed shift, all on the accumulator |

Each micro-op updates one accumulator row. A second visit reads the new value. The ALU takes either a source row or a sign-extended 16-bit immediate. With an immediate, the ALU still reads the source row and discards its value. The row may be uninitialized, but software must still order writes to it. A shift takes the low five bits as a signed count.

One row address selects a whole tile. The default weight tile holds 256 bytes. Two 1,024-bit memory slices deliver its halves together. The input and output tiles each fit in a single 128-bit slice.

The hardware source writes the low output byte even when it clears the accumulator. The C++ simulator clears the accumulator and uses the full shift count. Chisel suppresses the output write on reset.

## Check it

```sh
spec=examples/designs/vta/spec
merlin design lint "$spec" --python --effects
merlin design system "$spec" --out "$OUT/vta.json"
python -m pytest -q tests/unit/contracts/test_packet_dependencies.py tests/integration/contracts/test_packet_execution.py
```

The [packet checker](../../../src/merlin/testgen/qualification/packets.py) replays a packet program against the declared queues, memory geometry and equations. Queues retire in order and tokens order the modules against each other. The checker rejects uninitialized operands, unordered conflicts and programs the finite queues cannot complete.

For a runnable comparison, start with `blocked_dense` in the [upstream schedules](kernels/). [Profile the workload](../../../docs/10-run-programs/run-one-binary-on-several-simulators.md#profile-an-upstream-workload) with [FSIM, LPN and TSIM](sims/) for operation counts, estimated cycles and Chisel RTL cycles.

The queue depths come from `hardware/xilinx/scripts/vivado.tcl`. The C simulation wrapper uses eight-entry streams. The Chisel design uses 512-entry command queues, saturating eight-bit dependency counters and 2,048 micro-ops, compared with 8,192 in this spec. FSIM also differs on accumulator reset readout. Fetch stalls, memory visibility and timing still need measurements on the selected Xilinx build.

The `tvm-vta` sources are pinned in [`provenance/sources.json`](provenance/sources.json). [External references of the bundled designs](../../../docs/03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) compares the design with the HLS C++.
