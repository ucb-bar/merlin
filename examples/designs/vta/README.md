# VTA

The tensor accelerator of TVM, driven by **instruction packets**. The design follows the Xilinx implementation with the sizes of the simulator configuration.

| Fact | Value |
|---|---|
| Batch and block | 1 and 16 |
| Depth of the token queues between its modules | 8 |
| Product | `sum = prior + Σ x · w`, 8-bit operands into a wrapping 32-bit accumulator |
| Other functions | Minimum, maximum, wrapping add and signed shift, all on the accumulator |

Each micro-op updates the accumulator row it addresses once, and a second visit reads the new value. The second operand of the four functions can be a sign-extended 16-bit immediate. The unit still reads the source row then. A shift takes the low five bits as a signed count.

The hardware source writes the low output byte even when it clears the accumulator. The C++ simulator of the same project treats this readout differently, and the design follows the hardware source.

## Check it

```sh
spec=examples/designs/vta/spec
merlin design lint "$spec" --python --effects
merlin design system "$spec" --out "$OUT/vta.json"
python -m pytest -q tests/unit/contracts/test_packet_dependencies.py tests/integration/contracts/test_packet_execution.py
```

The [packet checker](../../../src/merlin/testgen/qualification/packets.py) replays a packet program against the declared queues, the memory geometry and the equations. Queues retire in order and tokens order the modules against each other. It refuses a read of a local row nothing produced, unordered conflicts and a program the finite queues cannot complete. A legal order alone does not show that every read sees one determined value.

For a runnable comparison, start with `blocked_dense` in the [upstream schedules](kernels/). [Profile the workload](../../../docs/10-run-programs/run-one-binary-on-several-simulators.md#profile-an-upstream-workload) with [FSIM, LPN and TSIM](sims/) for operation counts, estimated cycles and Chisel RTL cycles.

The Xilinx design still needs measurements of fetch stalls, external memory visibility, pipeline overlap and timing. The Chisel model has a different queue depth. FSIM also differs on accumulator reset readout.

The `tvm-vta` sources are pinned in [`provenance/sources.json`](provenance/sources.json). [External references of the bundled designs](../../../docs/03-check-a-design-against-hardware/external-references-of-the-bundled-designs.md) compares the design with the HLS C++.
