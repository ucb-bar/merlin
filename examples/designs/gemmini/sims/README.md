# Gemmini simulators

The [runtime and execution notebook](../../../tutorials/10-runtime-and-execution.ipynb) surveys the host's configured platforms and runs one self-checking Gemmini ELF on the local engines.

| Fidelity | Options in preference order | Evidence |
| --- | --- | --- |
| Functional | `spike` | Instruction semantics |
| Cycle approximate | `spike-timing` | Estimated cycles from a timing model. Messages and tables also call it Annotated Spike |
| Cycle accurate | `gsim`, `verilator` | Execution on elaborated RTL |
| FPGA simulation | `firesim` | Execution on the declared FPGA platform |

Merlin checks availability and build pins before selecting an engine. Use `--engine NAME` to request one engine. The verdict records the actual engine and build. Spike executes Gemmini commands synchronously, so use RTL or command-trace checks for ordering and fence behavior.

## Sources that are forks

Two engines build from public forks:

| Engine | Fork | What it adds to the upstream project |
|---|---|---|
| `gsim` | [copparihollmann/gsim](https://github.com/copparihollmann/gsim) | A Chipyard test harness for the gsim emulator: TSI loader, UART and the `mm_magic` memory model |
| `spike-timing`, and `spike`'s `libgemmini.so` | [copparihollmann/riscv-isa-sim-gemmini](https://github.com/copparihollmann/riscv-isa-sim-gemmini) | A timing model for [Spike](https://github.com/riscv-software-src/riscv-isa-sim) that prices every executed instruction and Gemmini command, and a `libgemmini` that decodes local addresses as the RTL does |

## Checking and repinning

```sh
merlin oot sims --target gemmini          # every level: options in order, available, pin, and which one would run
merlin oot sims --target gemmini --check  # exit 1 when an installed option differs from its pin
merlin oot sims --repin gsim              # maintainers, after a rebuild: rewrite gsim's entry from this host and print the diff
```

Each declaration pins the SHA-256 of a simulator binary. A binary you build from the same sources has another digest, so `--check` reports a mismatch on a new host. Run `--repin` once for each engine you built and keep the changed file. `--repin` reads the binary digests, the source commits and any build settings the engine reports. It refuses a source checkout with uncommitted changes. To run once on a build that differs from its pin, pass `--unpinned` to the run command. The verdict then records `engine_build.pinned` as false.

## Code placement noise

`run.placement_cycles` is how far the cycle count of identical code moves when only its address changes: 56 cycles for `gsim` and `verilator`, 65 for `spike-timing`. `oot_compare` treats a smaller difference between two programs as none.

To measure it for another engine, link the same small products at each of 8 offsets within one 64-byte line and take the largest gap between the best and the worst offset. The pinned values come from 12 random products with `max_dim` 32. The Verilator build shares gsim's RTL and memory model, so it uses gsim's value.

## More pages

- [Variables a host sets](variables-a-host-sets.md): where Merlin finds each build on a host
