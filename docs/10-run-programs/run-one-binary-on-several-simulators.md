# Run one binary on several simulators

You can run one ELF on several engines and compare what each reports. The ELF must implement Merlin's self-checking harness, so take one from a build record together with its digest:

```sh
merlin runtime run-elf "$ELF" --target gemmini --engine spike-timing \
  --engine gsim --sha256 "$DIGEST" --out "$RUN/replay"
```

`elf-replay.json` records the build identities, **correctness** and the cycles of each timed engine.

`merlin runtime trace-grouped-elf` records the commands a grouped call issues and gives no timing. `merlin runtime run-flat` replays a flat program, an image with a load map in place of ELF headers, and checks function only.

## Profile an upstream workload

Use `merlin oot sims --target vortex` to see which options support profiling.
Set `MERLIN_BENCHMARKS` to a trusted checkout of
[merlin-benchmarks](https://github.com/ucb-bar/merlin-benchmarks) and follow
its build instructions. Here `out` is the directory containing those builds.

```sh
for engine in simx rtlsim; do
  merlin oot profile --target vortex --engine "$engine" --build "$out/vortex/build" \
    --case sgemm2 > "$out/$engine.json"
done
for engine in fsim lpn tsim; do
  merlin oot profile --target vta --engine "$engine" --build "$out/vta" \
    --case blocked_dense > "$out/$engine.json"
done
python3 "$MERLIN_BENCHMARKS/tools/compare.py" "$out/simx.json" "$out/rtlsim.json"
python3 "$MERLIN_BENCHMARKS/tools/compare.py" "$out/lpn.json" "$out/tsim.json"
```

Omit `--case` to run all seven checked workloads per design. Each report
has `advisory` set to true. These profiles run independently of ELF grading.

Vortex reports both core busy cycles and elapsed launch cycles. Compare
SimX estimates with RTLsim on the same kernel image. SimX also identifies
hot PCs.

VTA FSIM counts operations and bytes. Its timer measures host time. LPN
estimates cycles from FSIM's instruction trace. TSIM reads the Chisel **RTL**
cycle counter. Compare the two on matching timing traces. The Xilinx
implementation still needs its own timing measurements.

The design declares a small interface under `sims/`. For example, the
VTA option contains

```json
{
  "run": {
    "profile": {"interface": "jsonl", "runner": "targets/vta/run/profile", "model": "fsim"}
  }
}
```

The executable runs under the selected benchmark checkout and receives
`BUILD [--case NAME]`. It writes one JSON object per checked case to stdout
and diagnostics to stderr. Each object must identify the declared `model`,
the simulator binary's `model_sha256`, the `workload` and `checked: true`.
Merlin rejects mixed builds and preserves the model's own counters.

## Analyze a loop directly

For RVV, put a RISC-V build of LLVM MCA on PATH. Place the vector state at
the start of the input, before the instructions that use it.

```asm
# LLVM-MCA-RISCV-SEW E32
# LLVM-MCA-RISCV-LMUL M4
vfmacc.vf v0, ft0, v16
addi t1, t1, -1
```

```sh
merlin oot profile --target rvv --engine llvm-mca --input inner.s --iterations 100
```

The RVV declaration selects the SiFive X280 scheduling model. Inspect
`report.CodeRegions` for resource pressure and predicted cycles on that
CPU. This estimate excludes cache misses and can't establish Saturn timing.

Next: [Run experiments](../11-run-experiments/README.md)
