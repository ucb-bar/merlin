# Gemmini specification references

The four files in `spec/` describe the software interface (`sw.py`), numerical behavior (`nums.py`), instructions (`isa.py`), and application requirements (`app.py`). They are copied unchanged from the current specification working copy.

These files retain imports of specification libraries and other design modules that are not included here. They are reference inputs for the public-contract migration, not a standalone executable specification. No private specification implementation, hardware blocks, or dependencies have been copied.

`provenance/sources.json` records the source commit, exact file hashes, and whether each working-copy file differs from that commit. Applicable source and dependency notices are retained under `provenance/`.

## RTL facts

`merlin circt extract` lowers the elaborated FIRRTL with CIRCT, keeping the Chisel source locations. It then extracts the command decode, operand fields, memories and compute arrays. Each fact cites the CIRCT operation and Scala line it comes from. The values below come from Gemmini `8c3f9923` in chipyard 1.14.0 (`GemminiRocketConfig`), lowered with firtool 1.75.0. This is not the Gemmini revision pinned by the specification.

```sh
export MERLIN_FIRTOOL=$CHIPYARD/.conda-env/riscv-tools/bin/firtool
export MERLIN_CIRCT_OPT=$CHIPYARD/.conda-env/riscv-tools/bin/circt-opt
merlin circt extract \
  --fir $CHIPYARD/sims/verilator/generated-src/chipyard.harness.TestHarness.GemminiRocketConfig/chipyard.harness.TestHarness.GemminiRocketConfig.fir \
  --top Gemmini --source-root $CHIPYARD --command 'Gemmini:io_cmd_bits_*' \
  --name gemmini --out out/tools/circt/gemmini
merlin circt show out/tools/circt/gemmini --kind command
merlin circt show out/tools/circt/gemmini command.io_cmd_bits_inst_funct
```

Open `out/tools/circt/gemmini/report.html` to browse every fact beside its source lines. On this configuration the decode covers funct 0–24 and 126, each named from `GemminiISA.scala`. `LoopMatmul` also accepts funct 25 through the range `funct <= LOOP_WS_CONFIG_SPAD_C`. The scratchpad is 4 × 4096 × 128 bits (256 KiB), the accumulator is 2 × 512 × 512 bits (64 KiB), and the mesh is 16 × 16 `MacUnit`s with 8-bit inputs.
