# Gemmini design description

The four views in `spec/` describe the software interface (`sw.py`), numerical behavior (`nums.py`), instructions (`isa.py`), and application requirements (`app.py`). `config.py` owns their selected parameters and derived geometry. They use the [shared public format](../../../docs/design-format.md), with no private specIR imports. The selected description includes all 27 instruction encodings and the raw signed-i8, i32-output matrix path. `isa.py` forbids compilers for this design to emit the hardware loops, `LOOP_WS` and `LOOP_CONV_WS` with their configuration commands (`"compiler_use": {'policy': 'forbidden', ...}` on their rows); they stay in the catalog so programs that use them are still decoded and lifted. MX-Gemmini's `isa.py` allows the same loops.

`merlin design inspect examples/designs/gemmini/spec` validates the description. `merlin design generate examples/designs/gemmini/spec --case three_panels --out out/scratch/design-tests/gemmini/three-panels` constructs a deterministic $16 \times 48$ by $48 \times 16$ test, with standard MLIR, concrete inputs and exact expected outputs. The reference computes each 16-element reduction panel using the declared wrapping arithmetic and combines panels in the accumulator. Generation does not run a backend or establish device execution.

`provenance/sources.json` records source identities, hashes of the earlier reference files, and hashes of the public descriptions. The original reference copies remain in Git history. Instruction lifecycle, synchronization and narrowed-readout execution are not yet bound to public equations. Those limits are recorded in the views rather than treated as established behavior. Applicable source and dependency notices remain under `provenance/`.

## RTL facts

`merlin circt extract` lowers the elaborated FIRRTL with CIRCT, keeping the Chisel source locations. It then extracts the command decode, operand fields, memories and compute arrays. Each fact cites the CIRCT operation and Scala line it comes from. The values below come from Gemmini `8c3f9923` in chipyard 1.14.0 (`GemminiRocketConfig`), lowered with firtool 1.75.0. The SpecIR provenance at `adec5514` pins this same Gemmini revision. Replaying its annotated firtool invocation reproduced the qualified HW MLIR byte for byte (SHA-256 `7c9dd3a5497b4dbdee6f711188340c40fdd2cbe65e27f3381e8e721440bf254d`).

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

Open `out/tools/circt/gemmini/report.html` to browse every fact beside its source lines. On this configuration the accepted functs are 0–25 and 126, each named from `GemminiISA.scala`. Equality compares decode 0–24 and 126. `LoopMatmul` accepts 25 only through the range `funct <= LOOP_WS_CONFIG_SPAD_C`; no case handles it. The catalog's `accepted` list records how each value is accepted. The scratchpad is 4 × 4096 × 128 bits (256 KiB), the accumulator is 2 × 512 × 512 bits (64 KiB), and the mesh is 16 × 16 `MacUnit`s with 8-bit inputs.

## Lifting commands from programs (CCA)

`merlin cca lift` runs a linked RISC-V program on an exact scalar emulator (RV64IMAFDC). It treats every word that is not a scalar instruction as a Gemmini command, classified by the funct catalog in the RTL facts. For each command it records the rs1/rs2 values and the chain of instructions that produced them. It also records the payload fields, each linked to the RTL slices that read those bits, plus the natural loops around it, with exact counts. The fields, the payload form a command takes (CONFIG's `config_type` selects execute, load, store or normalization), the registers each command reads, the `xd` bit that makes it write `rd`, and the custom-3 opcode (decoded by Rocket, outside the Gemmini module) come from `spec/isa.py`. A described instruction joins the RTL command with the same encoding, so the spec's `MVIN` is the RTL's `LOAD_CMD`; the lift records both names. `cca.json` names the description and declares what neither holds: the RTL ports the register values arrive on, one role per command name, and the calls to skip or stop at. Roles naming a command the RTL does not decode are rejected.

```sh
export MERLIN_LLVM_OBJDUMP=/path/to/llvm-objdump   # optional, adds its disassembly to the report
merlin cca lift --elf $CHIPYARD/generators/gemmini/software/gemmini-rocc-tests/build/bareMetalC/matmul_ws-baremetal \
  --set a0=0 --set a1=0 \
  --target examples/designs/gemmini/cca.json --facts out/tools/circt/gemmini --out out/tools/cca/gemmini/matmul_ws
merlin cca show out/tools/cca/gemmini/matmul_ws            # sites, counts and loops
merlin cca show out/tools/cca/gemmini/matmul_ws --event 3  # one command: fields, RTL slices, provenance
```

The bare-metal runtime calls `main(0, 0)`, hence `--set a0=0 --set a1=0`. Calls listed in `skip_calls` (printing, which would wait on the host) are not executed. Only the caller-saved registers their reachable code can write become unknown, which matches what the compiler assumes across the call.

Unless `--set sp=...` gives it, the stack pointer is one the lift chooses (1 MiB above the image), not the one the runtime sets. Spills and reloads through it are exact. Any value computed from it, such as the address of a stack array passed to `MVIN`, is recorded as unknown with `relative: true`, and its memory effect is stated relative to the initial stack pointer (`[sp0-0x270, sp0-0x170)`). In `matrix_add`, 3 of the 14 lifted operands are such addresses. The other 11 match Spike.

Lifting stops at a return from the entry, a halt, a call listed in `stop_calls` (for example `exit`, recorded with its argument), or a branch on a value the emulator cannot know. The stop names the origins of that value. The emulator computes scalar code only, so accelerator results are not part of the lift. A command that writes host memory makes the bytes it may have written unknown. `memory_writes` in `cca.json` declares these commands, keyed by RTL command name, with footprints written as expressions over spec field names. For `STORE_CMD` (spec `MVOUT`), the footprint is exact: `source_rows` rows of `source_columns` elements from `host_address`, spaced by the `host_stride_bytes` of the last store-form `CONFIG`. Elements take four bytes (the spec's `accumulator` format) when `source_is_accumulator` and `source_read_full` are set, and one byte (`operand`) otherwise. Pooled and one-dimensional stores are not modelled, so a nonzero `pool_stride` or `pool_size` makes the footprint unbounded, as does an unknown term. `LOOP_WS` and `LOOP_CONV_WS` have exact footprints too (below). Each unbounded footprint makes all memory unknown except the code sections and the live stack (from `sp` up). That assumes the accelerator does not write the stack. Each effect is a write-log entry, such as `accelerator wrote memory [0x80003b90, 0x80003c90) (STORE_CMD, 16 rows of 16 bytes every 16)`, so a value's provenance shows it. The event carries its byte ranges.

A test program then stops at its own result check, on a branch whose value traces to accelerator-written memory. Every command issued before that point is recovered. Of the 56 bare-metal tests in this build, 48 stop at such a branch, 2 return, and 6 call `exit(0)` before checking anything. The origins at every stop are accelerator writes, accelerator responses, memory the program did not write, or a history cut after 48 writes (`tests/integration/tools/cca`). That cut keeps loop-carried values such as a random seed bounded. 27 of the tests issue `LOOP_WS` or `LOOP_CONV_WS`.

`LOOP_WS` and `LOOP_CONV_WS` are hardware loops, which `LoopMatmul.scala` and `LoopConv.scala` unroll into primitive commands. Each keeps its configuration in two slots that launches use in turn, so a `LOOP_WS_CONFIG_*` fills the slot of the next `LOOP_WS`. `hardware_loops` in `cca.json` names each loop's configuration commands and the values derived from them. The lift records every launch as a loop operation: shape, host addresses, strides and flags, the pc of each configuration command that set its slot, the bytes it writes and reads, and the primitive commands it unrolls into. A configuration command missing from the slot, or an unknown value, is named. `merlin cca show` prints `hardware loops: LOOP_WS x1, LOOP_CONV_WS x0` and each launch; `show --event N` prints one in full. The write footprints restate the store units. `LOOP_WS` writes `I*16 - pad_I` rows of `J*16 - pad_J` elements of C. Tile row `i` starts `i*c_stride*16` elements from `c_address`, and its rows are one store-form `CONFIG` stride apart. Elements are four bytes with `full_c`. Nothing is written when `c_address` is 0, `skip_store` is set, or `scratchpad_only` sends C to the scratchpad. `LOOP_CONV_WS` writes `batches × orows × ocols` pixels of `pochs` channels in the output layout, or `porows × pocols` pooled pixels. Of the 21 tests that launch a loop within 10 million instructions, 17 stopped on memory a loop might have written anywhere; they now stop on the exact bytes the loop wrote, at their own result check. A Spike run that fills C with sentinels confirms the written bytes for plain, `full_c`, mismatched-stride, convolution and pooled cases. `tests/unit/tools/cca/test_hardware_loops.py` checks the footprints and unroll counts against a transliteration of the RTL iterators. Spike's model differs from the RTL in ways that do not matter for these tests. Spike ignores `skip_*` and `scratchpad_only`, keeps one configuration rather than two slots, uses 16-bit pads where the units take them mod 16, and does not wrap tile offsets at 2^32. It also pads B rows (`LoopMatmulLdB` compares `max_row_iterator` with itself minus one, so it always loads whole tiles) and indexes transposed (3120) conv input by `batch_size` where the RTL uses `batches`. The footprints follow the RTL.

To lift past a check, declare its direction with `--assume-branch PC=taken|not-taken` (API: `assume_branches={pc: taken}`). The assumption applies only when the branch's operands are unknown, and `status.assumptions` and the report list each one with the number of times it was applied. In `matmul_ws`, `is_equal` is inlined, so no function return value can be assumed. Its byte compare is the stop of a plain lift, `bne t5, a2` at `0x80002d9e`:

```sh
merlin cca lift --elf .../matmul_ws-baremetal --assume-branch 0x80002d9e=not-taken \
  --target examples/designs/gemmini/cca.json --facts out/tools/circt/gemmini --out out/tools/cca/gemmini/matmul_ws-assumed
```

That lift issues all 236 RoCC commands and ends at `exit(0)`, and the assumption is applied 10,752 times, once per byte the 42 `MVOUT`s wrote. Spike with the Gemmini extension (`spike --extension=gemmini -l --log-commits`) executes the same 236 commands, with the same pc, rs1 and rs2 for each, and exits with 0. Without the assumption the lift stops at that compare after 30 commands.

`local_addresses` decodes local-address operands. A field `<p>_row` names a row of the scratchpad (`<p>_is_accumulator` = 0) or the accumulator (1) unless `<p>_garbage` is set. The memory, bank and row of each such field are recorded in the event (`local`). The geometry comes from `spec/sw.py` memories, which are checked against the RTL storage facts they name: the scratchpad has 4 banks of 4096 128-bit rows (`storage.ScratchpadBank.mem`) and the accumulator 2 banks of 512 512-bit rows (`storage.TwoPortSyncMem.mem`). Loading fails if they disagree. A row beyond its memory is reported under `findings`. None of the 56 tests names one before its stop.

`merlin cca oracle` checks a lift against a real execution. It reads a commit trace, either Spike's `--log-commits` stderr (`spike --extension=gemmini --log-commits prog 2> trace`) or a Rocket simulation's `+verbose` stderr (`--engine verilator`). It takes every custom-opcode word executed between main and its return, with its rs1 and rs2 values. CCA starts from the execution's stack, global and thread pointers. The verdict is `ok` only if every lifted command matches, in order, and CCA either reaches the trace's last command or stops at an unknown value or its budget. Returning or calling `exit` early is reported as a `silent stop`. `tests/integration/tools/cca/test_spike_oracle.py` runs this check against Spike for every bare-metal test. Seven tests (`matmul`, `matmul_os`, `matmul_ws`, `mvin_mvout_acc`, `mvin_mvout_acc_stride`, `mvin_mvout_stride`, `tiled_matmul_option`) stop silently at their failing result check, calling `exit(1)`, because the lift ignores accelerator writes to host memory. These are marked as expected failures. Spike cannot run `matmul_spad` or `mvin_mvout_spad` (it exits with 57), so those two have no oracle. A Verilator `+verbose` trace prints each instruction's read values, so it can also serve as an oracle, but it is slow. `mvin_mvout` takes 11 s, while `matmul_ws` reached only 30 of its 236 commands in 290 s.

For a relocatable object, `machine.object_base` in this platform's `cca.json` starts section placement at the bare-metal DRAM address `0x80000000`. Each section keeps its ELF alignment. `--place SECTION=ADDRESS` sets a particular section's address. A platform that omits the origin gets section-relative placement starting at zero. Linked executables supply their own addresses.

```sh
printf '.text\n.global forward\nforward:\n.word 0x0e00307b\nret\n' | riscv64-unknown-elf-gcc -x assembler -c -o "$TMPDIR/forward.o" -
merlin cca lift --elf "$TMPDIR/forward.o" --entry forward --target examples/designs/gemmini/cca.json \
  --facts out/tools/circt/gemmini --out out/tools/cca/gemmini/forward
```

Two implementations of one convolution (a Merlin-compiled `kernel_entry`, as a loop-FSM version and as im2col plus a primitive weight-stationary matmul) can be lifted and compared once linked. The pointer arguments are given explicitly:

```sh
riscv64-unknown-elf-gcc -march=rv64gc -mabi=lp64d -mcmodel=medany -nostartfiles -static -specs=nosys.specs \
  -Wl,-e,kernel_entry -Wl,-Ttext=0x80000000 -o fsm.elf gemmini-fsm/CS_SAME_b1h28ci128co128/kernel.o -lm
ARGS="--entry kernel_entry --set a0=0x90000000 --set a1=0x91000000 --set a2=0x92000000 --set a3=0x93000000"
merlin cca lift --elf fsm.elf $ARGS --target examples/designs/gemmini/cca.json --facts out/tools/circt/gemmini --out out/tools/cca/gemmini/conv-fsm
merlin cca lift --elf primitive.elf $ARGS --target examples/designs/gemmini/cca.json --facts out/tools/circt/gemmini --out out/tools/cca/gemmini/conv-primitive
merlin cca compare out/tools/cca/gemmini/conv-fsm out/tools/cca/gemmini/conv-primitive --out out/tools/cca/gemmini/compare-conv
```

The comparison also lists applicable hardware capabilities. Here it reports that the primitive version could use `LOOP_CONV_WS`, the convolution loop command the RTL decodes in `LoopConv` (defined at `GemminiISA.scala:27`), which the FSM version uses. On this pair, the FSM version issues 226 commands in 77,004 scalar instructions: per tile, six `LOOP_CONV_WS_CONFIG_*` and one `LOOP_CONV_WS`, over a 2 × 2 × 8 loop nest. The primitive version issues 61,015 commands in 5,985,784 scalar instructions, im2col included: 28,224 preloads, 28,224 computes, 4,414 move-ins and 147 move-outs.
