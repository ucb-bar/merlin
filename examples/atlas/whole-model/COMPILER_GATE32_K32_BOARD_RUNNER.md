# First registered-compiler gate K32 board result

This Sophia Lake SoC JTAG test **passed on 2026-11-11**. It uses
the source-derived pretrained SmolVLA gate K32 image from the Merlin
`--atlas-bringup-no-dram` mode and the registered optimized Atlas pipeline.
The image is 164 bytes, SHA-256
`8a63013966ab7ec9a146bf054167434a0970353289b67168e246202cf6904d8a`.
It has no DRAM boundary or DMA instruction and is below the practical
65,536-byte IMEM cap. The pinned model executed it twice, matched the
independent ordered MXU0 BF16 FMA plus VPU `2^-16` oracle and all 1 MiB of
VMEM, and measured 475 cycles / 40 retired instructions. Those model counts
are references, not expected board equality.

The [prepared runner](board_runners/compiler_gate32_k32/run.openocd.tcl)
saves and later restores 1,282 VMEM words from CPU address `0x20083ffc`
through `0x20085400`: 512 words of physical BF16 activation, 256 words of
immutable FP8 weight, 512 BF16 output words, and two guard words. It also
saves and restores all 41 overwritten IMEM words. Its staging follows the
source receipt's pinned VMEM slots: activation `0x84000`, weight `0x84800`,
output `0x84c00` as Atlas VMEM byte offsets. It checks readback of inputs
and image, exact independent output bytes, both guards, a bounded 60-read
ECALL poll, selected host MISA, Atlas halt state and retired instructions.
It does not reset or flash the chip.

The physical run matched all 512 BF16 output words and both guards, retired
40 instructions, restored and readback-checked all 1,282 VMEM and 41 IMEM
words, resumed the host, and printed `RUN_RESULT=PASS`. The local OpenOCD
log is in the task's `.tmp/compiler-gate32-k32-board-instret-fix-2026-11-11.log`
(SHA-256 `df53b5fa374cd7c03e5740aeab5f47556701aa9e612360513bdefa51b66af3a5`).
The program image remained the compiler's original 164 bytes. No DRAM, DMA,
flash, reset signal, or FPGA path was used.

The first physical attempt reported zero instructions because the runner
mistook DBG0/DBG1 scratch registers for automatic counter snapshots. It
restored both memories and resumed the host. A second attempt stopped during
preflight before memory access because the cycle counter was nonzero after a
write of zero; it also resumed the host. The corrected runner reads the
retired-instruction MMIO counter. The cycle counter increments while Atlas is
stopped: a separate bounded probe observed 182,226,788 cycles during 20 JTAG
status reads. Accurate kernel cycles require compiler-generated in-program
start/end snapshots; no board kernel-cycle figure is claimed for this test.

The runner stops Atlas before writing and restores both memories after a
successful run, a wrong output, or a bounded timeout. If it cannot stop
Atlas or verify restoration, it reports `HOST_HELD_HALTED_FOR_RECOVERY=1`
and leaves the host halted. Do not automatically retry in that state.
The actual result is the `RUN_RESULT=PASS` line; OpenOCD process status
alone is insufficient.

The [preparation receipt](board_runners/compiler_gate32_k32/preparation.json)
records the source/model/compile hashes, VMEM and IMEM bounds, selected RTL,
and `board_executed=false`. The [dry-run receipt](board_runners/compiler_gate32_k32/verification.json)
records nine in-memory Tcl scenarios, including a zero-counter failure. The
dry-run exercises control flow and
cleanup without connecting to USB or JTAG.

To regenerate and recheck from a clean task with the pinned compiler build,
use `verify_compiled_gate32_k32_board_dryrun.py` with the gate source fixture,
`gate_virtual_k32` directory, selected Atlas source/build, and a fresh
task-local `$TMPDIR` output. It invokes the Merlin one-flag compile route,
compares the image and Tcl script byte for byte with the committed runner,
then repeats all nine fault-injection scenarios.

With the **SoC** USB Debug FT2232H enumerated as `0403:6010` and attached to
laptop WSL, the physical invocation from garden is:

```sh
scp examples/atlas/whole-model/board_runners/compiler_gate32_k32/run.openocd.tcl \
  laptop:atlas-jtag/run-compiler-gate32-k32.openocd.tcl
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/run-compiler-gate32-k32.openocd.tcl'
```

The USB device initially showed `0000:0002` after the first reseat. A later
reconnection restored `0403:6010` at bus `1-6`; `usbipd-win attach --wsl`
made it available to OpenOCD. The JTAG scan and one-word ECALL both passed
before this compiler test.
