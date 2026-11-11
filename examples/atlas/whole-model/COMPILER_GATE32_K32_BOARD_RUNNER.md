# First registered-compiler gate K32 board candidate

This is a prepared, **not yet executed**, Sophia Lake SoC JTAG test. It uses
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
ECALL poll, selected host MISA, Atlas halt state and sampled cycle/instret.
It does not reset or flash the chip.

The runner stops Atlas before writing and restores both memories after a
successful run, a wrong output, or a bounded timeout. If it cannot stop
Atlas or verify restoration, it reports `HOST_HELD_HALTED_FOR_RECOVERY=1`
and leaves the host halted. Do not automatically retry in that state.
The actual result is the `RUN_RESULT=PASS` line; OpenOCD process status
alone is insufficient.

The [preparation receipt](board_runners/compiler_gate32_k32/preparation.json)
records the source/model/compile hashes, VMEM and IMEM bounds, selected RTL,
and `board_executed=false`. The [dry-run receipt](board_runners/compiler_gate32_k32/verification.json)
records eight in-memory Tcl scenarios. The dry-run exercises control flow and
cleanup without connecting to USB or JTAG.

To regenerate and recheck from a clean task with the pinned compiler build,
use `verify_compiled_gate32_k32_board_dryrun.py` with the gate source fixture,
`gate_virtual_k32` directory, selected Atlas source/build, and a fresh
task-local `$TMPDIR` output. It invokes the Merlin one-flag compile route,
compares the image and Tcl script byte for byte with the committed runner,
then repeats all eight fault-injection scenarios.

Once the **SoC** USB Debug FT2232H again enumerates as `0403:6010` in laptop
WSL, the physical invocation from garden is:

```sh
scp examples/atlas/whole-model/board_runners/compiler_gate32_k32/run.openocd.tcl \
  laptop:atlas-jtag/run-compiler-gate32-k32.openocd.tcl
ssh laptop '/mnt/c/Windows/System32/wsl.exe -d Ubuntu -u root --exec openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f /home/coppa/atlas-jtag/run-compiler-gate32-k32.openocd.tcl'
```

The current Windows `usbipd list` showed `0000:0002 Unknown USB Device
(Device Descriptor Request Failed)` at the former board bus ID, and WSL
showed only root hubs. That USB state must be resolved before this runner
can be used. No physical board action was taken while preparing it.
