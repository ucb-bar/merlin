# Sophia Lake physical profiling and TACIT probe, 2026-11-11

The SoC FT2232H was attached through laptop WSL. Each run used the guarded
OpenOCD runner: identify the RV64 host, stop Atlas, save and verify the
admitted VMEM and IMEM windows, stage the compiler image and source-derived
inputs, compare the entire expected output window and two guards, restore and
verify the backups, then resume the host. All three runs printed
`RUN_RESULT=PASS` and `HOST_RESUME_RC=0`. No reset, flash, DRAM, or Atlas DMA
was used. The physical runners do not check VMEM outside their saved windows.

| Source-derived case | Program | Board DBG1 in-program cycles | Board C01 retired instructions | Exact physical output | Restored VMEM / IMEM | Board log SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SmolVLA gate M32×N32×K720 | 2,360 B | 3,575 | 589 | 72,704 B | 72,712 / 2,360 B | `ab224741a196d88bfe62f7f7dfe57751adcabbb4e2234eea49f1c59871962093` |
| Patch Conv first 32 patches × first 32 filters, K768 | 2,504 B | 3,713 | 625 | 77,824 B | 77,832 / 2,504 B | `b8adb525ba26e8d23388b3957f67e8e01aa80c69113678073b91757a9071d56c` |
| Attention head 0, first 32 queries × all 163 keys, N64 PV | 2,112 B | 6,305 | 527 | 63,488 B | 63,496 / 2,112 B | `b8ece8ae2d28353a2a8e87de064489a80f67df8a0fa6ec17f6d296d51bc5200b` |

The physical logs are retained in the task `.tmp/` as
`compiler-gate32-k720-profiled-board-2026-11-11.log`,
`compiler-patch-k768-profiled-board-2026-11-11.log`, and
`attention-q0-n64-profiled-board-2026-11-11.log`. The corresponding guarded
runners, source receipts, and pinned model evidence are in their respective
`board_runners/` directories. The attention case stages captured Q/K/V and
mask inputs; upstream projections and the last 18 queries are model-tested
but were not part of this physical run.

## Atlas clock calibration

The selected Atlas `CSRFile` increments C00 once per Atlas clock, including
while Atlas execution is stopped. A read-only JTAG probe halted the host,
read C00 at three successive wall-clock intervals, and resumed the host.
It measured 103,333,085 cycles / 2,072 ms = **49.871 MHz**,
103,059,385 / 2,058 ms = **50.077 MHz**, and
103,582,883 / 2,074 ms = **49.944 MHz**. This establishes an approximately
**50 MHz Atlas clock** under the current board setup; it does not establish
that the host CPU or any independently clocked peripheral runs at the same
frequency. The task log `.tmp/atlas-clock-probe-2026-11-11.log` has SHA-256
`4372b0595f1622d6964f2d7d4b80556282290f0932fad9e32123b759524e4c09`.
No board memory or trace setting was changed. At 50 MHz, the physical
in-program intervals above are approximately **71.5 µs** (gate),
**74.3 µs** (Conv), and **126.1 µs** (attention), excluding JTAG transfer.

## Interpreting utilization

The board measured kernel time and instruction count, **not per-unit busy
cycles**. For the K720 gate, `32×32×720 / 3575 = 206.23` useful MACs per
physical kernel cycle, or 20.14% of the documented nominal 1,024
MAC/cycle MXU0 peak. For Conv K768, `32×32×768 / 3713 = 211.81` useful
MACs/cycle, or 20.68% of that peak. These physical throughput figures include
the compiler's packing, staging, matrix, and scale work inside the measured
interval; they exclude host JTAG upload and restore. The profiled in-program
interval ends before the final DBG1 write and ECALL.

The pinned RTL-numerics model reports **MXU0/VPU engine busy fractions** of
85.34%/87.24% for the profiled gate and 85.43%/91.10% for profiled Conv,
using complete model execution as the denominator. Those fractions count an
engine's in-flight command time, including weight/readout/relay overhead,
and are **model estimates**. They are not useful MAC fraction and are not
physical board occupancy. Thus the present compiler cases meet the requested
70–80% target for modeled busy duty, while their measured useful MAC
throughput is about 20% of single-array nominal peak. Optimizing useful
throughput remains a separate objective.

The emitted Atlas instruction stream and compiler schedule are known, so
one can attribute *issued work* to MXU0, MXU1, and VPU. In-program C00
snapshots around isolated phases can measure each phase's **physical elapsed
cycles** and expose stalls or overlap relative to that schedule. TACIT could
add a timestamped **host CPU** instruction trace if a readable sink is
identified. Neither the known Atlas program nor a host trace by itself
reports how many physical clock edges each Atlas engine's busy signal was
asserted. Call such reconstructed unit occupancy a schedule/model estimate,
and report physical elapsed cycles and useful MAC throughput separately.

## TACIT evidence

The live SoC JTAG probe read encoder control `0x03000000 = 1`, matching the
TACIT controller's disabled reset state. With that state checked, it wrote
target `0x03000020` from `0` to `2`, read `2`, restored `0`, and read `0`.
The host resumed. This establishes a writable TACIT encoder control block
on the connected board. The read-only fingerprint and reversible target
probe logs in task `.tmp/` have SHA-256
`55e9b7746731738f55db5773e85dcae6ad5a91bf647f8c7a845409279039b98b`
and
`a3d156946d09ed2d3194eb525e49defbea828e801dc39fb43d6b86039ba9b337`.

The expected TACIT DMA sink at `0x03010000` did not behave as its source
register map specifies: the documented 64-bit byte counter at `+0x10` read
`0xffffffffffffffff` instead of its reset value zero, and a reversible write
of `0x200f0000` to the documented destination at `+0x08` read back zero.
The script had checked encoder control disabled and target zero before that
write, restored the original destination zero, and resumed the host. Its log SHA-256 is
`2933609c488289ab5c24c51b31d85ae6f0522133b88f34723cc8dcd4453e5915`.
No trace was enabled and no DMA destination was used. This evidence rules
out the **documented DMA capture path at that address** on this board; it
does not rule out an alternate TACIT sink.

The selected public Chipyard tree configures TACIT and a DMA sink in
`EE290SimConfig`, while the `EE290SimPeripheralConfig` marked as the
tapeout design does not list TACIT. The live control block shows the actual
board differs from that simple reading of the public config. TACIT's
`TraceCoreInterface` records a CPU instruction stream, and the selected
Atlas tile has no TACIT connection. It does expose MXU0/MXU1 busy signals
as internal `dbg` outputs, but the selected injector does not map those
outputs into readable CSRs; the Atlas CSR file exposes only cycle,
instruction, status, illegal-instruction, DBG0, and DBG1. VPU busy is not
in that debug bundle. The alternate `TraceSinkRawByte` implementation is
an eight-bit valid/ready top-level interface, not a USB or CSR reader.
Sophia Lake's published carrier pin map lists SoC JTAG and UART, but does
not establish a raw-byte-to-USB route. Therefore a direct physical
MXU0/MXU1/VPU occupancy measurement remains unproven with the current
JTAG/USB path, despite a real TACIT encoder.

The next safe hardware step is to locate the exact taped-out sink binding
or generated pin map, then make a bounded capture through the corresponding
reachable output. Do not enable target 1 assuming DMA or write an off-chip
destination: the known DMA register path did not respond and the bringup
board has no connected DRAM. Meanwhile the compiler's in-program cycle
snapshots and isolated unit ablations can quantify physical useful
throughput without claiming physical engine busy duty.

Primary source references: [selected Chipyard config](https://github.com/ucb-ee194-tapeout/bringup-chipyard/blob/245f2a9d203be685176cc01e26e28029c5593202/generators/chipyard/src/main/scala/config/AtlasConfigs.scala),
[Atlas core](https://github.com/ucb-bar/atlas-npu/blob/0079c0541111197741a231c002e3843fa6f545b2/src/main/scala/diplomatic/top/AtlasCore.scala),
[Atlas tile](https://github.com/ucb-bar/atlas-npu/blob/0079c0541111197741a231c002e3843fa6f545b2/src/main/scala/diplomatic/top/AtlasTile.scala),
and [Sophia Lake carrier](https://github.com/ucb-bar/Sophia-Lake).
