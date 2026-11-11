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

## Isolated unit ablations

Merlin emitted semantic programs from the pinned pretrained SmolVLA K720
gate capture; Atlas-MLIR compiled them with `--atlas-bringup-no-dram` and
`--bringup-profile-kernel-cycles`. The MXU0 and MXU1 programs each perform
the captured 32×32×720 gate product, ending in a raw BF16 accumulator readout.
The VPU program applies eight alternating BF16 half/double multiplies per
captured 32×32 tile. It is an arithmetic utilization ablation, not a full
SmolVLA layer. The compiled VPU program contains 184 VPU binary operations
and no MXU instruction. All three images have no Atlas DMA instruction and
fit the 64 KiB IMEM and 1 MiB VMEM limits. Two seeded pinned RTL-numerics
model replays matched the exact full 1 MiB VMEM image for each program.

| Case | Program | Board DBG1 cycles | Board C01 instret | Exact payload / restored VMEM / restored IMEM | Model selected-unit busy / model total cycles | Physical useful throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MXU0 only | 988 B | 1,825 | 246 | 49,152 / 49,160 / 988 B | 1,682 / 1,832 = 91.8% | 404.0 valid MAC/cycle = 39.5% of nominal MXU0 peak |
| MXU1 only | 1,080 B | 2,506 | 269 | 49,152 / 49,160 / 1,080 B | 1,571 / 2,513 = 62.5% | 294.2 valid MAC/cycle; MXU1 peak fraction unverified |
| VPU only, depth 8 | 2,968 B | 15,402 | 741 | 94,208 / 94,216 / 2,968 B | 12,272 / 15,409 = 79.6% | 12.23 BF16 scale elements/cycle; VPU peak fraction unverified |

The physical runner checked every payload byte and both guard words, then
restored and verified the complete saved VMEM and IMEM windows. All three
logs ended with `RUN_RESULT=PASS` and `HOST_RESUME_RC=0`. Their task `.tmp/`
logs and SHA-256 values are:

| Log | SHA-256 |
| --- | --- |
| `unit-util-mxu0-board-2026-11-11.log` | `27efb9647c7776a70678e6ceb11205d15c8ef037ebac61f29812cac42eff70a7` |
| `unit-util-mxu1-board-2026-11-11.log` | `c97893a8bc8a982e78fecb34f66ebf4d108268b05e2472657dc8b5beeab52b99` |
| `unit-util-vpu-depth8-board-2026-11-11.log` | `9868700d71e9738015e4839da1e57486905275dc83afbf170d078e9080c6ba6f` |

The selected-unit busy fractions are **model estimates**, not TACIT
measurements of physical busy signals. The physical numbers report useful
arithmetic per elapsed Atlas cycle, including all staging and stalls.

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
cycles** and expose stalls or overlap relative to that schedule. TACIT has
a live DMA sink and could add a timestamped **host CPU** instruction trace
once a safe capture destination is established. Neither the known Atlas program nor a host trace by itself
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

The first DMA sink probe was misinterpreted. In the pinned TACIT source,
`0x03010000` is the 64-bit destination register, `+0x08` is the read-only
byte counter, and `+0x10` is the maximum-size register. The zero readback
from a write to `+0x08` and all-ones read at `+0x10` are consistent with
that map. A corrected read-only board probe saw destination `0`, counter
`0`, and maximum size `0xffffffffffffffff`, exactly matching the source
reset values. Its log `.tmp/tacit-pinned-map-2026-11-11.log` has SHA-256
`a0f3562987f6abc4df1e21b4c9bce9221e37e81192dae6b978edcd8a1acc80ed`.

With encoder control still `1` (disabled) and target still `0`, a bounded
64-bit write of `0x200f0000` to the correct destination register at
`0x03010000` read back the test value. The script restored destination `0`,
verified that the byte counter stayed `0`, and resumed the host. Its log
`.tmp/tacit-pinned-destination-2026-11-11.log` has SHA-256
`56526720e5abb054633ced8b0aac8dd122e9fb7fad33553a366b1ca462eeaa08`.
This proves the TACIT DMA sink register block is live. No trace was enabled,
no DMA request was sent, and no board memory was changed.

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
public integration and JTAG/USB path. The live board may differ from this
source; the sink fingerprint alone cannot reveal whether extra Atlas events
were wired into its trace stream.

The next safe hardware step is to establish an on-chip capture destination
and the exact taped-out trace source before enabling the DMA target. The
bringup board has no connected DRAM, so an arbitrary off-chip destination
would be unsafe. Meanwhile the compiler's in-program cycle snapshots and
isolated unit ablations can quantify physical useful throughput without
claiming physical engine busy duty.

Primary source references: [selected Chipyard config](https://github.com/ucb-ee194-tapeout/bringup-chipyard/blob/245f2a9d203be685176cc01e26e28029c5593202/generators/chipyard/src/main/scala/config/AtlasConfigs.scala),
[pinned TACIT DMA sink](https://github.com/ucb-ee194-tapeout/tacit/blob/4b18ba9215f12c9cd49358233df6da1c97c7c998/src/main/scala/TraceSinkDMA.scala),
[pinned CPU trace interface](https://github.com/ucb-ee194-tapeout/rocket-chip/blob/d4796e78d26acd169e07e55bc96a44b51a954818/src/main/scala/trace/TraceCoreInterface.scala),
[Atlas core](https://github.com/ucb-bar/atlas-npu/blob/0079c0541111197741a231c002e3843fa6f545b2/src/main/scala/diplomatic/top/AtlasCore.scala),
[Atlas tile](https://github.com/ucb-bar/atlas-npu/blob/0079c0541111197741a231c002e3843fa6f545b2/src/main/scala/diplomatic/top/AtlasTile.scala),
and [Sophia Lake carrier](https://github.com/ucb-bar/Sophia-Lake).
