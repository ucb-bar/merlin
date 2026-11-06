# Host ISA, npu_model, and RTL timing route

Nicolas's split [Merlin #61](https://github.com/ucb-bar/merlin/pull/61)
contains a host/device bridge at
`examples/atlas/model_bringup/tools/host_iss/run.py` and
`examples/atlas/model_bringup/tools/host_iss/model_device.py`. It runs the RV64
host ELF in QEMU, traps Atlas IMEM/CSR MMIO through the GDB remote protocol,
and advances one persistent `npu_model.Core` across admitted launches. The
bridge checks host-staged DRAM, program words, DMA byte counts, output bytes,
and drained completion. Its receipt distinguishes host ELF execution from
device model cycles. This is the host ISA integration we should adapt for
Merlin-generated dispatch. A plain Spike run has no Atlas MMIO/DMA device;
using Spike would require an equivalent MMIO delegate. QEMU is the existing
working host ISA route and does not need replacing for the device study.
Two first-panel diagnostic runs now execute an actual RV64 host ELF in QEMU,
stage its inputs in DRAM, write the compiler's exact program words through
Atlas IMEM MMIO, start the device through Atlas CSRs, and check the returned
bytes. The MMIO delegate executes the same program on one `npu_model.Core`.
The [receipt summary](evidence/host-isa-diagnostic-v1.json) binds each QEMU
ELF, program, input image, expected output, QEMU binary, model revision, and
DMA curve by SHA-256. Gemma's first decode-gate panel matches the direct
profile's **cold first launch** at 257,295 model cycles, 294,912 load bytes,
and 4,096 store bytes. π₀.₅'s first expert-gate panel matches at 579,907
cycles, 655,360 load bytes, and 20,480 store bytes. The matching warm direct
launches are 27 model cycles shorter in each case, so the comparison uses the
cold launch explicitly. QEMU elapsed wall time is a host diagnostic, not chip
latency. These host programs contain one diagnostic GEMM panel each. Later
conditional one-layer compiler probes emit Gemma and π₀.₅ application artifacts,
but neither complete layer has executed through this bridge.
The summary is a task-local audit record: the raw ELF, input image, program,
expected bytes, and full QEMU receipt remain under the managed task's `.tmp/`
directory and are not embedded in the meeting package.

The **profiled device memory contract** is the tuned model default, not an
unbounded or zero-latency array. At pinned `npu_model` revision
`47b8599d8ffbe5ddd96059ffe2b5be2427a410f5`,
`DefaultHardwareConfig` instantiates `CurveMemoryBackend` with
`ee290sim_vcs_probe.json` (SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`).
That curve was measured on VCS `EE290SimConfig` with DRAMSim2 and refresh
disabled, at 0.5 GHz and 32-byte accesses. The curve metadata selects
`latencyMode=unloaded`. The model has 64 GiB DRAM from `0x80000000`, 1.5 MiB
VMEM, eight DMA channels, up to 64 in-flight beats, and a 4096-byte maximum
transfer. The profilers set `numerics="rtl"`; the hardware config's
unmodified arithmetic default is PyTorch numerics.
The one-layer compiler diagnostics select a 64 MiB Atlas I/O window at
`0x90000000` through `0x94000000`, which lies inside this model DRAM range.
This is a symbolic allocation choice, not a qualified board mapping or a
measurement with that entire window populated. Their 8 GiB host arenas are
also symbolic and have not been checked against the board-support memory map.

The [π₀.₅ generated RV64 object probe](evidence/pi05-expert-rv64-object-v1.json)
compiled the full conditional one-layer C package as an RV64GC/LP64D object
using Clang, with minimal declaration-only headers for bare-metal `math.h`
and `string.h`. The resulting object is 5.8 MiB and has exactly four
unresolved symbols: `cosf`, `sinf`, `memcpy`, and `memset`. This verifies C
code generation for the target ISA but does not link or execute a host ELF.
The selected math archive in the compiler artifact still has a zero SHA-256
placeholder. A real RV64 math and libc supply must be pinned, linked, and
numerically qualified before the 18-input source fixture can be run through
the host/device bridge.

One generated device region has now executed separately with source-derived
operands: the π₀.₅ expert layer 0 Q projection, `(50,2048,1024)`. Its real
checkpoint weight and seeded source activation are packed to E4M3 under
E8M0 scale codes 120/116. Two `npu_model` runs give 7,421,545 and 7,421,518
model cycles with identical output bytes and the calibrated DMA curve above.
The [independent receipt](REAL_EXPERT_Q_DIAGNOSTIC.md) records 8,388,608 load
bytes, 262,144 store bytes, 1.380% useful MXU0 peak fraction, and 0.10378
RMS error against the source FP32 projection. This establishes a complete
projection on the device model, but does not execute the generated RV64 host
application or full expert layer. RTL output and timing remain unmeasured.

The same Q operands were also measured on a hand-scheduled MXU1 path over
all 128 output tiles. The [full receipt and independent audit](REAL_EXPERT_Q_DIAGNOSTIC.md)
show 0.02307 RMS source error, versus 0.10378 on native MXU0, with identical
aggregate DMA and 640 selected cells matching the pinned RTL arithmetic
mirror. This does not change the compiler's selected MXU0 lowering. MXU1's
7,410,048 summed model cycles cover 128 fresh tile launches, while MXU0's
7,421,545 cycles cover one persistent application program, so neither
number establishes an isolated unit-speed comparison.

Reproduce the object probe from the managed Merlin worktree with fresh paths:

```sh
python3 examples/atlas/whole-model/probe_rv64_application_object.py \
  --combined-c "$TMPDIR/pi-one-layer-finite-mask-64m-app-v1/c-package/combined/full_model_probe_combined.c" \
  --out-dir "$TMPDIR/pi05-expert-rv64-object-new" \
  --out "$TMPDIR/pi05-expert-rv64-object-new.json"
```

The task branch's `atlas-mlir/tools/profile_looped_model.py` at `5ed2222` checks the
instantiated backend on every repetition and records the
curve hash, DMA geometry, numeric mode, and profiler source hash. The five
streamed-body measurements in the [layer ledger](LATENCY_UTILIZATION_STATUS.md)
were rerun under that explicit contract. A fixed-latency memory backend must
be named as a separate sensitivity experiment; its cycles cannot be mixed
with these default-curve results.

Nicolas's persistent QEMU/model bridge pins a **different** `npu_model`
revision, `9e6313bddecb8ba936206eb347f5cd4e5335282c`, and includes a
curve digest in its bundle/segment admission. His original numerical gate
uses `47b8599`. These revisions have different roles; a future Gemma/π₀.₅
campaign must report the exact revision and curve digest for every result
and compare them on the same binary and input before combining timing data.

RTL provides the second check. The semantic compiler's
`test/rtl/run_compiled_program_atlas_core.py` accepts additional compiled
fixtures against pinned standalone `AtlasCore` RTL
`0079c0541111197741a231c002e3843fa6f545b2`. For a selected layer,
compare the **same program words, input bytes, output bytes, and DMA layout**
on `npu_model` and RTL, then compare cycle counts with the RTL memory
configuration recorded. Standalone core timing and the VCS-calibrated model
do not include full SoC host scheduling or cache coherency. FireSim/board
timing is the final system measurement.

The pinned public RTL source at `0079c054` is present in the managed task, but
the fixture runner cannot execute here yet: it requires a Verilator binary,
Scala compiler and Chisel plugin JARs, and Chipyard/ScalaTest classpath files.
None are present in this task environment. Its two selected Scala submodules
are also uninitialized here: the runner requires 131 selected Scala sources,
while only 69 are present. The board-support repository also
requires credentials unavailable here. Generated RTL fixtures are byte-checked
inputs to that runner, not evidence of an RTL output or timing comparison.

The immediate critical path is to make the QEMU device bridge consume
Merlin's generated per-layer execution plan, stage real parameter/input bytes,
and qualify source-equivalent Gemma/π₀.₅ layer outputs. The current diagnostic
matrix bodies and compiler-emitted applications do not establish full Gemma
attention or the π₀.₅ patch convolution performance, so a host ISA bridge
alone cannot produce truthful all-layer latency. The resulting receipts should
record per-layer model cycles, host dispatch, actual DMA bytes by operand,
backend and curve identity, RTL output and cycle comparison, and later integrated
hardware timing.
