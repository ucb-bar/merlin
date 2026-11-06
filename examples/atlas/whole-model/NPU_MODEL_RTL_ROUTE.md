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
The Gemma and π₀.₅ receipts in this directory currently run compiled device
programs directly on `npu_model.Core`; they have **no QEMU or Spike host
timing**. The composed application probes refuse before executable layer
dispatch, so host timing for those layers remains blank.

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

The immediate critical path is to make the QEMU device bridge consume
Merlin's generated per-layer execution plan and to compile source-equivalent
Gemma/π₀.₅ layers. The current diagnostic matrix bodies do not include full
Gemma attention or the π₀.₅ patch convolution, so a host ISA bridge alone
cannot produce truthful all-layer latency. The resulting receipts should
record per-layer model cycles, host dispatch, actual DMA bytes by operand,
backend and curve identity, RTL output and cycle comparison, and later integrated
hardware timing.
