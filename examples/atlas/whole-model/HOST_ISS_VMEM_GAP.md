# QEMU host bridge admission for the VMEM-only gate tile

The existing QEMU→`npu_model` bridge is in the separate managed
`atlas-pr61-mergefix` Merlin task at commit `7d6f09f13254e58e244e61ceed2b5a4c61cd9b99`.
It is not yet in the SmolVLA task branch. The
[checked compatibility receipt](evidence/host-iss-vmem-gap-v1.json) binds
the bridge source hashes, the pinned `npu_model` revision, and the exact
168-byte pretrained gate image that already passed direct model and SoC tests.

The bridge **cannot currently validate that VMEM-only image**:

1. `run_model_tile.MODEL_PIN` is `9e6313bd...`, whereas the admitted gate
   receipts use `74982e7c...`.
2. `Device.read32` and `Device.write32` dispatch IMEM and CSR addresses but
   have no VMEM MMIO path. The gate's input starts at VMEM `0x20001000`.
3. `Device.start` and `BlockBundle.validate_kernel` require DRAM staging,
   output and DMA counters. The gate image uses zero DMA and no DRAM.
4. A direct import of the bridge's `run_model_tile` fails because its
   `third_party/atlas-kernels` submodule is absent in that managed checkout.
   The host layout header referenced by `atlas_host_layout.py` is absent
   there too. `qemu-system-riscv64` is not on this machine's current `PATH`.

The probe does **not** run QEMU, the device model, or the physical board. Its
negative conclusion concerns this exact bridge version and VMEM-only gate
contract. Direct pinned `npu_model` replays for the gate are recorded
separately. A plain Spike or QEMU CPU run cannot replace the missing Atlas
VMEM/CSR delegate.

The smallest VMEM-only migration is to restore the bridge dependencies in a
managed task, pin and test the `74982e7c...` model API, add VMEM MMIO and
VMEM-only bundle admission while rejecting DRAM/DMA for this case, then
build a tiny RV64 host ELF that stages the exact gate input and image and
checks output, guards and counters. Two QEMU-host→model replays should match
the existing direct-model receipt byte for byte. No DRAM compatibility mode
or full-layer host application is needed for this first check.

Reproduce the read-only admission probe from an editable Merlin task with
`python3 examples/atlas/whole-model/probe_host_iss_vmem_gap.py` and these
arguments: `--bridge-root` pointing to the PR61 managed Merlin checkout,
`--model-root` to the clean pinned `npu_model` Git checkout,
`--gate-source` to `gate32_runtime_pack_vmem.mlir`,
`--gate-model-receipt` to its committed evidence JSON, `--atlas-emit` to the
matching compiler build, and `--out` to a fresh task-local JSON path.
