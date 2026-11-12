# Connected true-chain expert MLP board diagnostic

The compiler-generated 65-phase tile connects gate and up projections,
SiLU multiplication, and the first 32-column down projection for the first
flow-step expert layer. The source activation and FP8 weights come from the
fully TorchAO-quantized chain. This tile is one diagnostic output tile, not
the complete expert layer or SmolVLA action chunk. Each image uses the Atlas
no-DRAM compiler mode, fits below 64 KiB IMEM, and contains no DMA.

Two guarded physical prefixes have passed. Prefix 1 ran `producer_m0_k00`
with program SHA256
`fc7e440dc68622bb65351448dba552c40075f2ec4749992fbcbc79343a899edb`.
Its staged and full postphase 1 MiB VMEM SHA256s are
`5b557944c8123ef92c6ef6231adbbc314467844d03e4f551e1380545e92998a5`
and `b47c5ab48e5e5a5a1e115e6e4751382b1f5f976824916c4528f88c2c98dca279`.
Prefix 2 repeated this phase, retained its numerical state in VMEM, uploaded
47,104 bytes of the next gate/up FP8 weight panels, and ran
`producer_m0_k01`. Both physical phases matched their exact two-seed model
full-VMEM outputs and each reported **7,301 DBG1 cycles** and **1,152 C01
instructions**. The second program SHA256 is
`7b2d1e684a0c4a3d5a672533a92928e0a3508863903876fe68309a7a4aa5828f`;
its full 1 MiB output SHA256 is
`eacec24c5ab5dc7a8a3fcddf449141471c732c1eb8770d256c4968cfa4cc3441`.

[Prefix receipts](prefix02-receipts.json) and the
[diagnostic aggregate](prefix02-aggregate.json) cover 2 of 65 ordered
phases. The aggregate leaves `full_chunk_target_cycles` null. Both episodes
backed up, restored, and SHA-verified the original 1 MiB VMEM and overwritten
IMEM, then resumed the host; the exact evidence is in
[prefix-restore-evidence.json](prefix-restore-evidence.json). Raw OpenOCD logs
remain in the managed board task's `.tmp` folder under the basenames there.

The [workload manifest](workload.json) uses quantization ID
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.
The [board package manifest](package-manifest.json) binds the source ABI,
compiler receipt, model receipt, and exact pre/post VMEM state hashes for
all 65 phases. Compiler and model fixtures are in the compiler workstream's
Merlin commit `a4a357ad3`, with scope correction `6524d0c14`; the guarded
package code is Merlin `5e80173cb` on this board branch.

JTAG transfer times are debug transport measurements.
`inference_transfer_qualified` is false, and no physical MXU/VPU busy
counter is available from this route. No physical per-unit utilization is
claimed.
