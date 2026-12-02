# Weight-prefetch MLP sparse prefix

This is the paired **two-phase diagnostic** for the pinned, fully TorchAO-chain
expert layer-0 input. Start with zero-initialized 1 MiB VMEM, then apply all
eight phase-0 writes in `manifest.json`, including explicit `0xA5` sentinels.
Run the compiled prepack program and check the 23,552-byte FP8 cache output
SHA256 `b0411fd28816bac81dd078e27ac59faddc229f0a1b856a026a397c9affd294b1`.
Preserve VMEM, load the phase-1 producer program, make no additional VMEM
writes, and check the 2,048-byte product output SHA256
`d4ffffb12746530cda17d9fd8b404634f6e57d0347cb38afc7fd22a42b075095`.

Phase-0/1 model DBG1 cycles are **5,576/3,078**, and INSTRET is **511/418**.
The paired interleaved prefix has the same inputs and expected outputs, but
its phase-1 program SHA differs and takes 3,694 DBG1 cycles. The
`sparse_zero_model_receipt.json` verifies exact 1 MiB VMEM after every phase
on two randomized seeds for the entire 66-phase tile, with final down output
SHA256 `9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
This prefix is not a full MLP layer. No program uses DRAM or DMA. Host writes
and FireSim DDR3 staging time are outside the DBG1 interval. Full-VMEM hashes
are offline provenance unless the host reads all 1 MiB; output-region hashes
may be claimed after reading the declared regions.
